# -*- coding: utf-8 -*-
"""旧版 D2NN 非线性训练入口，适配当前模块化网络接口。"""
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import configs as CFG
from D2NNpy_model import build_d2nn
from layers import scaled_detector_regions
from utils import (
    load_dataset, build_dataset, phase_to_height, save_height_map,
    extract_phase_maps, export_height_maps_as_images,
    calculate_propagation_geometry, print_propagation_geometry,
    view_d2nn_layers, plot_training_history, plot_confusion_matrix,
    plot_detector_layout, save_training_record,
)

SEED = int(getattr(CFG, "RANDOM_SEED", 42))
VALIDATION_SIZE = int(getattr(CFG, "VALIDATION_SIZE", 5000))
RUN_LAYER_DIAGNOSTICS = bool(getattr(CFG, "RUN_LAYER_DIAGNOSTICS", True))
USE_EXPONENTIAL_DECAY = bool(getattr(CFG, "USE_EXPONENTIAL_DECAY", True))
LR_DECAY_STEPS = int(getattr(CFG, "LR_DECAY_STEPS", 100000))
LR_DECAY_RATE = float(getattr(CFG, "LR_DECAY_RATE", 0.96))

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
WEIGHTS_PATH = CFG.WEIGHTS_PATH
HISTORY_PATH = os.path.join(CFG.RESULTS_DIR, "training_history.png")
CONFUSION_PATH = CFG.CONFUSION_MATRIX_PATH
DETECTOR_LAYOUT_PATH = os.path.join(CFG.RESULTS_DIR, "detector_layout.png")
LAYER_VIEW_PATH = CFG.LAYER_VIEWER_PATH


def set_seed(seed):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def validate_config(cfg):
    required = [
        "DATA_DIR", "RESULTS_DIR", "WEIGHTS_PATH", "HEIGHT_MAP_PATH",
        "GRAY_IMAGE_DIR", "GRID_SIZE", "UPSAMPLE_SIZE", "WAVELENGTH",
        "PIXEL_PITCH", "LAYER_DISTANCE", "DETECTOR_DISTANCE",
        "NONLINEAR_DISTANCE", "NUM_DIFFRACTION_LAYERS",
        "MATERIAL_REFRACTIVE_INDEX", "AIR_REFRACTIVE_INDEX",
        "BUFFER_SIZE", "BATCH_SIZE", "EPOCHS", "KEEP_TRAINING",
        "LEARNING_RATE", "USE_NONLINEAR", "NONLINEAR_CONFIG",
        "DETECTOR_REGIONS_BASE500", "INPUT_ENCODING", "INPUT_BASE_PHASE",
        "INPUT_PHASE_SCALE", "INPUT_INTENSITY_SCALE",
    ]
    missing = [k for k in required if not hasattr(cfg, k)]
    if missing:
        raise AttributeError("configs.py 缺少配置项：" + ", ".join(missing))
    if cfg.GRID_SIZE <= 0 or cfg.UPSAMPLE_SIZE <= 0:
        raise ValueError("GRID_SIZE 和 UPSAMPLE_SIZE 必须为正数。")
    if cfg.UPSAMPLE_SIZE > cfg.GRID_SIZE:
        raise ValueError("UPSAMPLE_SIZE 不能大于 GRID_SIZE。")
    if cfg.NUM_DIFFRACTION_LAYERS < 1:
        raise ValueError("NUM_DIFFRACTION_LAYERS 至少为 1。")
    if cfg.BATCH_SIZE < 1 or cfg.EPOCHS < 1:
        raise ValueError("BATCH_SIZE 和 EPOCHS 必须为正数。")
    if cfg.WAVELENGTH <= 0 or cfg.PIXEL_PITCH <= 0:
        raise ValueError("WAVELENGTH 和 PIXEL_PITCH 必须为正数。")
    if min(cfg.LAYER_DISTANCE, cfg.DETECTOR_DISTANCE, cfg.NONLINEAR_DISTANCE) < 0:
        raise ValueError("传播距离不能为负数。")
    expected = cfg.NUM_DIFFRACTION_LAYERS - 1
    if len(cfg.NONLINEAR_CONFIG) != expected:
        raise ValueError(f"当前 {cfg.NUM_DIFFRACTION_LAYERS} 个衍射层应配置 {expected} 个间隔，实际 {len(cfg.NONLINEAR_CONFIG)} 个。")
    if len(cfg.DETECTOR_REGIONS_BASE500) != 10:
        raise ValueError("十分类网络必须配置 10 个探测区域。")
    for i, item in enumerate(cfg.NONLINEAR_CONFIG):
        if not isinstance(item, dict) or "enabled" not in item:
            raise ValueError(f"NONLINEAR_CONFIG[{i}] 格式错误或缺少 enabled。")
        if item["enabled"] and not item.get("activation"):
            raise ValueError(f"第 {i+1} 个间隔已启用，但未指定 activation。")


def split_train_val(images, labels, val_size, seed):
    if len(images) != len(labels):
        raise ValueError("训练图像与标签数量不一致。")
    if not 0 < val_size < len(images):
        raise ValueError(f"VALIDATION_SIZE 必须在 1 到 {len(images)-1} 之间。")
    ids = np.random.default_rng(seed).permutation(len(images))
    vi, ti = ids[:val_size], ids[val_size:]
    return images[ti], labels[ti], images[vi], labels[vi]


def labels_to_int(labels):
    labels = np.asarray(labels)
    if labels.ndim == 1:
        return labels.astype(np.int64)
    if labels.ndim == 2:
        return np.argmax(labels, axis=1).astype(np.int64)
    raise ValueError(f"不支持的标签形状：{labels.shape}")


def loss_function(y_true, detector_intensity):
    y_true = tf.cast(y_true, tf.float32)
    detector_intensity = tf.cast(detector_intensity, tf.float32)
    return tf.reduce_mean(tf.square(detector_intensity - y_true))


def check_nonlinear_layers(model):
    actual = [x for x in model.layers if x.__class__.__name__ == "NonlinearActivation"]
    expected = sum(bool(x.get("enabled", False)) for x in CFG.NONLINEAR_CONFIG) if CFG.USE_NONLINEAR else 0
    print("\n========== 非线性结构检查 ==========")
    print("全局开关：", CFG.USE_NONLINEAR)
    print("配置预期层数：", expected, "模型实际层数：", len(actual))
    for i, item in enumerate(CFG.NONLINEAR_CONFIG):
        print(f"间隔{i+1}: enabled={item.get('enabled')}, activation={item.get('activation')}, params={item.get('params', {})}")
    if len(actual) != expected:
        raise RuntimeError("模型实际非线性层数与配置不一致，请检查 D2NNpy_model.py。")


def check_gradients(model, dataset):
    x, y = next(iter(dataset.take(1)))
    with tf.GradientTape() as tape:
        pred = model(x, training=True)
        loss = loss_function(y, pred)
    grads = tape.gradient(loss, model.trainable_variables)
    print("\n========== 训练前梯度检查 ==========")
    print("初始 loss：", float(loss.numpy()))
    for var, grad in zip(model.trainable_variables, grads):
        if grad is None:
            print(var.name, "梯度为 None")
            continue
        finite = bool(tf.reduce_all(tf.math.is_finite(grad)).numpy())
        max_grad = float(tf.reduce_max(tf.abs(grad)).numpy())
        print(f"{var.name}: max|grad|={max_grad:.6g}, finite={finite}")
        if not finite:
            raise FloatingPointError(f"{var.name} 梯度出现 NaN/Inf。")


def main():
    set_seed(SEED)
    validate_config(CFG)
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    os.makedirs(CFG.GRAY_IMAGE_DIR, exist_ok=True)

    print("\n========== D2NN 非线性网络配置 ==========")
    print(f"网格：{CFG.GRID_SIZE}×{CFG.GRID_SIZE}，衍射层：{CFG.NUM_DIFFRACTION_LAYERS}")
    print(f"波长：{CFG.WAVELENGTH:g} m，输入编码：{CFG.INPUT_ENCODING}")
    print(f"batch={CFG.BATCH_SIZE}, epochs={CFG.EPOCHS}, lr={CFG.LEARNING_RATE}")
    print("权重文件：", WEIGHTS_PATH)

    # 只从官方训练集划分验证集，避免把官方测试集用于 early stopping。
    all_train_x, all_train_y, test_x, test_y = load_dataset(CFG.DATA_DIR)
    train_x, train_y, val_x, val_y = split_train_val(
        all_train_x, all_train_y, VALIDATION_SIZE, SEED
    )
    print(f"训练集={len(train_x)}, 验证集={len(val_x)}, 官方测试集={len(test_x)}")

    train_ds = build_dataset(train_x, train_y, config=CFG, training=True, seed=SEED)
    val_ds = build_dataset(val_x, val_y, config=CFG, training=False, seed=SEED)
    test_ds = build_dataset(test_x, test_y, config=CFG, training=False, seed=SEED)

    xb, yb = next(iter(train_ds.take(1)))
    print("输入光场：", xb.shape, xb.dtype, "标签：", yb.shape)

    # 新接口：模型构建函数必须接收配置模块。
    model = build_d2nn(CFG)
    model.summary()
    check_nonlinear_layers(model)

    geometry = calculate_propagation_geometry(
        num_diffraction_layers=CFG.NUM_DIFFRACTION_LAYERS,
        layer_distance=CFG.LAYER_DISTANCE,
        detector_distance=CFG.DETECTOR_DISTANCE,
        use_nonlinear=CFG.USE_NONLINEAR,
        nonlinear_distance=CFG.NONLINEAR_DISTANCE,
        nonlinear_config=CFG.NONLINEAR_CONFIG,
    )
    print_propagation_geometry(geometry)

    if USE_EXPONENTIAL_DECAY:
        lr = tf.keras.optimizers.schedules.ExponentialDecay(
            CFG.LEARNING_RATE, LR_DECAY_STEPS, LR_DECAY_RATE, staircase=True
        )
        print(f"使用指数衰减学习率：steps={LR_DECAY_STEPS}, rate={LR_DECAY_RATE}")
    else:
        lr = CFG.LEARNING_RATE

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=loss_function,
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="categorical_accuracy")],
    )
    check_gradients(model, train_ds)

    if CFG.KEEP_TRAINING:
        if not os.path.isfile(WEIGHTS_PATH):
            raise FileNotFoundError(f"KEEP_TRAINING=True，但权重不存在：{WEIGHTS_PATH}")
        model.load_weights(WEIGHTS_PATH)
        print("已加载已有模型权重（不包含 Adam 优化器状态）。")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            WEIGHTS_PATH, save_weights_only=True, save_freq="epoch",
            monitor="val_loss", mode="min", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(getattr(CFG, "EARLY_STOPPING_PATIENCE", 3)),
            restore_best_weights=True,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    history = model.fit(
        train_ds, epochs=CFG.EPOCHS, validation_data=val_ds,
        callbacks=callbacks, verbose=1
    )
    if os.path.isfile(WEIGHTS_PATH):
        model.load_weights(WEIGHTS_PATH)

    plot_training_history(history, save_path=HISTORY_PATH, show=True)

    # 官方测试集只用于最终评估。
    test_metrics = model.evaluate(test_ds, return_dict=True, verbose=1)
    outputs = model.predict(test_ds, verbose=1)
    if outputs.ndim != 2 or outputs.shape[1] != 10:
        raise RuntimeError(f"模型输出应为 [N,10]，实际为 {outputs.shape}")
    pred_y = np.argmax(outputs, axis=1)
    true_y = labels_to_int(test_y)
    accuracy = float(np.mean(pred_y == true_y))
    print("最终测试指标：", test_metrics)
    print(f"Argmax 测试准确率：{accuracy:.4%}")

    confusion, confusion_accuracy = plot_confusion_matrix(
        true_labels=true_y, predicted_labels=pred_y,
        class_names=CLASS_NAMES, save_path=CONFUSION_PATH, show=True
    )

    detector_regions = scaled_detector_regions(CFG.GRID_SIZE, CFG.DETECTOR_REGIONS_BASE500)
    plot_detector_layout(
        grid_size=CFG.GRID_SIZE, detector_regions=detector_regions,
        save_path=DETECTOR_LAYOUT_PATH, show=True
    )

    phases = extract_phase_maps(model, CFG.NUM_DIFFRACTION_LAYERS)
    delta_n = CFG.MATERIAL_REFRACTIVE_INDEX - CFG.AIR_REFRACTIVE_INDEX
    if delta_n <= 0:
        raise ValueError("材料折射率必须大于空气折射率。")
    heights = phase_to_height(phases, wavelength=CFG.WAVELENGTH, delta_n=delta_n)
    save_height_map(heights, CFG.HEIGHT_MAP_PATH)
    export_height_maps_as_images(
        height_map=heights, save_dir=CFG.GRAY_IMAGE_DIR,
        wavelength=CFG.WAVELENGTH, delta_n=delta_n
    )
    np.save(os.path.join(CFG.RESULTS_DIR, "phase_maps.npy"), phases)

    fig, axes = plt.subplots(1, CFG.NUM_DIFFRACTION_LAYERS,
                             figsize=(4 * CFG.NUM_DIFFRACTION_LAYERS, 4),
                             squeeze=False)
    for i in range(CFG.NUM_DIFFRACTION_LAYERS):
        im = axes[0, i].imshow(heights[i] * 1e6, cmap="viridis")
        axes[0, i].set_title(f"Layer {i+1} height (μm)")
        axes[0, i].set_xlabel("x pixel")
        axes[0, i].set_ylabel("y pixel")
        fig.colorbar(im, ax=axes[0, i], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(CFG.RESULTS_DIR, "height_maps.png"),
                dpi=300, bbox_inches="tight")
    plt.show()

    if RUN_LAYER_DIAGNOSTICS:
        fields, _ = next(iter(test_ds.take(1)))
        view_d2nn_layers(
            model=model, sample_field=fields.numpy(), sample_index=0,
            save_path=LAYER_VIEW_PATH, input_images=test_x[:len(fields)],
            input_labels=labels_to_int(test_y[:len(fields)])
        )

    record_path = save_training_record(
        model=model, config=CFG, history=history,
        test_metrics=test_metrics, delta_n=delta_n,
        argmax_test_accuracy=accuracy, geometry=geometry,
        extra_metrics={
            "confusion_matrix_accuracy": confusion_accuracy,
            "confusion_matrix": confusion,
            "train_samples": len(train_x),
            "validation_samples": len(val_x),
            "test_samples": len(test_x),
            "random_seed": SEED,
            "weights_path": WEIGHTS_PATH,
            "validation_size": VALIDATION_SIZE,
            "learning_rate_schedule": "ExponentialDecay" if USE_EXPONENTIAL_DECAY else "constant",
        },
    )
    print("\n训练完成。权重：", WEIGHTS_PATH)
    print("实验记录：", record_path)
    print("高度图：", CFG.HEIGHT_MAP_PATH)


if __name__ == "__main__":
    main()
