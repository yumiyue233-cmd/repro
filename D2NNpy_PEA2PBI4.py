# -*- coding: utf-8 -*-
"""
PEA2PbI4 饱和吸收 D2NN 十分类训练入口

基于仓库现有接口：
    configs_PEA2PBI4.py
    D2NNpy_model.build_d2nn(config)
    utils.data_preprocessing
    utils.training_recorder

说明：
1. 本文件不覆盖原 D2NNpy_nonline.py。
2. 训练集划分为 55,000 train + 5,000 validation；
   10,000 test 仅在训练结束后评估。
3. 第一轮复现固定 Adam(lr=0.001)、40 epochs，不使用 EarlyStopping。
4. PEA2PbI4 的物理光强标定参数沿用 CFG.PEA2PBI4_CONFIG。
   其中 I_reference = I_char 是当前模型假设，需在实验标定后更新。
"""

import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import configs_PEA2PBI4 as CFG

from D2NNpy_model import build_d2nn

from layers import scaled_detector_regions

from utils import (
    load_dataset,
    build_dataset,
    phase_to_height,
    save_height_map,
    extract_phase_maps,
    export_height_maps_as_images,
    calculate_propagation_geometry,
    print_propagation_geometry,
    plot_training_history,
    plot_confusion_matrix,
    plot_detector_layout,
    save_training_record,
)


# ============================================================
# 0. 可复现性与实验入口设置
# ============================================================

RANDOM_SEED = int(getattr(CFG, "RANDOM_SEED", 42))
VALIDATION_SIZE = int(getattr(CFG, "VALIDATION_SIZE", 5000))

# 第一次训练建议先 False。200×200、10 个衍射层的中间层可视化较占内存。
RUN_LAYER_DIAGNOSTICS = False

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


def set_reproducibility(seed):
    """尽可能固定 Python / NumPy / TensorFlow 随机数。"""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def validate_config(config):
    """在创建大型模型前检查关键配置。"""
    required = [
        "DATA_DIR", "RESULTS_DIR", "GRID_SIZE", "UPSAMPLE_SIZE",
        "WAVELENGTH", "PIXEL_PITCH", "INPUT_TO_FIRST_LAYER_DISTANCE", "LAYER_DISTANCE",
        "DETECTOR_DISTANCE", "NONLINEAR_DISTANCE",
        "NUM_DIFFRACTION_LAYERS", "USE_NONLINEAR",
        "NONLINEAR_CONFIG", "DETECTOR_REGIONS_BASE500",
        "BATCH_SIZE", "EPOCHS", "LEARNING_RATE",
        "BUFFER_SIZE", "INPUT_ENCODING", "INPUT_BASE_PHASE",
        "INPUT_PHASE_SCALE", "INPUT_INTENSITY_SCALE",
        "MATERIAL_REFRACTIVE_INDEX", "AIR_REFRACTIVE_INDEX",
        "PEA2PBI4_CONFIG",
    ]
    missing = [name for name in required if not hasattr(config, name)]
    if missing:
        raise AttributeError(
            "configs_PEA2PBI4.py 缺少以下配置项：" + ", ".join(missing)
        )

    if config.GRID_SIZE <= 0 or config.UPSAMPLE_SIZE <= 0:
        raise ValueError("GRID_SIZE 和 UPSAMPLE_SIZE 必须为正数。")
    if config.UPSAMPLE_SIZE > config.GRID_SIZE:
        raise ValueError("UPSAMPLE_SIZE 不能大于 GRID_SIZE。")
    if config.NUM_DIFFRACTION_LAYERS < 1:
        raise ValueError("NUM_DIFFRACTION_LAYERS 至少为 1。")
    if config.BATCH_SIZE < 1 or config.EPOCHS < 1:
        raise ValueError("BATCH_SIZE 和 EPOCHS 必须为正数。")
    if config.WAVELENGTH <= 0 or config.PIXEL_PITCH <= 0:
        raise ValueError("WAVELENGTH 和 PIXEL_PITCH 必须为正数。")
    if config.INPUT_TO_FIRST_LAYER_DISTANCE < 0:
        raise ValueError("INPUT_TO_FIRST_LAYER_DISTANCE 不能为负数。")
    if config.LAYER_DISTANCE < 0:
        raise ValueError("LAYER_DISTANCE 不能为负数。")
    if config.DETECTOR_DISTANCE < 0:
        raise ValueError("DETECTOR_DISTANCE 不能为负数。")

    expected_gaps = config.NUM_DIFFRACTION_LAYERS - 1
    if len(config.NONLINEAR_CONFIG) != expected_gaps:
        raise ValueError(
            f"10 层衍射层应有 {expected_gaps} 个间隔配置，"
            f"当前为 {len(config.NONLINEAR_CONFIG)} 个。"
        )

    pea = config.PEA2PBI4_CONFIG
    for key in (
        "delta_T_NL", "I_char_GW_cm2", "T_ns",
        "intensity_scale_GW_cm2_per_unit"
    ):
        if key not in pea:
            raise ValueError(f"PEA2PBI4_CONFIG 缺少参数：{key}")
    if pea["intensity_scale_GW_cm2_per_unit"] <= 0:
        raise ValueError("PEA2PbI4 光强标定系数必须大于 0。")

    for i, gap_cfg in enumerate(config.NONLINEAR_CONFIG):
        if gap_cfg.get("enabled", False):
            if gap_cfg.get("activation", "").lower() != "pea2pbi4":
                raise ValueError(
                    f"第 {i + 1} 个间隔启用了 "
                    f"{gap_cfg.get('activation')}，"
                    "本入口预期所有启用层均使用 pea2pbi4。"
                )


def make_train_validation_split(images, labels, validation_size, seed):
    """从原始训练集固定划分验证集，不触碰官方测试集。"""
    n_samples = len(images)
    if len(labels) != n_samples:
        raise ValueError("训练图像数量与标签数量不一致。")
    if not 0 < validation_size < n_samples:
        raise ValueError(
            f"VALIDATION_SIZE 应在 1 到 {n_samples - 1} 之间。"
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    val_indices = indices[:validation_size]
    train_indices = indices[validation_size:]

    return (
        images[train_indices], labels[train_indices],
        images[val_indices], labels[val_indices],
    )


def labels_to_int(labels):
    """兼容整数标签和 one-hot 标签。"""
    labels = np.asarray(labels)
    if labels.ndim == 1:
        return labels.astype(np.int64)
    if labels.ndim == 2:
        return np.argmax(labels, axis=1).astype(np.int64)
    raise ValueError(f"不支持的标签形状：{labels.shape}")


def make_detector_plane_model(model):
    """提取探测器前传播平面的复振幅，用于可视化，不参与训练。"""
    try:
        output_tensor = model.get_layer("propagation_to_detector").output
    except ValueError as exc:
        raise RuntimeError(
            "模型中找不到 propagation_to_detector 层，"
            "无法提取探测平面光强。"
        ) from exc
    return tf.keras.Model(inputs=model.inputs, outputs=output_tensor)


def main():
    set_reproducibility(RANDOM_SEED)
    validate_config(CFG)
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    os.makedirs(CFG.GRAY_IMAGE_DIR, exist_ok=True)

    print("\n========== PEA2PbI4 D2NN 实验配置 ==========")
    print("配置模块：configs_PEA2PBI4")
    print(f"波长：{CFG.WAVELENGTH * 1e9:.3f} nm")
    print(f"网格：{CFG.GRID_SIZE} × {CFG.GRID_SIZE}")
    print(f"衍射层：{CFG.NUM_DIFFRACTION_LAYERS}")
    print(f"batch size：{CFG.BATCH_SIZE}")
    print(f"epochs：{CFG.EPOCHS}")
    print(f"学习率：{CFG.LEARNING_RATE}")
    print(f"非线性总开关：{CFG.USE_NONLINEAR}")
    print(f"权重文件：{CFG.WEIGHTS_PATH}")

    # --------------------------------------------------------
    # 1. 读取数据并划分 train / validation / test
    # --------------------------------------------------------
    train_images_all, train_labels_all, test_images, test_labels = (
        load_dataset(CFG.DATA_DIR)
    )

    (
        train_images, train_labels,
        val_images, val_labels
    ) = make_train_validation_split(
        train_images_all,
        train_labels_all,
        validation_size=VALIDATION_SIZE,
        seed=RANDOM_SEED
    )

    print("\n========== 数据集划分 ==========")
    print(f"训练集：{len(train_images)}")
    print(f"验证集：{len(val_images)}")
    print(f"测试集：{len(test_images)}（训练阶段不参与调参）")

    train_dataset = build_dataset(
        train_images,
        train_labels,
        config=CFG,
        training=True,
        seed=RANDOM_SEED
    )
    val_dataset = build_dataset(
        val_images,
        val_labels,
        config=CFG,
        training=False,
        seed=RANDOM_SEED
    )
    test_dataset = build_dataset(
        test_images,
        test_labels,
        config=CFG,
        training=False,
        seed=RANDOM_SEED
    )

    example_fields, example_labels = next(iter(train_dataset.take(1)))
    print("输入光场 batch shape：", example_fields.shape)
    print("输入光场 dtype：", example_fields.dtype)
    print("标签 batch shape：", example_labels.shape)

    # --------------------------------------------------------
    # 2. 构建模型
    # --------------------------------------------------------
    model = build_d2nn(CFG)
    model.summary()

    actual_nonlinear_layers = [
        layer for layer in model.layers
        if layer.__class__.__name__ == "NonlinearActivation"
    ]
    expected_nonlinear_layers = (
        sum(bool(c.get("enabled", False)) for c in CFG.NONLINEAR_CONFIG)
        if CFG.USE_NONLINEAR else 0
    )
    print("\n========== 非线性结构检查 ==========")
    print("配置预期非线性层数量：", expected_nonlinear_layers)
    print("模型实际非线性层数量：", len(actual_nonlinear_layers))
    if len(actual_nonlinear_layers) != expected_nonlinear_layers:
        raise RuntimeError(
            "模型实际非线性层数量与配置不一致，请检查 D2NNpy_model.py。"
        )

    # --------------------------------------------------------
    # 3. 传播几何
    # --------------------------------------------------------
    geometry = calculate_propagation_geometry(
        num_diffraction_layers=CFG.NUM_DIFFRACTION_LAYERS,
        input_to_first_layer_distance=CFG.INPUT_TO_FIRST_LAYER_DISTANCE,
        layer_distance=CFG.LAYER_DISTANCE,
        detector_distance=CFG.DETECTOR_DISTANCE,
        use_nonlinear=CFG.USE_NONLINEAR,
        nonlinear_distance=CFG.NONLINEAR_DISTANCE,
        nonlinear_config=CFG.NONLINEAR_CONFIG,
    )
    print_propagation_geometry(geometry)

    # --------------------------------------------------------
    # 4. 编译与训练前梯度检查
    # --------------------------------------------------------
    def loss_function(y_true, detector_intensity):
        y_true = tf.cast(y_true, tf.float32)
        detector_intensity = tf.cast(detector_intensity, tf.float32)
        return tf.reduce_mean(tf.square(detector_intensity - y_true))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=CFG.LEARNING_RATE,
            clipnorm=1.0
        ),
        loss=loss_function,
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(
                name="categorical_accuracy"
            )
        ],
    )

    x_batch, y_batch = next(iter(train_dataset))
    with tf.GradientTape() as tape:
        pred_batch = model(x_batch, training=True)
        print("\n========== 探测器输出诊断 ==========")

        pred_np = pred_batch.numpy()
        label_np = y_batch.numpy()

        print("预测输出形状:", pred_np.shape)
        print("预测输出最小值:", np.min(pred_np))
        print("预测输出最大值:", np.max(pred_np))
        print("预测输出平均值:", np.mean(pred_np))
        print("预测输出总和均值:", np.mean(np.sum(pred_np, axis=1)))

        print("\n第一个样本的探测器输出:")
        print(pred_np[0])

        print("\n第一个样本的真实标签:")
        print(label_np[0])

        print("\n预测类别:", np.argmax(pred_np[0]))
        print("真实类别:", np.argmax(label_np[0]))

        print("\n========== 输出尺度检查 ==========")

        print(
            "预测输出与标签的最大绝对差:",
            np.max(np.abs(pred_np - label_np))
        )

        print(
            "预测输出非零比例:",
            np.mean(np.abs(pred_np) > 1e-8)
        )
        initial_loss = loss_function(y_batch, pred_batch)
    gradients = tape.gradient(initial_loss, model.trainable_variables)

    print("\n========== 训练前梯度检查 ==========")
    print("初始 loss：", float(initial_loss.numpy()))
    for variable, grad in zip(model.trainable_variables, gradients):
        if grad is None:
            print(variable.name, "梯度为 None")
            continue
        finite = bool(tf.reduce_all(tf.math.is_finite(grad)).numpy())
        max_abs = float(tf.reduce_max(tf.abs(grad)).numpy())
        print(
            f"{variable.name}: max|grad|={max_abs:.6g}, "
            f"all_finite={finite}"
        )
        if not finite:
            raise FloatingPointError(
                f"{variable.name} 出现 NaN/Inf 梯度，停止训练。"
            )

    # --------------------------------------------------------
    # 5. 断点加载、checkpoint 与训练
    # --------------------------------------------------------
    if CFG.KEEP_TRAINING:
        if not os.path.isfile(CFG.WEIGHTS_PATH):
            raise FileNotFoundError(
                "KEEP_TRAINING=True，但找不到 PEA2PbI4 权重："
                + CFG.WEIGHTS_PATH
            )
        model.load_weights(CFG.WEIGHTS_PATH)
        print("已加载已有 PEA2PbI4 权重，继续训练。")

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=CFG.WEIGHTS_PATH,
        save_weights_only=True,
        save_freq="epoch",
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )

    callbacks = [
        checkpoint,
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    history = model.fit(
        train_dataset,
        epochs=CFG.EPOCHS,
        validation_data=val_dataset,
        callbacks=callbacks,
        verbose=1,
    )

    # 重新加载验证集 val_loss 最优权重，再进行一次最终测试。
    if os.path.isfile(CFG.WEIGHTS_PATH):
        model.load_weights(CFG.WEIGHTS_PATH)
        print("已恢复验证集 loss 最优权重。")

    plot_training_history(
        history=history,
        save_path=CFG.HISTORY_FIGURE_PATH,
        show=True,
    )

    # --------------------------------------------------------
    # 6. 只在训练完成后评估官方测试集
    # --------------------------------------------------------
    test_metrics = model.evaluate(
        test_dataset,
        return_dict=True,
        verbose=1
    )
    detector_outputs = model.predict(test_dataset, verbose=1)
    predicted_labels = np.argmax(detector_outputs, axis=1)
    true_labels = labels_to_int(test_labels)
    argmax_accuracy = float(np.mean(predicted_labels == true_labels))

    print("\n========== 最终测试结果 ==========")
    print("测试集指标：", test_metrics)
    print(f"Argmax accuracy：{argmax_accuracy:.4%}")

    confusion, confusion_accuracy = plot_confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        class_names=CLASS_NAMES,
        save_path=CFG.CONFUSION_MATRIX_PATH,
        show=True,
    )
    print("混淆矩阵准确率：", confusion_accuracy)

    # --------------------------------------------------------
    # 7. 探测器布局图
    # --------------------------------------------------------
    detector_regions = scaled_detector_regions(
        CFG.GRID_SIZE,
        CFG.DETECTOR_REGIONS_BASE500
    )
    plot_detector_layout(
        grid_size=CFG.GRID_SIZE,
        detector_regions=detector_regions,
        save_path=CFG.DETECTOR_LAYOUT_PATH,
        show=True,
    )

    # --------------------------------------------------------
    # 8. 导出衍射层相位与高度图
    # --------------------------------------------------------
    phase_maps = extract_phase_maps(
        model,
        CFG.NUM_DIFFRACTION_LAYERS
    )

    delta_n = (
        CFG.MATERIAL_REFRACTIVE_INDEX
        - CFG.AIR_REFRACTIVE_INDEX
    )
    if delta_n <= 0:
        raise ValueError(
            "用于相位高度图的 MATERIAL_REFRACTIVE_INDEX "
            "必须大于 AIR_REFRACTIVE_INDEX。"
        )

    height_map = phase_to_height(
        phase_maps,
        wavelength=CFG.WAVELENGTH,
        delta_n=delta_n,
    )
    save_height_map(height_map, CFG.HEIGHT_MAP_PATH)

    export_height_maps_as_images(
        height_map=height_map,
        save_dir=CFG.GRAY_IMAGE_DIR,
        wavelength=CFG.WAVELENGTH,
        delta_n=delta_n,
    )

    # 保存便于后续复查的 numpy 数组。
    np.save(
        os.path.join(CFG.RESULTS_DIR, "PEA2PbI4_phase_maps.npy"),
        phase_maps
    )

    # --------------------------------------------------------
    # 9. 可选：查看各层场分布
    # --------------------------------------------------------
    if RUN_LAYER_DIAGNOSTICS:
        from utils import view_d2nn_layers

        detector_plane_model = make_detector_plane_model(model)
        selected_fields = detector_plane_model.predict(
            next(iter(test_dataset.take(1)))[0][:1],
            verbose=0
        )
        del selected_fields  # 这里只做轻量探测面输出验证。

        first_test_batch, first_test_labels = next(iter(test_dataset.take(1)))
        view_d2nn_layers(
            model=model,
            sample_field=first_test_batch.numpy(),
            sample_index=0,
            save_path=CFG.LAYER_DIAGNOSTICS_PATH,
            input_images=test_images[:len(first_test_batch)],
            input_labels=true_labels[:len(first_test_batch)],
        )

    # --------------------------------------------------------
    # 10. 保存完整实验记录
    # --------------------------------------------------------
    record_path = save_training_record(
        model=model,
        config=CFG,
        history=history,
        test_metrics=test_metrics,
        delta_n=delta_n,
        argmax_test_accuracy=argmax_accuracy,
        geometry=geometry,
        extra_metrics={
            "confusion_matrix_accuracy": confusion_accuracy,
            "confusion_matrix": confusion,
            "train_samples": len(train_images),
            "validation_samples": len(val_images),
            "test_samples": len(test_images),
            "random_seed": RANDOM_SEED,
            "weights_path": CFG.WEIGHTS_PATH,
            "validation_size": VALIDATION_SIZE,
        },
    )

    print("\n========== PEA2PbI4 实验完成 ==========")
    print("权重：", CFG.WEIGHTS_PATH)
    print("实验记录：", record_path)
    print("高度图：", CFG.HEIGHT_MAP_PATH)
    print("灰度高度图目录：", CFG.GRAY_IMAGE_DIR)


if __name__ == "__main__":
    main()
