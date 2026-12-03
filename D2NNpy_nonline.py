# -*- coding: utf-8 -*-
"""

1. Fashion-MNIST 灰度图 -> 单位振幅复数相位光场；
2. 两个可训练的相位调制层，层间采用角谱法传播；
3. 最后一段自由空间传播；
4. 10 个探测区域的平均光强作为分类输出；
5. 训练、保存/加载权重，并将相位转换为相对高度图。

"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
import datetime
from matplotlib.patches import Rectangle

#  MNIST 读取器、保存工具、光强查看器
from utils import (
    save_training_record,
    load_dataset,
    preprocess_image,
    build_dataset,
    phase_to_height,
    save_height_map,
    extract_phase_maps,
    export_height_maps_as_images,
    calculate_propagation_geometry,
    print_propagation_geometry,
    view_d2nn_layers,
    plot_training_history,
    plot_confusion_matrix,
    plot_random_test_results,
    plot_detector_layout,
)
# 角谱传波工具、非线性激活函数、网络结构(已在model中完成，只导入探测器区域数据)
from layers import (
    scaled_detector_regions
)
# 神经网络模型
from D2NNpy_model import build_d2nn

from configs import (
    # 路径项
    DATA_DIR,
    RESULTS_DIR,
    WEIGHTS_PATH,
    HEIGHT_MAP_PATH,
    GRAY_IMAGE_DIR,
    CONFUSION_MATRIX_PATH,
    # 光学参数项
    UPSAMPLE_SIZE,
    GRID_SIZE,
    NUM_DIFFRACTION_LAYERS,
    PIXEL_PITCH,
    WAVELENGTH,
    LAYER_DISTANCE,
    DETECTOR_DISTANCE,
    NONLINEAR_DISTANCE,
    MATERIAL_REFRACTIVE_INDEX,
    AIR_REFRACTIVE_INDEX,
    # 神经网络参数项
    BUFFER_SIZE,
    BATCH_SIZE,
    EPOCHS,
    KEEP_TRAINING,
    LEARNING_RATE,
    USE_NONLINEAR,
    NONLINEAR_CONFIG,
    # 探测器定义
    DETECTOR_REGIONS_BASE500
)

# --------------------------- 1. 配置参数 ---------------------------

os.makedirs(RESULTS_DIR, exist_ok=True)

# --------------------------- 2. 从本地读取 MNIST/Fashion-MNIST 文件 ---------------------------
# 读取数据
train_images, train_labels, test_images, test_labels = load_dataset()

# 构建训练集
train_dataset = build_dataset(
    train_images,
    train_labels,
    training=True
)

# 构建测试集
test_dataset = build_dataset(
    test_images,
    test_labels,
    training=False
)

# 检查预处理输出尺寸和 dtype。
example_fields, example_labels = next(iter(test_dataset.take(1)))
print("输入光场 batch shape:", example_fields.shape)
print("输入光场 dtype:", example_fields.dtype)
print("标签 batch shape:", example_labels.shape)


# --------------------------- 3. 角谱传播工具 ---------------------------
# 导入


# --------------------------- 4. 可训练衍射层 ---------------------------
# 导入


# ==================== 5. 自定义非线性激活层 ====================
# 导入


# --------------------------- 5. 探测器 ---------------------------
# 导入


# --------------------------- 6. D2NN 网络 ---------------------------
# 导入
D2NN = build_d2nn()
D2NN.summary()


# ==================== 传播距离 ====================
geometry = calculate_propagation_geometry(
    num_diffraction_layers=NUM_DIFFRACTION_LAYERS,
    layer_distance=LAYER_DISTANCE,
    detector_distance=DETECTOR_DISTANCE,
    use_nonlinear=USE_NONLINEAR,
    nonlinear_distance=NONLINEAR_DISTANCE,
    nonlinear_config=NONLINEAR_CONFIG
)

print_propagation_geometry(geometry)

# ==================== 各网络层光强诊断 ====================
# 首先检查当前模型中实际构建了哪些层
print("\n========== 当前网络非线性结构检查 ==========")
print("全局非线性开关：", USE_NONLINEAR)
print("衍射层数量：", NUM_DIFFRACTION_LAYERS)
print("非线性配置数量：", len(NONLINEAR_CONFIG))
print("\n各间隔非线性配置：")

for i, config in enumerate(NONLINEAR_CONFIG):

    print(
        f"衍射层 {i + 1} -> 衍射层 {i + 2}: "
        f"enabled={config['enabled']}, "
        f"activation={config['activation']}, "
        f"params={config['params']}"
    )

print("\n实际构建的网络层：")

for layer in D2NN.layers:
    print(
        f"{layer.name:<35} "
        f"{layer.__class__.__name__}"
    )

actual_nonlinear_count = sum(
    1 for layer in D2NN.layers
    if layer.__class__.__name__ == "NonlinearActivation"
)

print("\n实际非线性层数量：", actual_nonlinear_count)

# 取一个测试样本
debug_fields, debug_labels = next(
    iter(test_dataset.take(1))
)

# 查看网络各层的光强和相位
view_d2nn_layers(
    model=D2NN,
    sample_field=debug_fields.numpy(),
    sample_index=0,
    save_path=os.path.join(
        RESULTS_DIR,
        "layer_viewer_before_training.png"
    ),
    input_images=test_images[:len(debug_fields)],
    input_labels=np.argmax(
        debug_labels.numpy(),
        axis=1
    )
)


# --------------------------- 6. 训练与保存 ---------------------------
def loss_function(y_true, detector_intensity):
    """MSE 目标；输出是区域平均光强。"""
    y_true = tf.cast(y_true, tf.float32)
    detector_intensity = tf.cast(detector_intensity, tf.float32)
    return tf.reduce_mean(tf.square(detector_intensity - y_true))


lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(   #学习率每经过100000步下降一次
    initial_learning_rate=LEARNING_RATE,
    decay_steps=100000,
    decay_rate=0.96,
    staircase=True,
)
D2NN.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0),
    loss=loss_function,
    metrics=[tf.keras.metrics.CategoricalAccuracy(name="categorical_accuracy")],
)

# ==================== 训练前梯度检查 ====================

x_batch, y_batch = next(iter(train_dataset))

with tf.GradientTape() as tape:

    predictions = D2NN(
        x_batch,
        training=True
    )

    loss = loss_function(
        y_batch,
        predictions
    )

gradients = tape.gradient(
    loss,
    D2NN.trainable_variables
)

print("\n========== 梯度检查 ==========")
print("初始 Loss:", loss.numpy())

for variable, grad in zip(
    D2NN.trainable_variables,
    gradients
):

    if grad is None:
        print(variable.name, "梯度为 None")
        continue

    finite = tf.reduce_all(
        tf.math.is_finite(grad)
    )

    print(
        variable.name,
        "梯度最大值:",
        tf.reduce_max(tf.abs(grad)).numpy(),
        "梯度是否全部有限:",
        finite.numpy()
    )


if KEEP_TRAINING:
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"设置 KEEP_TRAINING=True，但找不到权重文件：{WEIGHTS_PATH}"
        )
    D2NN.load_weights(WEIGHTS_PATH)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=WEIGHTS_PATH,
    save_weights_only=True,
    save_freq="epoch",
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    verbose=1,
)

early_stopping = tf.keras.callbacks.EarlyStopping(      #损失不变3轮早停
    monitor="val_loss", patience=3, restore_best_weights=True
)

history = D2NN.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=test_dataset,
    callbacks=[checkpoint, early_stopping, tf.keras.callbacks.TerminateOnNaN()],
)


# 训练曲线。
plot_training_history(
    history=history,
    save_path=os.path.join(
        RESULTS_DIR,
        "training_history.png"
    ),
    show=True
)


# --------------------------- 7. 评估 ---------------------------
test_metrics = D2NN.evaluate(test_dataset, return_dict=True, verbose=1)
print("测试集指标:", test_metrics)

# 基于探测器最大光强计算分类准确率
# 获取模型预测结果
detector_outputs = D2NN.predict(test_dataset, verbose=1)

# 预测类别：模型输出为 (样本数, 10)
predicted_labels = np.argmax(detector_outputs, axis=1)

# 真实标签：兼容 one-hot 和整数标签
test_labels = np.asarray(test_labels)

if test_labels.ndim == 2:
    true_labels = np.argmax(test_labels, axis=1)
elif test_labels.ndim == 1:
    true_labels = test_labels.astype(np.int64)
else:
    raise ValueError(
        f"不支持的 test_labels 维度：{test_labels.shape}"
    )

# 计算准确率
test_accuracy = np.mean(predicted_labels == true_labels)

print(f"测试集 Argmax 准确率: {test_accuracy:.4%}")

print(f"基于探测器最大光强的分类准确率: {test_accuracy:.4%}")


# --------------------------- 8. 相位权重 -> 相对高度图 ---------------------------
phase_maps = extract_phase_maps(
    D2NN,
    NUM_DIFFRACTION_LAYERS
)

height_map = phase_to_height(phase_maps)

save_height_map(
    height_map,
    HEIGHT_MAP_PATH
)

export_height_maps_as_images(
    height_map,
    GRAY_IMAGE_DIR,
    WAVELENGTH,
    MATERIAL_REFRACTIVE_INDEX - AIR_REFRACTIVE_INDEX
)


# --------------------------- 所有衍射层高度图可视化 ---------------------------
num_layers = height_map.shape[0]

fig, axes = plt.subplots(
    1,
    num_layers,
    figsize=(4 * num_layers, 4),
    squeeze=False
)

for i in range(num_layers):
    ax = axes[0, i]

    im = ax.imshow(height_map[i] * 1e3, cmap="viridis")
    ax.set_title(f"Layer {i + 1} height (mm)")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

# --------------------------- 9. 探测区域布局可视化 ---------------------------
detector_plane = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
for x0, x1, y0, y1 in scaled_detector_regions(GRID_SIZE):
    detector_plane[x0:x1, y0:y1] = 1.0
plt.figure(figsize=(6, 6))
plt.imshow(detector_plane, cmap="gray", vmin=0, vmax=1)
plt.title(f"10 detector regions on {GRID_SIZE}x{GRID_SIZE} grid")
plt.xlabel("y pixel")
plt.ylabel("x pixel")
plt.tight_layout()
plt.show()

# --------------------------- 10.导出所有衍射层的灰度图 ---------------------------
# 保存目录
os.makedirs(GRAY_IMAGE_DIR, exist_ok=True)

# 两个衍射层使用相同的高度映射范围，便于比较
# 理论最大高度对应 2*pi 相位延迟
DELTA_N = (
    MATERIAL_REFRACTIVE_INDEX
    - AIR_REFRACTIVE_INDEX
)

if DELTA_N <= 0:
    raise ValueError("材料折射率差必须为正。")
max_height = WAVELENGTH / DELTA_N

for i in range(height_map.shape[0]):
    layer_height = height_map[i]

    gray = np.clip(layer_height / max_height, 0.0, 1.0)
    gray = np.round(gray * 255).astype(np.uint8)

    image = Image.fromarray(gray)
    image.save(
        os.path.join(
            GRAY_IMAGE_DIR,
            f"diffraction_layer_{i + 1}_height.png"
        )
    )

print(f"已导出 {height_map.shape[0]} 张衍射层灰度图：{GRAY_IMAGE_DIR}")


# ==================== 保存本次训练的全部实验参数 ====================

save_training_record(

    # 训练完成的模型
    model=D2NN,

    # 训练历史
    history=history,

    # 测试集评估指标
    test_metrics=test_metrics,

    # 材料与空气的折射率差
    delta_n=DELTA_N,

    # 基于探测器最大光强的分类准确率
    argmax_test_accuracy=test_accuracy,

    # 非线性层设置
    use_nonlinear=USE_NONLINEAR,
    nonlinear_config=NONLINEAR_CONFIG,
    geometry=geometry,
)
