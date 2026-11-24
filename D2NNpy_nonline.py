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
    preprocess,
    build_dataset,
    phase_to_height,
    save_height_map,
)
# 角谱传波工具、非线性激活函数、网络结构(已在model中完成，只导入探测器区域数据)
from layers import (
    AngularSpectrumPropagation,
    NonlinearActivation,
    PhaseConstraint,
    DiffractionLayer,
    Detector,
    scaled_detector_regions
)
# 神经网络模型
from model import build_d2nn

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


# --------------------------- 6. 训练与保存 ---------------------------
def loss_function(y_true, detector_intensity):
    """沿用原笔记本的 MSE 目标；输出是区域平均光强，不是概率。"""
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
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss=loss_function,
    metrics=[tf.keras.metrics.CategoricalAccuracy(name="categorical_accuracy")],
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
    verbose=1,
)

early_stopping = tf.keras.callbacks.EarlyStopping(      #损失不变3轮早停
    monitor="val_loss", patience=3, restore_best_weights=True
)

history = D2NN.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=test_dataset,
    callbacks=[checkpoint, early_stopping],
)


# 训练曲线。
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history.get("loss", []), label="train loss")
axes[0].plot(history.history.get("val_loss", []), label="validation loss")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
acc_key = "categorical_accuracy"
if acc_key in history.history:
    axes[1].plot(history.history[acc_key], label="train accuracy")
    axes[1].plot(history.history.get("val_" + acc_key, []), label="validation accuracy")
axes[1].set_title("Categorical accuracy")
axes[1].set_xlabel("Epoch")
axes[1].legend()
plt.tight_layout()
plt.show()

# --------------------------- 7. 评估 ---------------------------
test_metrics = D2NN.evaluate(test_dataset, return_dict=True, verbose=1)
print("测试集指标:", test_metrics)


# --------------------------- 7.1 混淆矩阵与随机测试结果可视化 ---------------------------
# Fashion-MNIST 标签顺序；若本地数据实际为普通 MNIST，类别名称需相应修改。
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# 先对整个测试集进行预测。Detector 输出的是 10 个探测区域的平均光强，
# 因此以光强最大的探测区域作为网络预测类别。
test_detector_outputs = D2NN.predict(test_dataset, verbose=1)
predicted_labels = np.argmax(test_detector_outputs, axis=1)
true_labels = test_labels.astype(np.int32)

# 使用 NumPy 统计混淆矩阵，避免额外引入绘图依赖。
confusion = np.zeros((10, 10), dtype=np.int64)
np.add.at(confusion, (true_labels, predicted_labels), 1)

test_accuracy = float(np.mean(predicted_labels == true_labels))
print(f"测试集分类准确率（argmax）: {test_accuracy:.4%}")

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(confusion, cmap="Blues")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="样本数量")
ax.set(
    title=f"Confusion Matrix (Test Accuracy: {test_accuracy:.2%})",
    xlabel="Predicted label",
    ylabel="True label",
    xticks=np.arange(10),
    yticks=np.arange(10),
)
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
ax.set_yticklabels(CLASS_NAMES)

# 在每个格子中标注数量；对角线使用较深文字以便阅读。
threshold = confusion.max() / 2.0 if confusion.size else 0
for row in range(10):
    for col in range(10):
        ax.text(
            col, row, f"{confusion[row, col]}",
            ha="center", va="center",
            color="white" if confusion[row, col] > threshold else "black",
            fontsize=8,
        )

fig.tight_layout()
fig.savefig(CONFUSION_MATRIX_PATH, dpi=300, bbox_inches="tight")
plt.show()
print(f"混淆矩阵已保存：{CONFUSION_MATRIX_PATH}")

# 构造一个共享 D2NN 权重的辅助模型，输出最后传播到探测器平面的复数光场。
# 取模平方得到探测器平面的二维光强分布，用于结果组图的第 2 列。
detector_plane_model = tf.keras.Model(
    inputs=D2NN.input,
    outputs=D2NN.get_layer("propagation_to_detector").output,
    name="D2NN_detector_plane_visualization",
)

# 随机抽取最多 10 张测试图像；固定随机种子便于复现实验图。
NUM_VISUALIZATION_SAMPLES = min(10, len(test_images))
VISUALIZATION_RANDOM_SEED = 42
rng = np.random.default_rng(VISUALIZATION_RANDOM_SEED)
selected_indices = rng.choice(
    len(test_images), size=NUM_VISUALIZATION_SAMPLES, replace=False
)

# 使用与测试阶段完全相同的 preprocess 函数生成输入复数光场。
selected_fields = np.stack([
    preprocess_image(test_images[idx]).numpy()
    for idx in selected_indices
]).astype(np.complex64)

# 获取最后探测平面的光强，以及对应的 10 个探测器输出。
detector_plane_fields = detector_plane_model.predict(
    selected_fields, batch_size=BATCH_SIZE, verbose=0
)
detector_plane_intensity = np.abs(detector_plane_fields) ** 2
selected_detector_outputs = test_detector_outputs[selected_indices]
selected_true_labels = true_labels[selected_indices]
selected_predicted_labels = predicted_labels[selected_indices]

# 10 行 × 5 列：
# 输入图像 | 探测平面光强 | 10 个探测器读数 | 真实标签 | 识别标签
fig, axes = plt.subplots(
    NUM_VISUALIZATION_SAMPLES, 5,
    figsize=(19, max(3.0 * NUM_VISUALIZATION_SAMPLES, 8)),
    squeeze=False,
    gridspec_kw={"width_ratios": [1.0, 1.0, 1.8, 0.75, 0.75]},
)

column_titles = [
    "Input image",
    "Output intensity",
    "Detector results",
    "True label",
    "Predicted label",
]
for col, title in enumerate(column_titles):
    axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=12)

# 获取10个探测器在实际56×56网格中的坐标
detector_regions = scaled_detector_regions(GRID_SIZE)

for row, sample_idx in enumerate(selected_indices):
    # 第 1 列：原始 28×28 灰度输入图像。
    ax = axes[row, 0]
    ax.imshow(test_images[sample_idx].squeeze(), cmap="gray", vmin=0, vmax=255)
    ax.set_ylabel(f"Sample {row + 1}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    # 第 2 列：最后探测平面的二维光强分布，并标注10个探测器区域
    ax = axes[row, 1]
    output_image = detector_plane_intensity[row]

    # 显示探测平面光强
    im_out = ax.imshow(
        output_image,
        cmap="inferno",
        interpolation="nearest"
    )

    # 逐个绘制探测器矩形框
    for detector_id, (x0, x1, y0, y1) in enumerate(detector_regions):
        # 绘制矩形框
        rect = Rectangle(
            (y0 - 0.5, x0 - 0.5),
            y1 - y0,
            x1 - x0,
            linewidth=1.5,
            edgecolor="cyan",
            facecolor="none"
        )

        ax.add_patch(rect)

        # 在矩形中心标注探测器编号
        ax.text(
            (y0 + y1 - 1) / 2,
            (x0 + x1 - 1) / 2,
            str(detector_id),
            color="white",
            fontsize=6,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(
                facecolor="black",
                alpha=0.65,
                edgecolor="none",
                pad=0.5
            )
        )

    ax.set_xticks([])
    ax.set_yticks([])

    # 第 3 列：10 个探测区域的平均光强。
    ax = axes[row, 2]
    values = selected_detector_outputs[row]
    bar_colors = [
        "tab:orange" if cls == selected_predicted_labels[row] else "steelblue"
        for cls in range(10)
    ]
    ax.bar(np.arange(10), values, color=bar_colors, width=0.8)
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels([str(i) for i in range(10)], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("Detector / class", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # 第 4 列：真实类别标签。
    true_id = int(selected_true_labels[row])
    ax = axes[row, 3]
    ax.axis("off")
    ax.text(
        0.5, 0.5,
        f"{true_id}\n{CLASS_NAMES[true_id]}",
        ha="center", va="center", fontsize=10,
    )

    # 第 5 列：预测类别标签；正确/错误分别用不同颜色标识。
    pred_id = int(selected_predicted_labels[row])
    ax = axes[row, 4]
    ax.axis("off")
    ax.text(
        0.5, 0.5,
        f"{pred_id}\n{CLASS_NAMES[pred_id]}",
        ha="center", va="center", fontsize=10,
        color="green" if pred_id == true_id else "red",
        fontweight="bold",
    )

fig.suptitle(
    "Random Test Samples: Input / Detector-plane Output / Detector Readings / Labels",
    fontsize=14, y=1.002,
)
fig.tight_layout()
random_results_path = os.path.join(RESULTS_DIR, "random_test_results_10x5.png")
fig.savefig(random_results_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"随机测试结果 10×5 组图已保存：{random_results_path}")

# 同时保存混淆矩阵数值、测试集预测结果和本次随机抽样索引，便于后续分析。
np.save(os.path.join(RESULTS_DIR, "confusion_matrix.npy"), confusion)
np.savez(
    os.path.join(RESULTS_DIR, "test_predictions.npz"),
    true_labels=true_labels,
    predicted_labels=predicted_labels,
    detector_outputs=test_detector_outputs,
    selected_indices=selected_indices,
)
print("混淆矩阵数据和测试集预测结果已保存。")

# --------------------------- 8. 相位权重 -> 相对高度图 ---------------------------
phase_maps = []

for i in range(NUM_DIFFRACTION_LAYERS):

    layer_name = f"diffraction_layer_{i + 1}"

    layer = D2NN.get_layer(layer_name)

    phase = np.mod(
        layer.phase.numpy(),
        2.0 * np.pi
    )

    phase_maps.append(phase)

phase_maps = np.asarray(
    phase_maps,
    dtype=np.float32
)

# 调用工具函数进行相位到高度的转换
height_map = phase_to_height(phase_maps)

# 保存高度图
save_height_map(
    height_map,
    HEIGHT_MAP_PATH
)
print(f"所有衍射层高度图已保存：{HEIGHT_MAP_PATH}")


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
    use_nonline=USE_NONLINEAR,
    nonlinear_config=NONLINEAR_CONFIG,
)
