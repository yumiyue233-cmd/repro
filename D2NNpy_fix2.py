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

# 使用本地 MNIST 读取器与数据目录配置
from utils.mnist_reader import load_mnist

from configs import (
    # 路径项
    DATA_DIR,
    RESULTS_DIR,
    WEIGHTS_PATH,
    HEIGHT_MAP_PATH,
    FILTER_HEIGHT_MAP_PATH,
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
    # 探测器定义
    DETECTOR_REGIONS_BASE500
)

# --------------------------- 1. 配置参数 ---------------------------

os.makedirs(RESULTS_DIR, exist_ok=True)

@tf.keras.utils.register_keras_serializable()       #自定义一个 Keras 约束类
class PhaseConstraint(tf.keras.constraints.Constraint):
    """将相位值限制在 [0, 2π] 范围内。"""

    def __call__(self, w):
        return tf.clip_by_value(w, 0.0, 2.0 * np.pi)

    def get_config(self):
        return {}

# --------------------------- 2. 从本地读取 MNIST/Fashion-MNIST 文件 ---------------------------
train_images, train_labels = load_mnist(path=DATA_DIR, kind="train")
test_images, test_labels = load_mnist(path=DATA_DIR, kind="t10k")

# 原始读取器通常返回 (N, 784) 图像数组，将其整理成 TensorFlow 预处理所需形状。
train_images = np.asarray(train_images).reshape(-1, 28, 28, 1).astype(np.float32)
test_images = np.asarray(test_images).reshape(-1, 28, 28, 1).astype(np.float32)
train_labels = np.asarray(train_labels).astype(np.int32).reshape(-1)
test_labels = np.asarray(test_labels).astype(np.int32).reshape(-1)

if len(train_images) != len(train_labels):
    raise ValueError("训练集图像数量与标签数量不一致。")
if len(test_images) != len(test_labels):
    raise ValueError("测试集图像数量与标签数量不一致。")

print("本地数据目录:", DATA_DIR)
print("训练集图像 shape:", train_images.shape)
print("训练集标签 shape:", train_labels.shape)
print("测试集图像 shape:", test_images.shape)
print("测试集标签 shape:", test_labels.shape)

# 将本地 NumPy 数组包装成 tf.data.Dataset，后续预处理流程保持不变。
train_raw = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
test_raw = tf.data.Dataset.from_tensor_slices((test_images, test_labels))


def preprocess(image, label):
    """将 28x28 灰度图编码成 [GRID_SIZE, GRID_SIZE] 的 complex64 光场。

    灰度值映射为相位：U = exp(i * 2*pi*I)，因此输入振幅恒为 1。
    若 GRID_SIZE > UPSAMPLE_SIZE，则将复数场在四周补零；若更小则报错。
    """
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(
        image, [UPSAMPLE_SIZE, UPSAMPLE_SIZE], method="nearest"
    )
    image = image / 255.0
    image = tf.squeeze(image, axis=-1)  # (UPSAMPLE_SIZE, UPSAMPLE_SIZE)

    phase = 2.0 * np.pi * image
    field = tf.exp(tf.complex(tf.zeros_like(phase), phase))

    if GRID_SIZE < UPSAMPLE_SIZE:
        raise ValueError("GRID_SIZE 必须大于或等于 UPSAMPLE_SIZE。")
    total_pad = GRID_SIZE - UPSAMPLE_SIZE
    pad_before = total_pad // 2
    pad_after = total_pad - pad_before
    field = tf.pad(
        field,
        paddings=[[pad_before, pad_after], [pad_before, pad_after]],
        mode="CONSTANT",
        constant_values=tf.constant(0.0 + 0.0j, dtype=tf.complex64),
    )
    label = tf.one_hot(tf.cast(label, tf.int32), depth=10)
    return tf.cast(field, tf.complex64), label


# 不默认 cache 全部复数图像，避免在内存有限的机器上占用约 GB 级 RAM。
train_dataset = (
    train_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(BUFFER_SIZE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
test_dataset = (
    test_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# 检查预处理输出尺寸和 dtype。
example_fields, example_labels = next(iter(test_dataset.take(1)))
print("输入光场 batch shape:", example_fields.shape)
print("输入光场 dtype:", example_fields.dtype)
print("标签 batch shape:", example_labels.shape)

# 显示第一批中的最多 8 张输入相位。
# fig, axes = plt.subplots(1, min(8, int(example_fields.shape[0])), figsize=(18, 3))
# if not isinstance(axes, np.ndarray):
#     axes = np.array([axes])
# for i, ax in enumerate(axes):
#     ax.imshow(np.angle(example_fields[i].numpy()), cmap="RdBu")
#     ax.set_title(f"label={int(tf.argmax(example_labels[i]).numpy())}")
#     ax.axis("off")
# plt.tight_layout()
# plt.show()

# --------------------------- 3. 角谱传播工具 ---------------------------
def make_angular_spectrum_transfer_function(
    grid_size, pixel_pitch, wavelength, distance
):
    """预先构造角谱传播传递函数 H(fx,fy)=exp(i*kz*z)。"""
    fx = np.fft.fftshift(np.fft.fftfreq(grid_size, d=pixel_pitch))
    fxx, fyy = np.meshgrid(fx, fx, indexing="xy")
    k0 = 2.0 * np.pi / wavelength
    kz_squared = k0**2 - (2.0 * np.pi * fxx)**2 - (2.0 * np.pi * fyy)**2

    # 对传播波 kz 为实数；对倏逝波 kz=i*alpha，传播因子会指数衰减。
    kz = np.sqrt(kz_squared.astype(np.complex128))
    transfer = np.exp(1j * kz * distance)
    return tf.constant(transfer.astype(np.complex64), dtype=tf.complex64)


class AngularSpectrumPropagation(tf.keras.layers.Layer):
    """固定参数的自由空间角谱传播层。输入形状为 [batch, N, N]。"""
    def __init__(self, grid_size, pixel_pitch, wavelength, distance, **kwargs):
        super().__init__(**kwargs)
        self.grid_size = int(grid_size)
        self.transfer_function = make_angular_spectrum_transfer_function(
            self.grid_size, pixel_pitch, wavelength, distance
        )

    def call(self, inputs):
        spectrum = tf.signal.fft2d(inputs)
        spectrum_centered = tf.signal.fftshift(spectrum, axes=(-2, -1))
        propagated_centered = spectrum_centered * self.transfer_function
        propagated_spectrum = tf.signal.ifftshift(
            propagated_centered, axes=(-2, -1)
        )
        return tf.signal.ifft2d(propagated_spectrum)

    def get_config(self):
        config = super().get_config()
        config.update({"grid_size": self.grid_size})
        return config


# --------------------------- 4. 可训练衍射层 ---------------------------
class DiffractionLayer(tf.keras.layers.Layer):
    """先传播固定距离，再通过可训练 phase map 调制相位。"""
    def __init__(self, grid_size, pixel_pitch, wavelength, distance, **kwargs):
        super().__init__(**kwargs)
        self.grid_size = int(grid_size)
        self.propagation = AngularSpectrumPropagation(
            grid_size, pixel_pitch, wavelength, distance,
            name="angular_spectrum"
        )

    def build(self, input_shape):
        self.phase = self.add_weight(
            name="phase",
            shape=(self.grid_size, self.grid_size),
            initializer=tf.keras.initializers.RandomUniform(
                minval=0.0,
                maxval=2.0 * np.pi
            ),
            trainable=True,
            constraint=PhaseConstraint(),
        )
        super().build(input_shape)

    def call(self, inputs):
        propagated = self.propagation(inputs)
        phase_modulation = tf.exp(
            tf.complex(tf.zeros_like(self.phase), self.phase)
        )
        return propagated * phase_modulation


# --------------------------- 5. 探测器与模型 ---------------------------
def scaled_detector_regions(grid_size):
    """把 500x500 参考坐标映射到实际网格，并检查区域非空且不越界。"""
    regions = []
    for x0_ref, x1_ref, y0_ref, y1_ref in DETECTOR_REGIONS_BASE500:
        x0 = x0_ref * grid_size // 500
        x1 = x1_ref * grid_size // 500
        y0 = y0_ref * grid_size // 500
        y1 = y1_ref * grid_size // 500
        x0, x1 = max(0, x0), min(grid_size, x1)
        y0, y1 = max(0, y0), min(grid_size, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"探测区域映射后为空：{(x0, x1, y0, y1)}。请增大 GRID_SIZE 或调整区域坐标。"
            )
        regions.append((x0, x1, y0, y1))
    return regions


class Detector(tf.keras.layers.Layer):
    """计算 10 个探测区域内的平均光强 |U|^2，输出形状 [batch, 10]。"""
    def __init__(self, grid_size, **kwargs):
        super().__init__(**kwargs)
        self.grid_size = int(grid_size)
        self.regions = scaled_detector_regions(self.grid_size)

    def call(self, inputs):
        intensity = tf.math.real(inputs * tf.math.conj(inputs))
        region_means = []
        for x0, x1, y0, y1 in self.regions:
            region_intensity = intensity[:, x0:x1, y0:y1]
            region_means.append(tf.reduce_mean(region_intensity, axis=(1, 2)))
        return tf.stack(region_means, axis=-1)


def build_d2nn():
    inputs = tf.keras.Input(
        shape=(GRID_SIZE, GRID_SIZE),
        dtype=tf.complex64,
        name="input_field"
    )

    x = inputs

    # 按指定数量依次创建可训练衍射层
    for i in range(NUM_DIFFRACTION_LAYERS):
        x = DiffractionLayer(
            GRID_SIZE,
            PIXEL_PITCH,
            WAVELENGTH,
            LAYER_DISTANCE,
            name=f"diffraction_layer_{i + 1}"
        )(x)

    # 最后一层衍射层之后传播到探测器
    x = AngularSpectrumPropagation(
        GRID_SIZE,
        PIXEL_PITCH,
        WAVELENGTH,
        DETECTOR_DISTANCE,
        name="propagation_to_detector"
    )(x)

    outputs = Detector(GRID_SIZE, name="detector")(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="D2NN_phase_only"
    )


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
    preprocess(
        tf.convert_to_tensor(test_images[idx]),
        tf.convert_to_tensor(test_labels[idx]),
    )[0].numpy()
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

    # 获取10个探测器在实际56×56网格中的坐标
    detector_regions = scaled_detector_regions(GRID_SIZE)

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
# 注意：折射率必须对应真实工作波长，以下数值沿用原笔记本，实际使用前请核实。
DELTA_N = MATERIAL_REFRACTIVE_INDEX - AIR_REFRACTIVE_INDEX
if DELTA_N <= 0:
    raise ValueError("材料折射率差必须为正。")

phase_maps = []

for i in range(NUM_DIFFRACTION_LAYERS):
    layer_name = f"diffraction_layer_{i + 1}"
    layer = D2NN.get_layer(layer_name)

    # 将相位规范到 [0, 2*pi)
    phase = np.mod(layer.phase.numpy(), 2.0 * np.pi)
    phase_maps.append(phase)

phase_maps = np.asarray(phase_maps, dtype=np.float32)

# 将相位转换为相对高度
height_map = WAVELENGTH * phase_maps / (2.0 * np.pi * DELTA_N)

print("衍射层数量:", NUM_DIFFRACTION_LAYERS)
print("相位图形状:", phase_maps.shape)
print("高度图形状:", height_map.shape)
print("高度范围 (m):", float(height_map.min()), float(height_map.max()))

np.save(HEIGHT_MAP_PATH, height_map)
print(f"所有衍射层高度图已保存：{HEIGHT_MAP_PATH}")

# 导出一个测试样本的输入相位高度图（对应原笔记本的 filter_height_map.npy）。
# 这里选测试批次中的第 4 张图；批次不足 4 张时选第 1 张。
for fields, labels in test_dataset.take(1):
    sample_index = min(3, int(fields.shape[0]) - 1)
    input_phase = np.mod(np.angle(fields[sample_index].numpy()), 2.0 * np.pi)
    filter_height_map = (
        WAVELENGTH * input_phase / (2.0 * np.pi * DELTA_N)
    ).astype(np.float32)
    np.save(FILTER_HEIGHT_MAP_PATH, filter_height_map)
    print("输入相位高度图形状:", filter_height_map.shape)
    print(
        "输入相位高度范围 (m):",
        float(filter_height_map.min()),
        float(filter_height_map.max()),
    )
    print(f"已保存：{FILTER_HEIGHT_MAP_PATH}")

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

# 保存目录
os.makedirs(RESULTS_DIR, exist_ok=True)

# TXT 文件名：包含训练时间，避免覆盖之前的记录
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
PARAMS_TXT_PATH = os.path.join(
    RESULTS_DIR,
    f"training_parameters_{timestamp}.txt"
)

# 收集训练参数
training_params = {
    # 1. 训练时间与软件环境
    "training_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "tensorflow_version": tf.__version__,
    "numpy_version": np.__version__,

    # 2. 输入图像与计算网格
    "UPSAMPLE_SIZE": UPSAMPLE_SIZE,
    "GRID_SIZE": GRID_SIZE,
    "input_image_original_size": "28x28",
    "input_image_channels": 1,
    "padding_method": "中心补零",
    "padding_each_side": (GRID_SIZE - UPSAMPLE_SIZE) // 2,

    # 3. 衍射网络结构
    "NUM_DIFFRACTION_LAYERS": NUM_DIFFRACTION_LAYERS,
    "model_name": D2NN.name,
    "input_dtype": "complex64",
    "output_classes": 10,

    # 4. 光学传播参数
    "WAVELENGTH_m": WAVELENGTH,
    "PIXEL_PITCH_m": PIXEL_PITCH,
    "LAYER_DISTANCE_m": LAYER_DISTANCE,
    "DETECTOR_DISTANCE_m": DETECTOR_DISTANCE,
    "MATERIAL_REFRACTIVE_INDEX": MATERIAL_REFRACTIVE_INDEX,
    "AIR_REFRACTIVE_INDEX": AIR_REFRACTIVE_INDEX,
    "DELTA_N": DELTA_N,

    # 5. 训练超参数
    "BATCH_SIZE": BATCH_SIZE,
    "EPOCHS_configured": EPOCHS,
    "LEARNING_RATE_initial": LEARNING_RATE,
    "KEEP_TRAINING": KEEP_TRAINING,
    "loss_function": "Mean Squared Error (MSE)",
    "optimizer": "Adam",
    "learning_rate_schedule": "ExponentialDecay",
    "decay_steps": 100000,
    "decay_rate": 0.96,
    "shuffle_buffer_size": BUFFER_SIZE,

    # 6. 模型参数量
    "trainable_parameters": int(
        np.sum([
            np.prod(w.shape)
            for w in D2NN.trainable_weights
        ])
    ),

    # 7. 保存路径
    "weights_path": WEIGHTS_PATH,
    "height_map_path": HEIGHT_MAP_PATH,
    "filter_height_map_path": FILTER_HEIGHT_MAP_PATH,
    "gray_image_dir": GRAY_IMAGE_DIR,
    "confusion_matrix": CONFUSION_MATRIX_PATH,
}

# 8. 记录实际训练历史
if "history" in globals():
    training_params["epochs_completed"] = len(
        history.history.get("loss", [])
    )
    training_params["training_loss"] = history.history.get("loss", [])
    training_params["validation_loss"] = history.history.get("val_loss", [])
    training_params["training_accuracy"] = history.history.get(
        "categorical_accuracy", []
    )
    training_params["validation_accuracy"] = history.history.get(
        "val_categorical_accuracy", []
    )

# 9. 记录最终评估结果
if "test_metrics" in globals():
    training_params["test_metrics"] = {
        key: float(value)
        for key, value in test_metrics.items()
    }

# 10. 写入 TXT 文件
with open(PARAMS_TXT_PATH, "w", encoding="utf-8") as f:
    f.write("========== D2NN 训练实验参数记录 ==========\n\n")

    for key, value in training_params.items():
        f.write(f"{key}: {value}\n")

    f.write("\n========== 模型结构 ==========\n")
    D2NN.summary(print_fn=lambda line: f.write(line + "\n"))

print(f"本次训练参数已保存至：{PARAMS_TXT_PATH}")