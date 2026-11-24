import sys
import os
import tensorflow as tf          # 导入 TensorFlow，后面用它做 FFT（快速傅里叶变换）
import numpy as np               # 导入 NumPy，做数值计算（数组、数学函数等）
from scipy.fft import fft2, ifft2
from PIL import Image            # 图像处理库，虽然这里没直接用，但可能是备用
from IPython.display import display  # 在 Notebook 中显示输出（图片等）
import matplotlib.pyplot as plt  # 绘图库，用来显示图像
#from keras.datasets import fashion_mnist  # 导入 Fashion-MNIST 数据集（6万张28x28灰度图）
from skimage.transform import resize          # 图像缩放函数
from utils.mnist_reader import load_mnist
from configs import DATA_DIR

print(tf.__version__)                 # 打印 TensorFlow 版本号

# 加载 Fashion-MNIST 数据集（训练集+测试集）
#(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
train_images, train_labels = load_mnist(path=DATA_DIR, kind='train')
test_images, test_labels = load_mnist(path=DATA_DIR, kind='t10k')

# 取第一张图片（比如一只 ankle boot 短靴）
image = train_images[0]

# 设置参数
original_size = 28        # 原始图片尺寸 28x28 像素
target_size = 200         # 最终想要的数组大小 200x200
up_sampling_size = 84     # 中间放大到的尺寸 84x84

# 1. 上采样：28x28 → 84x84（最近邻插值，保持像素值不平滑）
up_sampling_image = resize(
    image.reshape(28, 28).astype(np.float64),  # 转为 float64
    (up_sampling_size, up_sampling_size),       # 目标尺寸
    order=0,                                    # 最近邻插值
    anti_aliasing=False,                        # 关闭抗锯齿
    preserve_range=True                         # 保持原始范围 0-255
)
# 2. 零填充：84x84 → 200x200（四周补零）
pad_width = int((target_size - up_sampling_size) / 2)  # 58 像素
phase_image_padded = np.pad(
    up_sampling_image,
    pad_width,
    mode='constant',
    constant_values=0
)
# 3. 归一化到 [0, 1]
phase_image_padded = phase_image_padded / 255.0

# 把灰度图像转换为"相位图像"（phase image）
# 公式：phase_image = exp(1j * 2π * padded_image)
# 这里把归一化到 [0,1] 的像素值当作相位值（单位：圈），乘以 2π 转成弧度
# 利用欧拉公式 e^(iθ) = cos(θ) + i·sin(θ)，得到一个复数图像
# 振幅始终为 1，只有相位变化 —— 这就是一个"纯相位物体"
phase_image = np.exp(1j * 2.0 * np.pi * phase_image_padded)

rows, cols = 1, 2
fig = plt.figure(figsize=(12, 5))

# 子图1：振幅（应全为1）
fig.add_subplot(rows, cols, 1)
plt.imshow(np.absolute(phase_image), vmin=0, vmax=1)
plt.title("Amplitude |ψ|")
plt.colorbar()

# 子图2：相位（-π 到 π）
fig.add_subplot(rows, cols, 2)
plt.imshow(np.angle(phase_image), cmap='RdBu', vmin=-np.pi, vmax=np.pi)
plt.title("Phase angle")
plt.colorbar()

plt.tight_layout()
#plt.show()

#---------------------角谱计算-----------------------
# ===== 设置模拟参数 =====
def angular_spectrum_propagate_tf(u0_tf, wavelength, dx, dy, z):
    """
    使用角谱法模拟自由空间传播 (兼容 TensorFlow 输入输出)
    参数:
        u0_tf (tf.Tensor): 输入复振幅分布 (z=0 平面)，类型为 tf.complex64
        wavelength (float): 光波波长 (单位: 米)
        dx (float): 像素间距 (单位: 米)
        z (float): 传播距离 (单位: 米)
    返回:
        uz_tf (tf.Tensor): 传播后的复振幅分布，类型为 tf.complex64
    """
    # 1. 将 TensorFlow 张量转为 NumPy 数组进行科学计算
    if hasattr(u0_tf, "numpy"):
        u0_np = u0_tf.numpy()
    else:
        u0_np = np.asarray(u0_tf, dtype=np.complex128)
    M, N = u0_np.shape

    # 2. 物理参数与空间频率网格生成
    k = 2 * np.pi / wavelength
    fx = np.fft.fftfreq(N, d=dx)
    fy = np.fft.fftfreq(M, d=dx)
    FX, FY = np.meshgrid(fx, fy)

    # 3. 计算传播核 H = exp(i * kz * z)
    kz_squared = k ** 2 - (2 * np.pi * FX) ** 2 - (2 * np.pi * FY) ** 2
    # 转换为 complex128 以避免根号内出现负数时报错，正确处理倏逝波(复数 kz)
    kz = np.sqrt(kz_squared.astype(np.complex128))
    H = np.exp(1j * kz * z)

    # 4. 执行角谱法核心运算 (空域 -> 频域 -> 乘核 -> 空域)
    U0 = fft2(u0_np)
    UZ = U0 * H
    uz_np = ifft2(UZ)

    # 5. 将结果转回 TensorFlow complex64 张量 (确保与原始代码的输出格式完全一致)
    uz_tf = tf.cast(tf.convert_to_tensor(uz_np), dtype=tf.complex64)

    return uz_tf

# ================= 调用 =================
#参数设置
N = 200
L = 0.08
dx = L / N
wavelength = 7.5e-6
z = 0.03
u0 = phase_image

u1 = angular_spectrum_propagate_tf(u0, wavelength=wavelength, dx=dx, dy=dx, z=z)

# ===== 显示结果 =====
plt.figure(figsize=(8, 8))
plt.imshow(np.abs(u1), cmap='inferno')     # 显示传播后光场的振幅，用 'inferno'  colormap

plt.show()
