
# -*- coding: utf-8 -*-
"""
LumD2NN_imgtest.py

功能：
1. 从 Fashion-MNIST 测试集中读取指定图像；
2. 按照 D2NN 主程序 preprocess() 的方式进行预处理；
3. 将输入图像转换为复数相位光场；
4. 从复数光场中提取相位，并转换为等效高度图；
5. 将输入图像高度图保存为 .npy 文件；
6. 在静态 D2NN FSP 模型中添加独立的输入图像调制结构；
7. 保存当前样本对应的 FSP 文件。

本程序不负责训练 D2NN，只负责输入图像高度图生成和 FDTD 模型构建。
"""

import os
import importlib.machinery

import numpy as np
import tensorflow as tf

from utils import load_mnist

from configs import (
    # ==================== 路径参数 ====================
    DATA_DIR,
    RESULTS_DIR,
    FILTER_HEIGHT_MAP_PATH,
    LUMAPIPATH,
    FINAL_FSP,

    # ==================== D2NN 参数 ====================
    UPSAMPLE_SIZE,
    GRID_SIZE,
    WAVELENGTH,
    MATERIAL_REFRACTIVE_INDEX,
    AIR_REFRACTIVE_INDEX,

    # ==================== FDTD 参数 ====================
    SIZE,
    X_PITCH,
    Y_PITCH,
    MATERIAL,
    MATERIAL_INDEX,
    HIDE_GUI,
    IMAGE_Z_MIN,
    pixel_center,
)


# ============================================================
# 1. 基础检查
# ============================================================

os.makedirs(RESULTS_DIR, exist_ok=True)


def check_config():
    """检查 D2NN 与 FDTD 参数是否统一。"""

    if GRID_SIZE != SIZE:
        raise ValueError(
            f"网格尺寸不一致：GRID_SIZE={GRID_SIZE}, SIZE={SIZE}"
        )

    if GRID_SIZE < UPSAMPLE_SIZE:
        raise ValueError(
            "GRID_SIZE 必须大于或等于 UPSAMPLE_SIZE。"
        )

    if WAVELENGTH <= 0:
        raise ValueError("WAVELENGTH 必须大于 0。")

    delta_n = (
        MATERIAL_REFRACTIVE_INDEX -
        AIR_REFRACTIVE_INDEX
    )

    if delta_n <= 0:
        raise ValueError(
            "材料折射率必须大于背景介质折射率。"
        )

    if not os.path.isfile(FINAL_FSP):
        raise FileNotFoundError(
            f"找不到静态 D2NN FSP 文件：{FINAL_FSP}"
        )


# ============================================================
# 2. 加载 Lumerical API
# ============================================================

def load_lumapi():
    """通过 configs.py 中的路径加载 Lumerical Python API。"""

    if not os.path.isfile(LUMAPIPATH):
        raise FileNotFoundError(
            f"找不到 Lumerical API：{LUMAPIPATH}"
        )

    loader = importlib.machinery.SourceFileLoader(
        "lumapi_image_builder",
        LUMAPIPATH
    )

    return loader.load_module()


# ============================================================
# 3. 输入图像预处理
# ============================================================

def preprocess_image(image):
    """
    完全按照 D2NN 主程序 preprocess() 的方式
    将 28×28 灰度图转换为 GRID_SIZE×GRID_SIZE 复数光场。

    D2NN 主程序的处理过程：

    1. 最近邻上采样；
    2. 灰度值归一化到 [0, 1]；
    3. 灰度映射为相位；
    4. 生成单位振幅复数光场；
    5. 对复数光场进行零填充。

    返回：
        field: GRID_SIZE×GRID_SIZE 的 complex64 复数光场
    """

    image = np.asarray(image)

    image = image.reshape(28, 28, 1).astype(np.float32)

    image = tf.cast(image, tf.float32)

    # 与 D2NN 主程序保持一致：最近邻上采样
    image = tf.image.resize(
        image,
        [UPSAMPLE_SIZE, UPSAMPLE_SIZE],
        method="nearest"
    )

    # 灰度归一化
    image = image / 255.0

    image = tf.squeeze(image, axis=-1)

    # 灰度值映射为相位
    phase = 2.0 * np.pi * image

    # 构造单位振幅复数光场
    field = tf.exp(
        tf.complex(
            tf.zeros_like(phase),
            phase
        )
    )

    # 与 D2NN 主程序一致：复数光场四周补零
    total_pad = GRID_SIZE - UPSAMPLE_SIZE

    pad_before = total_pad // 2
    pad_after = total_pad - pad_before

    field = tf.pad(
        field,
        paddings=[
            [pad_before, pad_after],
            [pad_before, pad_after]
        ],
        mode="CONSTANT",
        constant_values=tf.constant(
            0.0 + 0.0j,
            dtype=tf.complex64
        )
    )

    return tf.cast(field, tf.complex64).numpy()


# ============================================================
# 4. 生成输入图像高度图
# ============================================================

def generate_filter_height_map(sample_index=3):
    """
    从 Fashion-MNIST 测试集中读取指定样本，
    生成输入图像对应的等效高度图。

    参数：
        sample_index：测试集样本索引，从 0 开始。

    返回：
        filter_height_map：SIZE×SIZE 高度图，单位 m
        true_label：当前样本真实标签
    """

    check_config()

    # -------------------- 读取测试集 --------------------

    test_images, test_labels = load_mnist(
        path=DATA_DIR,
        kind="t10k"
    )

    test_images = np.asarray(test_images)
    test_labels = np.asarray(test_labels).reshape(-1)

    if len(test_images) != len(test_labels):
        raise ValueError(
            "测试集图像数量与标签数量不一致。"
        )

    if not 0 <= sample_index < len(test_images):
        raise IndexError(
            f"样本索引 {sample_index} 超出测试集范围。"
        )

    image = test_images[sample_index]

    true_label = int(test_labels[sample_index])

    # -------------------- 生成复数光场 --------------------

    field = preprocess_image(image)

    if field.shape != (SIZE, SIZE):
        raise ValueError(
            f"光场尺寸错误：{field.shape}，"
            f"预期为 {(SIZE, SIZE)}。"
        )

    # -------------------- 提取输入相位 --------------------

    # 与 D2NN 主程序导出 filter_height_map 的方式一致
    input_phase = np.mod(
        np.angle(field),
        2.0 * np.pi
    )

    # -------------------- 相位转换为高度 --------------------

    delta_n = (
        MATERIAL_REFRACTIVE_INDEX -
        AIR_REFRACTIVE_INDEX
    )

    # 理想相位延迟对应的等效高度：
    # phase = 2*pi*delta_n*height / wavelength
    #
    # height = wavelength*phase / (2*pi*delta_n)

    filter_height_map = (
        WAVELENGTH * input_phase /
        (2.0 * np.pi * delta_n)
    ).astype(np.float32)

    # -------------------- 检查高度图 --------------------

    if filter_height_map.shape != (SIZE, SIZE):
        raise ValueError(
            f"高度图尺寸错误：{filter_height_map.shape}"
        )

    if not np.isfinite(filter_height_map).all():
        raise ValueError(
            "高度图包含 NaN 或 Inf。"
        )

    if np.any(filter_height_map < 0):
        raise ValueError(
            "高度图中存在负值。"
        )

    # -------------------- 保存高度图 --------------------

    os.makedirs(
        os.path.dirname(FILTER_HEIGHT_MAP_PATH),
        exist_ok=True
    )

    np.save(
        FILTER_HEIGHT_MAP_PATH,
        filter_height_map
    )

    print("\n========== 输入图像高度图生成完成 ==========")

    print(f"测试集样本索引：{sample_index}")
    print(f"真实类别标签：{true_label}")

    print(f"复数光场尺寸：{field.shape}")
    print(f"高度图尺寸：{filter_height_map.shape}")

    print(
        "高度范围（m）："
        f"{filter_height_map.min():.6e} ~ "
        f"{filter_height_map.max():.6e}"
    )

    print(
        f"高度图保存位置：{FILTER_HEIGHT_MAP_PATH}"
    )

    return filter_height_map, true_label


# ============================================================
# 5. 在 FDTD 中创建输入图像调制结构
# ============================================================

def add_image_filter(fdtd, filter_height_map):
    """
    根据输入图像高度图构建独立的输入图像调制结构。

    每个像素对应一个矩形结构。

    x、y 坐标使用 configs.py 中的 pixel_center()，
    确保与 D2NN/FDTD 统一坐标系一致。
    """

    filter_height_map = np.asarray(
        filter_height_map,
        dtype=np.float32
    )

    # -------------------- 高度图检查 --------------------

    if filter_height_map.shape != (SIZE, SIZE):
        raise ValueError(
            f"输入高度图必须为 {SIZE}×{SIZE}，"
            f"当前为 {filter_height_map.shape}。"
        )

    if not np.isfinite(filter_height_map).all():
        raise ValueError(
            "输入高度图包含 NaN 或 Inf。"
        )

    if np.any(filter_height_map < 0):
        raise ValueError(
            "输入高度图不能包含负值。"
        )

    # -------------------- 创建结构组 --------------------

    fdtd.groupscope("::model")

    fdtd.addstructuregroup()

    fdtd.set(
        "name",
        "input_image_filter"
    )

    fdtd.adduserprop(
        "material",
        5,
        MATERIAL
    )

    fdtd.groupscope(
        "input_image_filter"
    )

    created_count = 0

    # -------------------- 逐像素创建矩形 --------------------

    for j in range(SIZE):

        for i in range(SIZE):

            height = float(
                filter_height_map[j, i]
            )

            # 高度为 0 时无需额外创建实体结构。
            # 该位置保持原有背景介质。
            if height <= 0:
                continue

            fdtd.addrect()

            fdtd.set(
                "name",
                f"filter_{i}_{j}"
            )

            # 获取统一坐标系下的像素中心
            x, y = pixel_center(i, j)

            fdtd.set("x", x)
            fdtd.set("x span", X_PITCH)

            fdtd.set("y", y)
            fdtd.set("y span", Y_PITCH)

            # 输入图像调制结构的底面和顶面
            fdtd.set(
                "z min",
                IMAGE_Z_MIN
            )

            fdtd.set(
                "z max",
                IMAGE_Z_MIN + height
            )

            # 设置材料
            fdtd.set(
                "material",
                MATERIAL
            )

            fdtd.set(
                "index",
                MATERIAL_INDEX
            )

            created_count += 1

    # 返回主模型作用域
    fdtd.groupscope("::model")

    print(
        f"输入图像结构创建完成，"
        f"矩形数量：{created_count}"
    )


# ============================================================
# 6. 构建并保存输入图像对应的 FSP
# ============================================================

def build_image_fsp(filter_height_map, sample_id):
    """
    将输入图像高度图添加到静态 D2NN FSP 模型中，
    并保存为独立的测试 FSP 文件。

    参数：
        filter_height_map：输入图像高度图
        sample_id：样本编号
    """

    filter_height_map = np.asarray(
        filter_height_map,
        dtype=np.float32
    )

    # -------------------- 检查高度图 --------------------

    if filter_height_map.shape != (SIZE, SIZE):
        raise ValueError(
            f"输入高度图必须为 {SIZE}×{SIZE}。"
        )

    if not np.isfinite(filter_height_map).all():
        raise ValueError(
            "高度图包含 NaN 或 Inf。"
        )

    if np.any(filter_height_map < 0):
        raise ValueError(
            "高度图不能包含负值。"
        )

    # -------------------- 输出路径 --------------------

    output_path = os.path.join(
        RESULTS_DIR,
        f"D2NN_test_{sample_id}.fsp"
    )

    # -------------------- 加载 Lumerical --------------------

    lumapi = load_lumapi()

    # 打开静态 D2NN FSP
    fdtd = lumapi.FDTD(
        filename=FINAL_FSP,
        hide=HIDE_GUI
    )

    try:

        # 添加输入图像调制结构
        add_image_filter(
            fdtd,
            filter_height_map
        )

        # 保存当前样本对应的 FSP
        fdtd.save(output_path)

        print("\n========== FSP 文件保存完成 ==========")

        print(
            f"输入样本 FSP：{output_path}"
        )

    finally:

        # 无论是否发生异常，都关闭 FDTD 会话
        fdtd.close()

    return output_path


# ============================================================
# 7. 主程序
# ============================================================

if __name__ == "__main__":

    # 选择 Fashion-MNIST 测试集样本
    # 从 0 开始，例如 3 表示测试集第 4 张图像
    SAMPLE_INDEX = 3

    # 1. 生成输入图像高度图
    filter_height_map, true_label = generate_filter_height_map(
        sample_index=SAMPLE_INDEX
    )

    # 2. 构建输入图像对应的 FSP
    output_fsp = build_image_fsp(
        filter_height_map=filter_height_map,
        sample_id=f"{SAMPLE_INDEX:04d}"
    )

    print("\n========== 全部流程执行完成 ==========")

    print(f"样本索引：{SAMPLE_INDEX}")
    print(f"真实类别：{true_label}")

    print(
        f"高度图文件：{FILTER_HEIGHT_MAP_PATH}"
    )

    print(
        f"FSP 文件：{output_fsp}"
    )
