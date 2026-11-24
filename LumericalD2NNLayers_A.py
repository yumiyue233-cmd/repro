# -*- coding: utf-8 -*-
"""依据 D2NN 训练导出的高度图，在 Lumerical FDTD 中重建衍射网络。

运行前：
1. 先运行 D2NNpy_unified.py，生成 height_map.npy 和 filter_height_map.npy；
2. 确认 configs.py 中的 Lumerical API 路径；
3. 确认高度图对应当前 configs.py 的参数版本。

说明：本脚本不导入 D2NNpy_unified.py，避免 import 时意外重新训练网络。
所有光学参数统一从 configs.py 读取。
"""

import os
import numpy as np
import importlib.machinery

from configs import (
    GRID_SIZE, NUM_DIFFRACTION_LAYERS, PIXEL_PITCH, WAVELENGTH,
    LAYER_DISTANCE, DETECTOR_DISTANCE, MATERIAL_REFRACTIVE_INDEX,
    AIR_REFRACTIVE_INDEX, FDTD_MESH_DX, FDTD_MESH_DY, FDTD_MESH_DZ,
    DETECTOR_REGIONS_BASE500, HEIGHT_MAP_PATH, FILTER_HEIGHT_MAP_PATH,
)

# 可通过环境变量 LUMERICAL_API_PATH 指定实际安装版本的 lumapi.py。
# 例如 Windows: D:\Program Files\ANSYS Inc\v252\Lumerical\api\python\lumapi.py
LUMERICAL_API_PATH = os.environ.get(
    "LUMERICAL_API_PATH",
    r"D:\Program Files\ANSYS Inc\v252\Lumerical\api\python\lumapi.py",
)
if not os.path.isfile(LUMERICAL_API_PATH):
    raise FileNotFoundError(
        "找不到 Lumerical Python API：" + LUMERICAL_API_PATH +
        "。请设置环境变量 LUMERICAL_API_PATH 指向当前 Lumerical 版本的 lumapi.py。"
    )
lumapi = importlib.machinery.SourceFileLoader("lumapi", LUMERICAL_API_PATH).load_module()

# --------------------------- 1. 仿真设置 ---------------------------
SIZE = int(GRID_SIZE)
NUM_LAYERS = int(NUM_DIFFRACTION_LAYERS)
X_PITCH = float(PIXEL_PITCH)
Y_PITCH = float(PIXEL_PITCH)
LAYER_GAP = float(LAYER_DISTANCE)
DETECTOR_GAP = float(DETECTOR_DISTANCE)
WAVELENGTH_M = float(WAVELENGTH)
MATERIAL = "<Object defined dielectric>"
MATERIAL_INDEX = float(MATERIAL_REFRACTIVE_INDEX)
BACKGROUND_INDEX = float(AIR_REFRACTIVE_INDEX)
HIDE_GUI = True

BASE_FSP_PATH = os.path.abspath("D2NN_Simulation.fsp")

# --------------------------- 2. 读取并校验高度图 ---------------------------
def load_height_maps():
    if not os.path.isfile(HEIGHT_MAP_PATH):
        raise FileNotFoundError(f"找不到衍射层高度图：{HEIGHT_MAP_PATH}。请先运行 D2NNpy_unified.py。")
    if not os.path.isfile(FILTER_HEIGHT_MAP_PATH):
        raise FileNotFoundError(f"找不到输入滤波器高度图：{FILTER_HEIGHT_MAP_PATH}。请先运行 D2NNpy_unified.py。")

    layer_heights = np.asarray(np.load(HEIGHT_MAP_PATH), dtype=np.float64)
    input_heights = np.asarray(np.load(FILTER_HEIGHT_MAP_PATH), dtype=np.float64)

    expected_shape = (NUM_LAYERS, SIZE, SIZE)
    if layer_heights.shape != expected_shape:
        raise ValueError(
            f"height_map 形状应为 {expected_shape}，实际为 {layer_heights.shape}。"
            "请检查训练网络时使用的 GRID_SIZE 和 NUM_DIFFRACTION_LAYERS。"
        )
    if input_heights.shape != (SIZE, SIZE):
        raise ValueError(
            f"filter_height_map 形状应为 {(SIZE, SIZE)}，实际为 {input_heights.shape}。"
        )
    if not np.all(np.isfinite(layer_heights)) or not np.all(np.isfinite(input_heights)):
        raise ValueError("高度图中存在 NaN 或 Inf。")
    if np.min(layer_heights) < 0 or np.min(input_heights) < 0:
        raise ValueError("高度图包含负值，请检查高度图生成过程。")

    return layer_heights, input_heights


HEIGHT_MAP, FILTER_HEIGHT_MAP = load_height_maps()

# --------------------------- 3. 坐标与探测区域 ---------------------------
def scaled_detector_regions():
    """与 D2NNpy 中 scaled_detector_regions 完全相同的坐标缩放规则。"""
    regions = []
    for x0_ref, x1_ref, y0_ref, y1_ref in DETECTOR_REGIONS_BASE500:
        x0 = x0_ref * SIZE // 500
        x1 = x1_ref * SIZE // 500
        y0 = y0_ref * SIZE // 500
        y1 = y1_ref * SIZE // 500
        x0, x1 = max(0, x0), min(SIZE, x1)
        y0, y1 = max(0, y0), min(SIZE, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"探测区域缩放后为空：{(x0, x1, y0, y1)}")
        regions.append((x0, x1, y0, y1))
    return regions


def pixel_region_to_lumerical(x0, x1, y0, y1):
    """像素区域转为 Lumerical 的物理坐标；y 轴按原模型沿负方向排列。"""
    x_center = 0.5 * (x0 + x1) * X_PITCH
    y_center = -0.5 * (y0 + y1) * Y_PITCH
    x_span = (x1 - x0) * X_PITCH
    y_span = (y1 - y0) * Y_PITCH
    return x_center, y_center, x_span, y_span


# --------------------------- 4. 结构构建函数 ---------------------------
def add_input_filter(fdtd):
    """建立输入相位板；其厚度由 D2NN 输入相位换算得到。"""
    fdtd.addstructuregroup()
    fdtd.set("name", "input_filter")
    fdtd.adduserprop("material", 5, MATERIAL)
    fdtd.groupscope("input_filter")

    for j in range(SIZE):
        for i in range(SIZE):
            h = float(FILTER_HEIGHT_MAP[j, i])
            fdtd.addrect()
            fdtd.set("name", f"filter_{i}_{j}")
            fdtd.set("x", (i + 0.5) * X_PITCH)
            fdtd.set("x span", X_PITCH)
            fdtd.set("y", -(j + 0.5) * Y_PITCH)
            fdtd.set("y span", Y_PITCH)
            fdtd.set("z min", -LAYER_GAP)
            fdtd.set("z max", -LAYER_GAP + h)
            fdtd.set("material", MATERIAL)
            fdtd.set("index", MATERIAL_INDEX)

    fdtd.groupscope("::model")


def add_one_diffraction_layer(fdtd, layer_index):
    """在 z=layer_index*LAYER_GAP 处建立一层相位结构。"""
    layer_name = f"diffraction_layer_{layer_index + 1}"
    z_top = layer_index * LAYER_GAP
    fdtd.addstructuregroup()
    fdtd.set("name", layer_name)
    fdtd.groupscope(layer_name)

    for j in range(SIZE):
        for i in range(SIZE):
            h = float(HEIGHT_MAP[layer_index, j, i])
            fdtd.addrect()
            fdtd.set("name", f"rect_{i}_{j}")
            fdtd.set("x", (i + 0.5) * X_PITCH)
            fdtd.set("x span", X_PITCH)
            fdtd.set("y", -(j + 0.5) * Y_PITCH)
            fdtd.set("y span", Y_PITCH)
            fdtd.set("z max", z_top)
            fdtd.set("z min", z_top - h)
            fdtd.set("material", MATERIAL)
            fdtd.set("index", MATERIAL_INDEX)

    fdtd.groupscope("::model")

    # 每层单独设置 mesh override；网格步长从 configs.py 读取。
    fdtd.addmesh()
    fdtd.set("name", layer_name + "_mesh")
    fdtd.set("x", SIZE * X_PITCH / 2)
    fdtd.set("x span", SIZE * X_PITCH)
    fdtd.set("y", -SIZE * Y_PITCH / 2)
    fdtd.set("y span", SIZE * Y_PITCH)
    fdtd.set("z min", z_top - float(np.max(HEIGHT_MAP[layer_index])))
    fdtd.set("z max", z_top)
    fdtd.set("override x mesh", 1)
    fdtd.set("override y mesh", 1)
    fdtd.set("override z mesh", 1)
    fdtd.set("set maximum mesh step", 1)
    fdtd.set("dx", float(FDTD_MESH_DX))
    fdtd.set("dy", float(FDTD_MESH_DY))
    fdtd.set("dz", float(FDTD_MESH_DZ))


def add_source(fdtd):
    fdtd.addplane()
    fdtd.set("name", "input_plane_wave")
    fdtd.set("injection axis", "z")
    fdtd.set("direction", "forward")
    fdtd.set("x", SIZE * X_PITCH / 2)
    fdtd.set("x span", SIZE * X_PITCH)
    fdtd.set("y", -SIZE * Y_PITCH / 2)
    fdtd.set("y span", SIZE * Y_PITCH)
    fdtd.set("z", -LAYER_GAP)
    fdtd.set("wavelength start", WAVELENGTH_M)
    fdtd.set("wavelength stop", WAVELENGTH_M)


def add_detector_plane(fdtd):
    detector_z = (NUM_LAYERS - 1) * LAYER_GAP + DETECTOR_GAP
    fdtd.addpower()
    fdtd.set("name", "detector_plane_monitor")
    fdtd.set("x", SIZE * X_PITCH / 2)
    fdtd.set("x span", SIZE * X_PITCH)
    fdtd.set("y", -SIZE * Y_PITCH / 2)
    fdtd.set("y span", SIZE * Y_PITCH)
    fdtd.set("z", detector_z)

    # 增加 10 个与 D2NN 分类探测区域同位置的局部功率监视器。
    # 注意：功率监视器给出区域积分功率；D2NN 的 Detector 输出区域平均光强，
    # 两者比较时还需按各自区域面积归一化，不能直接把积分功率当作平均光强。
    for detector_id, (x0, x1, y0, y1) in enumerate(scaled_detector_regions()):
        xc, yc, xs, ys = pixel_region_to_lumerical(x0, x1, y0, y1)
        fdtd.addpower()
        fdtd.set("name", f"detector_{detector_id}")
        fdtd.set("x", xc)
        fdtd.set("x span", xs)
        fdtd.set("y", yc)
        fdtd.set("y span", ys)
        fdtd.set("z", detector_z)


def add_cross_section_monitor(fdtd):
    fdtd.addprofile()
    fdtd.set("name", "cross_sectional_monitor")
    fdtd.set("monitor type", "2D Y-normal")
    fdtd.set("x", SIZE * X_PITCH / 2)
    fdtd.set("x span", SIZE * X_PITCH)
    fdtd.set("y", -SIZE * Y_PITCH / 2)
    fdtd.set("z min", -LAYER_GAP)
    fdtd.set("z max", (NUM_LAYERS - 1) * LAYER_GAP + DETECTOR_GAP)


def add_simulation_region(fdtd):
    fdtd.addfdtd()
    fdtd.set("dimension", 2)  # 3D FDTD
    fdtd.set("x", SIZE * X_PITCH / 2)
    fdtd.set("x span", SIZE * X_PITCH)
    fdtd.set("y", -SIZE * Y_PITCH / 2)
    fdtd.set("y span", SIZE * Y_PITCH)
    fdtd.set("z min", -LAYER_GAP)
    fdtd.set("z max", (NUM_LAYERS - 1) * LAYER_GAP + DETECTOR_GAP)
    fdtd.set("background index", BACKGROUND_INDEX)


# --------------------------- 5. 主程序 ---------------------------
def main():
    print("Initializing Lumerical FDTD...")
    print(f"Grid: {SIZE} x {SIZE}; layers: {NUM_LAYERS}")
    print(f"Wavelength: {WAVELENGTH_M} m; pixel pitch: {X_PITCH} m")
    print(f"Layer spacing: {LAYER_GAP} m; detector spacing: {DETECTOR_GAP} m")
    print(f"Material n: {MATERIAL_INDEX}; background n: {BACKGROUND_INDEX}")
    print(f"height_map shape: {HEIGHT_MAP.shape}; input filter shape: {FILTER_HEIGHT_MAP.shape}")

    fdtd = lumapi.FDTD(hide=HIDE_GUI)
    try:
        add_simulation_region(fdtd)
        add_source(fdtd)
        add_input_filter(fdtd)
        for layer_index in range(NUM_LAYERS):
            print(f"Building diffraction layer {layer_index + 1}/{NUM_LAYERS}...")
            add_one_diffraction_layer(fdtd, layer_index)
        add_cross_section_monitor(fdtd)
        add_detector_plane(fdtd)
        fdtd.save(BASE_FSP_PATH)
        print(f"FDTD structure saved: {BASE_FSP_PATH}")
    finally:
        fdtd.close()


if __name__ == "__main__":
    main()
