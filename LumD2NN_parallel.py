# -*- coding: utf-8 -*-
"""
Lumerical D2NN 并行构建脚本
流程：
1. 创建基础 FSP：仿真区域、光源、输入滤波器、探测器和截面监视器
2. 每个子进程从基础 FSP 打开独立会话，构建一层衍射层
3. 每个子进程保存独立 temp_layer_N.fsp
4. 所有子进程完成后，运行 mergeLayers.py 合并

注意：本脚本只负责构建临时层文件，不负责合并。
"""

import os
import sys
import time
import multiprocessing as mp
import importlib.machinery

import numpy as np

from configs import (
    # 路径项
    RESULTS_DIR,
    HEIGHT_MAP_PATH,
    FILTER_HEIGHT_MAP_PATH,
    LUM_TEMPLAYER_PATH,
    BASE_FSP_PATH,
    TEMP_FILE_PATTERN,
    LUMAPIPATH,
    #FDTD项
    FDTD_MESH_DX,
    FDTD_MESH_DY,
    FDTD_MESH_DZ,
    SIZE,
    NUM_LAYERS,
    X_PITCH,
    Y_PITCH,
    LAYER_GAP,
    WAVELENGTH_M,
    SOURCE_GAP,
    SOURCE_BOUNDARY_GAP,
    SOURCE_Z,
    MATERIAL,
    MATERIAL_INDEX,
    BACKGROUND_INDEX,
    HIDE_GUI,
    X_ORIGIN,
    Y_ORIGIN,
    Z_ORIGIN,
    DETECTOR_Z,
    IMAGE_Z_MIN,
    pixel_center,
    get_layer_z,
    GRID_SPAN_X,
    GRID_SPAN_Y,
    MAX_PARALLEL_PROCESSES,
)


def load_lumapi():
    """从 configs.py 指定的位置加载 Lumerical API。"""
    if not os.path.isfile(LUMAPIPATH):
        raise FileNotFoundError(
            "找不到 lumapi.py，请检查 configs.py 中的 LUMAPIPATH："
            + str(LUMAPIPATH)
        )
    return importlib.machinery.SourceFileLoader(
        "lumapi_parallel_builder", LUMAPIPATH
    ).load_module()


def load_height_maps():
    """加载并检查 D2NN 输出的高度图。"""
    hmap = np.load(HEIGHT_MAP_PATH)
    filter_map = np.load(FILTER_HEIGHT_MAP_PATH)

    expected_layer_shape = (NUM_LAYERS, SIZE, SIZE)
    expected_filter_shape = (SIZE, SIZE)

    if hmap.shape != expected_layer_shape:
        raise ValueError(
            f"height_map 形状应为 {expected_layer_shape}，实际为 {hmap.shape}"
        )
    if filter_map.shape != expected_filter_shape:
        raise ValueError(
            f"filter_height_map 形状应为 {expected_filter_shape}，"
            f"实际为 {filter_map.shape}"
        )
    if not np.isfinite(hmap).all() or not np.isfinite(filter_map).all():
        raise ValueError("高度图中包含 NaN 或 Inf。")
    if np.any(hmap < 0) or np.any(filter_map < 0):
        raise ValueError("高度图中存在负高度，请检查 D2NN 高度映射。")

    return hmap, filter_map


def construction_progress_bar(iteration, total, prefix="Progress"):
    length = 35
    percent = 100.0 * iteration / float(total)
    filled = int(length * iteration // total)
    bar = ">" * filled + "-" * (length - filled)
    print(
        f"\r{prefix} |{bar}| {percent:6.2f}%",
        end="",
        flush=True,
    )
    if iteration >= total:
        print(flush=True)


def add_input_filter(fdtd, filter_height_map):
    """在基础文件中建立输入相位板（沿用原代码坐标定义）。"""
    fdtd.addstructuregroup()
    fdtd.set("name", "filter")
    fdtd.adduserprop("material", 5, MATERIAL)
    fdtd.groupscope("filter")

    for j in range(SIZE):
        for i in range(SIZE):
            fdtd.addrect()
            fdtd.set("name", f"filter{i}_{j}")
            x, y = pixel_center(i, j)
            fdtd.set("x", x)
            fdtd.set("x span", X_PITCH)
            fdtd.set("y", y)
            fdtd.set("y span", Y_PITCH)
            fdtd.set("z min", IMAGE_Z_MIN)
            fdtd.set("z max", IMAGE_Z_MIN + float(filter_height_map[j, i]))
            fdtd.set("index", MATERIAL_INDEX)

    fdtd.groupscope("::model")


def add_image_filter(fdtd, filter_height_map):
    """根据当前图像高度图构建输入调制结构。"""
    fdtd.groupscope("::model")
    fdtd.addstructuregroup()
    fdtd.set("name", "input_image_filter")
    fdtd.adduserprop("material", 5, MATERIAL)
    fdtd.groupscope("input_image_filter")
    for j in range(SIZE):
        for i in range(SIZE):
            fdtd.addrect()
            fdtd.set("name", f"filter_{i}_{j}")
            x, y = pixel_center(i, j)
            fdtd.set("x", x)
            fdtd.set("x span", X_PITCH)
            fdtd.set("y", y)
            fdtd.set("y span", Y_PITCH)
            fdtd.set("z min", IMAGE_Z_MIN)
            fdtd.set("z max", IMAGE_Z_MIN + float(filter_height_map[j, i]))
            fdtd.set("material", MATERIAL)
            fdtd.set("index", MATERIAL_INDEX)
    fdtd.groupscope("::model")


def add_source(fdtd):
    """添加位于输入相位板之前、沿 +z 方向传播的平面波光源。"""
    fdtd.addplane()
    fdtd.set("name", "input_plane_source")
    fdtd.set("injection axis", "z")
    fdtd.set("direction", "forward")
    fdtd.set("x", X_ORIGIN)
    fdtd.set("x span", GRID_SPAN_X)
    fdtd.set("y", Y_ORIGIN)
    fdtd.set("y span", GRID_SPAN_Y)
    fdtd.set("z", SOURCE_Z)

    fdtd.set("wavelength start", WAVELENGTH_M)
    fdtd.set("wavelength stop", WAVELENGTH_M)


def add_detector_plane(fdtd):
    """添加完整输出面的功率监视器。"""
    fdtd.addpower()
    fdtd.set("name", "detector_plane_monitor")
    fdtd.set("x", X_ORIGIN)
    fdtd.set("x span", GRID_SPAN_X)
    fdtd.set("y", Y_ORIGIN)
    fdtd.set("y span", GRID_SPAN_Y)
    fdtd.set("z", DETECTOR_Z)


def add_cross_section_monitor(fdtd, height_map):
    """添加原代码使用的 2D Y-normal 截面监视器。"""
    fdtd.addprofile()
    fdtd.set("name", "cross_sectional_monitor")
    fdtd.set("monitor type", "2D Y-normal")
    fdtd.set("x", X_ORIGIN)
    fdtd.set("x span", GRID_SPAN_X)
    fdtd.set("y", Y_ORIGIN)
    fdtd.set("z min", Z_ORIGIN - LAYER_GAP - SOURCE_GAP - SOURCE_BOUNDARY_GAP)
    fdtd.set("z max", DETECTOR_Z)


def add_simulation_region(fdtd):
    """添加 3D FDTD 仿真区域。"""
    fdtd.groupscope("::model")
    fdtd.addfdtd()
    fdtd.set("dimension", 2)  # 沿用原代码：2 表示 3D FDTD
    fdtd.set("x", X_ORIGIN)
    fdtd.set("x span", GRID_SPAN_X)
    fdtd.set("y", Y_ORIGIN)
    fdtd.set("y span", GRID_SPAN_Y)
    # 扩大 FDTD 区域，使光源位于仿真区域内部
    fdtd.set("z min", Z_ORIGIN - LAYER_GAP - SOURCE_GAP - SOURCE_BOUNDARY_GAP)
    fdtd.set("z max", DETECTOR_Z)
    fdtd.set("background index", BACKGROUND_INDEX)


def build_base_file():
    """构建不包含输入图像调制结构的静态 FDTD 模板。"""
    lumapi = load_lumapi()
    height_map, _ = load_height_maps()
    fdtd = lumapi.FDTD(hide=HIDE_GUI)
    try:
        add_simulation_region(fdtd)
        add_source(fdtd)    # 固定光源
        # 不再添加输入图像调制结构
        # add_input_filter(fdtd, filter_height_map)
        add_detector_plane(fdtd)    # 固定探测器
        add_cross_section_monitor(fdtd, height_map) # 固定截面监视器
        fdtd.save(BASE_FSP_PATH)
    finally:
        fdtd.close()

    print(f"静态模板已保存：{BASE_FSP_PATH}")


def build_one_layer(layer_index):
    """
    子进程入口：打开基础 FSP，在自己的会话中只构建一层，
    然后保存为独立临时文件。每个进程绝不写同一个文件。
    """
    if not 0 <= layer_index < NUM_LAYERS:
        raise ValueError(f"非法层索引：{layer_index}")

    lumapi = load_lumapi()
    height_map, _ = load_height_maps()

    temp_path = TEMP_FILE_PATTERN.format(layer_index)
    fdtd = lumapi.FDTD(filename=BASE_FSP_PATH, hide=HIDE_GUI)

    try:
        group_name = f"diffraction_layer_{layer_index}"
        fdtd.addstructuregroup()
        fdtd.set("name", group_name)
        fdtd.groupscope(group_name)

        layer_z_position = get_layer_z(layer_index)
        total = SIZE * SIZE
        count = 0

        for j in range(SIZE):
            for i in range(SIZE):
                fdtd.addrect()
                fdtd.set("name", f"rect{i}_{j}")
                x, y = pixel_center(i, j)
                fdtd.set("x", x)
                fdtd.set("x span", X_PITCH)
                fdtd.set("y", y)
                fdtd.set("y span", Y_PITCH)
                fdtd.set("z max", layer_z_position)
                fdtd.set(
                    "z min",
                    layer_z_position - float(height_map[layer_index, j, i]),
                )
                fdtd.set("material", MATERIAL)
                fdtd.set("index", MATERIAL_INDEX)

                count += 1
                if count % max(1, total // 20) == 0 or count == total:
                    construction_progress_bar(
                        count, total, prefix=f"Layer {layer_index + 1}"
                    )

        # 每层单独设置 mesh override，沿用 configs.py 中统一的网格参数
        fdtd.groupscope("::model")
        fdtd.addmesh()
        fdtd.set("name", group_name + "_mesh")
        fdtd.set("x", X_ORIGIN)
        fdtd.set("x span", GRID_SPAN_X)
        fdtd.set("y", Y_ORIGIN)
        fdtd.set("y span", GRID_SPAN_Y)
        fdtd.set("z max", layer_z_position)
        fdtd.set(
            "z min",
            layer_z_position - float(np.max(height_map[layer_index])),
        )
        fdtd.set("override x mesh", 1)
        fdtd.set("override y mesh", 1)
        fdtd.set("override z mesh", 1)
        fdtd.set("set maximum mesh step", 1)
        fdtd.set("dx", float(FDTD_MESH_DX))
        fdtd.set("dy", float(FDTD_MESH_DY))
        fdtd.set("dz", float(FDTD_MESH_DZ))

        fdtd.save(temp_path)
        print(
            f"[完成] 第 {layer_index + 1} 层 -> {temp_path}",
            flush=True,
        )
    finally:
        fdtd.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LUM_TEMPLAYER_PATH, exist_ok=True)

    start_time = time.time()

    print("========== 创建基础 FSP ==========")
    build_base_file()

    print("========== 并行构建衍射层 ==========")
    print(f"衍射层数：{NUM_LAYERS}")
    print(f"并行进程数：{MAX_PARALLEL_PROCESSES}")

    # Windows 使用 spawn；显式指定可避免依赖平台默认值
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=MAX_PARALLEL_PROCESSES) as pool:
        pool.map(build_one_layer, range(NUM_LAYERS))

    # 检查所有临时层文件确实生成
    missing = [
        TEMP_FILE_PATTERN.format(i)
        for i in range(NUM_LAYERS)
        if not os.path.isfile(TEMP_FILE_PATTERN.format(i))
    ]
    if missing:
        raise RuntimeError("以下临时层文件未生成：\n" + "\n".join(missing))

    print("========== 并行构建完成 ==========")
    print("接下来运行 mergeLayers.py 合并各层。")
    print(f"总耗时：{time.time() - start_time:.1f} 秒")


if __name__ == "__main__":
    mp.freeze_support()
    main()
