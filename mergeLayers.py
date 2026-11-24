# -*- coding: utf-8 -*-
"""
Lumerical D2NN 衍射层合并脚本

读取 LumD2NN_parallel.py 生成的：
    D2NN_Simulation.fsp       基础文件
    temp_layer_0.fsp          第 1 层的临时文件
    ...
    temp_layer_(N-1).fsp      最后一层的临时文件

每次只复制一个 diffraction_layer_N 结构组。
合并操作必须串行执行，因为 copytoclipboard/pastefromclipboard
使用系统剪贴板，不应由多个进程同时操作。
"""

import os
import importlib.machinery

from configs import (
    RESULTS_DIR,
    NUM_DIFFRACTION_LAYERS,
    TEMP_FILE_PATTERN,
    FINAL_FSP,
    LUMAPIPATH,
)

def load_lumapi():
    if not os.path.isfile(LUMAPIPATH):
        raise FileNotFoundError(
            "找不到 lumapi.py，请检查 configs.py 中的 LUMAPIPATH："
            + str(LUMAPIPATH)
        )
    return importlib.machinery.SourceFileLoader(
        "lumapi_layer_merger", LUMAPIPATH
    ).load_module()


def copy_one_object(lumapi, source_fdtd, final_file, object_name):
    """将源 FSP 中的一个对象复制到最终 FSP。"""
    target_fdtd = None
    try:
        source_fdtd.select(object_name)
        source_fdtd.copytoclipboard()

        target_fdtd = lumapi.FDTD(filename=final_file, hide=True)
        target_fdtd.pastefromclipboard()
        target_fdtd.save()
    finally:
        if target_fdtd is not None:
            target_fdtd.close()


def merge_one_layer(lumapi, final_file, temp_file, layer_index):
    """
    复制一层的结构组和对应 mesh override。
    原构建逻辑将 mesh override 放在 ::model 根目录，不属于结构组，
    因此必须作为第二个对象单独复制，否则最终文件会缺少局部网格设置。
    """
    if not os.path.isfile(temp_file):
        raise FileNotFoundError(f"临时层文件不存在：{temp_file}")

    group_name = f"diffraction_layer_{layer_index}"
    mesh_name = group_name + "_mesh"
    source_fdtd = None

    print(f"[合并] {group_name} 和 {mesh_name} ...", flush=True)

    try:
        source_fdtd = lumapi.FDTD(filename=temp_file, hide=True)

        copy_one_object(lumapi, source_fdtd, final_file, group_name)
        copy_one_object(lumapi, source_fdtd, final_file, mesh_name)

        print(f"[完成] 第 {layer_index + 1} 层（结构组 + mesh）", flush=True)

    finally:
        if source_fdtd is not None:
            source_fdtd.close()


def main():
    if not os.path.isfile(FINAL_FSP):
        raise FileNotFoundError(
            f"基础文件不存在：{FINAL_FSP}\n请先运行 LumD2NN_parallel.py"
        )

    # 合并前先确认全部临时文件存在，避免合并到一半才发现缺文件
    temp_files = [
        TEMP_FILE_PATTERN.format(i)
        for i in range(NUM_DIFFRACTION_LAYERS)
    ]
    missing = [path for path in temp_files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "以下临时文件缺失，请先完成并行构建：\n" + "\n".join(missing)
        )

    lumapi = load_lumapi()

    # 原 LumericalD2NNLayers.py 的层编号从 0 开始：
    # diffraction_layer_0 ... diffraction_layer_(N-1)
    for layer_index, temp_file in enumerate(temp_files):
        merge_one_layer(
            lumapi=lumapi,
            final_file=FINAL_FSP,
            temp_file=temp_file,
            layer_index=layer_index,
        )

    print("\n所有衍射层已合并。")
    print(f"最终文件：{FINAL_FSP}")
    print("建议在 Lumerical GUI 中打开最终文件，检查结构组数量和空间位置。")


if __name__ == "__main__":
    main()
