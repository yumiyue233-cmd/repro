# -*- coding: utf-8 -*-
"""
D2NN 相位图 / 等效高度图转换工具。

推荐用法（新 PEA2PbI4 入口显式传入光学参数）：
    height_map = phase_to_height(
        phase_maps,
        wavelength=CFG.WAVELENGTH,
        delta_n=CFG.MATERIAL_REFRACTIVE_INDEX - CFG.AIR_REFRACTIVE_INDEX,
    )

为兼容旧版 D2NNpy_nonline.py，wavelength 和 delta_n 仍可省略；
省略时才会延迟导入旧 configs.py。新实验入口不应依赖该回退路径。
"""

import os
import numpy as np


def _resolve_phase_parameters(wavelength=None, delta_n=None):
    """解析相位-高度换算参数；优先使用显式传入值。"""
    if wavelength is None or delta_n is None:
        try:
            from configs import (
                WAVELENGTH as legacy_wavelength,
                MATERIAL_REFRACTIVE_INDEX,
                AIR_REFRACTIVE_INDEX,
            )
        except Exception as exc:
            raise ValueError(
                "必须显式提供 wavelength 和 delta_n；"
                "无法从旧 configs.py 回退读取。"
            ) from exc

        if wavelength is None:
            wavelength = legacy_wavelength
        if delta_n is None:
            delta_n = (
                MATERIAL_REFRACTIVE_INDEX
                - AIR_REFRACTIVE_INDEX
            )

    wavelength = float(wavelength)
    delta_n = float(delta_n)

    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength 必须是有限正数，单位为 m。")
    if not np.isfinite(delta_n) or delta_n <= 0:
        raise ValueError("delta_n 必须是有限正数。")

    return wavelength, delta_n


def phase_to_height(phase, wavelength=None, delta_n=None):
    """
    将相位延迟转换为等效高度。

    Parameters
    ----------
    phase:
        相位矩阵/相位图，单位 rad。
    wavelength:
        真空波长，单位 m。建议显式传入。
    delta_n:
        相位结构与周围介质的折射率差 n_structure - n_background。

    Returns
    -------
    np.ndarray:
        等效高度，单位 m，dtype=float32。

    说明
    ----
    使用 h = wavelength * mod(phase, 2π) / (2π * delta_n)。
    这是标量、正入射、均匀折射率差下的等效高度换算。
    """
    wavelength, delta_n = _resolve_phase_parameters(
        wavelength=wavelength,
        delta_n=delta_n,
    )

    phase = np.asarray(phase, dtype=np.float64)
    if not np.all(np.isfinite(phase)):
        raise ValueError("phase 中包含 NaN 或 Inf。")

    phase_wrapped = np.mod(phase, 2.0 * np.pi)
    height = (
        wavelength * phase_wrapped
        / (2.0 * np.pi * delta_n)
    )
    return height.astype(np.float32)


def field_to_phase(field):
    """将复数光场转换为 [0, 2π) 范围内的相位。"""
    field = np.asarray(field)
    if not np.iscomplexobj(field):
        raise TypeError("field 必须是复数光场数组。")
    phase = np.angle(field)
    return np.mod(phase, 2.0 * np.pi).astype(np.float32)


def field_to_height(field, wavelength=None, delta_n=None):
    """将复数光场转换为等效高度图。"""
    phase = field_to_phase(field)
    return phase_to_height(
        phase,
        wavelength=wavelength,
        delta_n=delta_n,
    )


def save_height_map(height_map, save_path):
    """保存高度图为 .npy 文件。"""
    if not save_path:
        raise ValueError("save_path 不能为空。")
    parent = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(parent, exist_ok=True)

    height_map = np.asarray(height_map, dtype=np.float32)
    if not np.all(np.isfinite(height_map)):
        raise ValueError("height_map 中包含 NaN 或 Inf。")

    np.save(save_path, height_map)
    print(f"高度图已保存：{save_path}")
    return save_path


def extract_phase_maps(model, num_layers):
    """从训练模型中按 diffraction_layer_N 名称提取可训练相位。"""
    if num_layers < 1:
        raise ValueError("num_layers 必须大于等于 1。")

    phase_maps = []
    for i in range(num_layers):
        layer_name = f"diffraction_layer_{i + 1}"
        try:
            layer = model.get_layer(layer_name)
        except ValueError as exc:
            raise ValueError(
                f"模型中找不到衍射层：{layer_name}"
            ) from exc

        if not hasattr(layer, "phase"):
            raise AttributeError(
                f"{layer_name} 不包含 phase 权重。"
            )

        phase_value = layer.phase
        if hasattr(phase_value, "numpy"):
            phase_value = phase_value.numpy()
        phase_value = np.asarray(phase_value, dtype=np.float32)

        if not np.all(np.isfinite(phase_value)):
            raise ValueError(f"{layer_name}.phase 包含 NaN 或 Inf。")

        phase_maps.append(
            np.mod(phase_value, 2.0 * np.pi)
        )

    return np.asarray(phase_maps, dtype=np.float32)


def export_height_maps_as_images(
    height_map,
    save_dir,
    wavelength,
    delta_n,
):
    """
    将每层等效高度按一个 2π 相位周期映射到 0~255 灰度图。

    max_height = wavelength / delta_n。
    此函数仅负责可视化/制造数据导出，不代表工艺设备可直接按灰度加工。
    """
    from PIL import Image

    wavelength, delta_n = _resolve_phase_parameters(
        wavelength=wavelength,
        delta_n=delta_n,
    )
    height_map = np.asarray(height_map, dtype=np.float64)

    if height_map.ndim < 2:
        raise ValueError("height_map 至少应为二维数组。")
    if not np.all(np.isfinite(height_map)):
        raise ValueError("height_map 中包含 NaN 或 Inf。")

    os.makedirs(save_dir, exist_ok=True)
    max_height = wavelength / delta_n

    for i, layer_height in enumerate(height_map):
        gray = np.clip(layer_height / max_height, 0.0, 1.0)
        gray = np.round(gray * 255.0).astype(np.uint8)

        image_path = os.path.join(
            save_dir,
            f"diffraction_layer_{i + 1}_height.png",
        )
        Image.fromarray(gray).save(image_path)

    print(
        f"已导出 {len(height_map)} 张高度图灰度图：{save_dir}"
    )
    return save_dir
