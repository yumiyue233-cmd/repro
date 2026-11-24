# utils/height_map.py

import os
import numpy as np

from configs import (
    WAVELENGTH,
    MATERIAL_REFRACTIVE_INDEX,
    AIR_REFRACTIVE_INDEX
)


def phase_to_height(phase):
    """
    将相位转换为相对高度。

    phase: 相位矩阵，单位 rad
    return: 高度矩阵，单位 m
    """

    delta_n = (
        MATERIAL_REFRACTIVE_INDEX
        - AIR_REFRACTIVE_INDEX
    )

    if delta_n <= 0:
        raise ValueError("材料折射率差必须为正。")

    phase = np.mod(
        phase,
        2.0 * np.pi
    )

    height = (
        WAVELENGTH * phase
        / (2.0 * np.pi * delta_n)
    )

    return height.astype(np.float32)


def field_to_phase(field):
    """将复数光场转换为相位。"""

    phase = np.angle(field)

    return np.mod(
        phase,
        2.0 * np.pi
    )


def field_to_height(field):
    """将复数光场转换为高度图。"""

    phase = field_to_phase(field)

    return phase_to_height(phase)


def save_height_map(height_map, save_path):
    """保存高度图。"""

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    np.save(save_path, height_map)

    print(f"高度图已保存：{save_path}")