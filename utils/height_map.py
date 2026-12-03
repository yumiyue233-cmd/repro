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


def extract_phase_maps(model, num_layers):
    """
    从训练模型中提取所有衍射层的相位权重。
    """

    phase_maps = []

    for i in range(num_layers):

        layer = model.get_layer(
            f"diffraction_layer_{i + 1}"
        )

        phase = np.mod(
            layer.phase.numpy(),
            2.0 * np.pi
        )

        phase_maps.append(phase)

    return np.asarray(
        phase_maps,
        dtype=np.float32
    )


def export_height_maps_as_images(
    height_map,
    save_dir,
    wavelength,
    delta_n
):
    """
    将高度图统一映射为 0~255 灰度图。
    """

    from PIL import Image

    if delta_n <= 0:
        raise ValueError("折射率差必须为正")

    os.makedirs(save_dir, exist_ok=True)

    max_height = wavelength / delta_n

    for i, layer_height in enumerate(height_map):

        gray = np.clip(
            layer_height / max_height,
            0.0,
            1.0
        )

        gray = np.round(
            gray * 255
        ).astype(np.uint8)

        Image.fromarray(gray).save(
            os.path.join(
                save_dir,
                f"diffraction_layer_{i + 1}_height.png"
            )
        )