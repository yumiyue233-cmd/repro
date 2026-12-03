# utils/optical_diagnostics.py

import numpy as np


def calculate_intensity(field):
    """
    复数光场转换为光强。

    输入：
        field: 复数光场

    输出：
        intensity: |U|²
    """
    field = np.asarray(field)

    return np.abs(field) ** 2


def calculate_intensity_stats(
    field,
    zero_threshold=1e-10
):
    """
    计算光强统计信息。
    """

    intensity = calculate_intensity(field)

    stats = {
        "max": float(np.max(intensity)),
        "min": float(np.min(intensity)),
        "mean": float(np.mean(intensity)),
        "total": float(np.sum(intensity)),
        "std": float(np.std(intensity)),
        "near_zero_ratio": float(
            np.mean(intensity < zero_threshold)
        )
    }

    return stats


def print_intensity_stats(
    name,
    field,
    zero_threshold=1e-10
):
    """打印光强统计信息。"""

    stats = calculate_intensity_stats(
        field,
        zero_threshold
    )

    print(f"\n========== {name} ==========")
    print(f"最大光强：{stats['max']:.8g}")
    print(f"最小光强：{stats['min']:.8g}")
    print(f"平均光强：{stats['mean']:.8g}")
    print(f"总光强：{stats['total']:.8g}")
    print(f"标准差：{stats['std']:.8g}")
    print(
        f"近零光强比例："
        f"{stats['near_zero_ratio'] * 100:.2f}%"
    )

    return stats