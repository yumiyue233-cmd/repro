
# utils/optical_geometry.py

def calculate_propagation_geometry(
    num_diffraction_layers,
    layer_distance,
    detector_distance,
    use_nonlinear=False,
    nonlinear_distance=0.0,
    nonlinear_config=None
):
    """
    计算 D2NN 中的自由空间传播距离。

    当前模型的传播结构：
    输入面
      -> 每个衍射层内部的传播
      -> 相邻衍射层之间的非线性层前传播（可选）
      -> 探测器前传播

    注意：
    当前 DiffractionLayer 内部包含一次角谱传播，
    因此每个衍射层都对应一个 LAYER_DISTANCE。
    """

    if num_diffraction_layers < 1:
        raise ValueError("衍射层数量必须大于等于1")

    if layer_distance < 0:
        raise ValueError("衍射层传播距离不能为负数")

    if detector_distance < 0:
        raise ValueError("探测器传播距离不能为负数")

    if nonlinear_distance < 0:
        raise ValueError("非线性层传播距离不能为负数")

    # 统计实际启用非线性层的间隔数量
    if use_nonlinear:
        if nonlinear_config is not None:
            num_nonlinear_gaps = sum(
                1 for config in nonlinear_config
                if config["enabled"]
            )
        else:
            # 兼容旧版本调用方式
            num_nonlinear_gaps = num_diffraction_layers - 1
    else:
        num_nonlinear_gaps = 0

    # 各段传播距离
    diffraction_total = (
        num_diffraction_layers * layer_distance
    )
    nonlinear_total = (
        num_nonlinear_gaps * nonlinear_distance
    )
    total_distance = (
        diffraction_total
        + nonlinear_total
        + detector_distance
    )

    return {
        "num_diffraction_layers": num_diffraction_layers,
        "num_nonlinear_gaps": num_nonlinear_gaps,
        "diffraction_distance": diffraction_total,
        "nonlinear_distance": nonlinear_total,
        "detector_distance": detector_distance,
        "total_distance": total_distance
    }


def print_propagation_geometry(geometry):
    """打印传播距离信息。"""

    print("\n========== D2NN 传播距离 ==========")

    print(
        f"衍射层内部传播总距离："
        f"{geometry['diffraction_distance'] * 100:.2f} cm"
    )

    print(
        f"非线性层前传播总距离："
        f"{geometry['nonlinear_distance'] * 100:.2f} cm"
    )

    print(
        f"探测器前传播距离："
        f"{geometry['detector_distance'] * 100:.2f} cm"
    )

    print(
        f"输入面至探测器总传播距离："
        f"{geometry['total_distance'] * 100:.2f} cm"
    )
