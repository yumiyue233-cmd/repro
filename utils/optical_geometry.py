
# utils/optical_geometry.py

def calculate_propagation_geometry(
    num_diffraction_layers,
    layer_distance,
    detector_distance,
    input_to_first_layer_distance=0.0,
    use_nonlinear=False,
    nonlinear_distance=0.0,
    nonlinear_config=None
):
    """
    计算 D2NN 中的自由空间传播距离。

    传播结构：

    输入面
      -> 第一个衍射层
      -> 后续衍射层
      -> 非线性层前额外传播（可选）
      -> 探测器
    """

    if num_diffraction_layers < 1:
        raise ValueError("衍射层数量必须大于等于1")

    distances = {
        "输入面到第一衍射层": input_to_first_layer_distance,
        "衍射层间距": layer_distance,
        "探测器距离": detector_distance,
        "非线性层额外传播距离": nonlinear_distance,
    }

    for name, distance in distances.items():
        if distance < 0:
            raise ValueError(f"{name}不能为负数")

    # 非线性层数量
    if use_nonlinear:
        if nonlinear_config is not None:
            num_nonlinear_gaps = sum(
                1 for cfg in nonlinear_config
                if cfg["enabled"]
            )
        else:
            num_nonlinear_gaps = num_diffraction_layers - 1
    else:
        num_nonlinear_gaps = 0

    # 输入面 -> 第一衍射层
    input_distance = input_to_first_layer_distance

    # 后续衍射层之间的传播
    inter_layer_distance = (
        max(num_diffraction_layers - 1, 0)
        * layer_distance
    )

    diffraction_total = (
        input_distance + inter_layer_distance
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

        "input_distance": input_distance,
        "inter_layer_distance": inter_layer_distance,

        "diffraction_distance": diffraction_total,
        "nonlinear_distance": nonlinear_total,
        "detector_distance": detector_distance,
        "total_distance": total_distance,
    }


def print_propagation_geometry(geometry):
    """打印传播距离信息。"""

    print("\n========== D2NN 传播距离 ==========")

    print(
        f"输入面到第一衍射层："
        f"{geometry['input_distance'] * 1e6:.2f} μm"
    )

    print(
        f"后续衍射层间传播总距离："
        f"{geometry['inter_layer_distance'] * 1e6:.2f} μm"
    )

    print(
        f"衍射层相关传播总距离："
        f"{geometry['diffraction_distance'] * 1e6:.2f} μm"
    )

    print(
        f"非线性层前额外传播总距离："
        f"{geometry['nonlinear_distance'] * 1e6:.2f} μm"
    )

    print(
        f"探测器前传播距离："
        f"{geometry['detector_distance'] * 1e6:.2f} μm"
    )

    print(
        f"输入面至探测器总传播距离："
        f"{geometry['total_distance'] * 1e6:.2f} μm"
    )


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
