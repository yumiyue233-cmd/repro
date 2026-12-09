
import tensorflow as tf

from layers import (
    AngularSpectrumPropagation,
    NonlinearActivation,
    DiffractionLayer,
    Detector,
)



def build_d2nn(config):

    inputs = tf.keras.Input(
        shape=(config.GRID_SIZE, config.GRID_SIZE),
        dtype=tf.complex64,
        name="input_field"
    )

    x = inputs

    # ==================== 配置检查 ====================

    if config.USE_NONLINEAR:

        expected_gaps = config.NUM_DIFFRACTION_LAYERS - 1

        if len(config.NONLINEAR_CONFIG) != expected_gaps:
            raise ValueError(
                f"需要 {expected_gaps} 个非线性配置，"
                f"实际为 {len(config.NONLINEAR_CONFIG)} 个"
            )

        for i, nonlinear_cfg in enumerate(
            config.NONLINEAR_CONFIG
        ):

            if "enabled" not in nonlinear_cfg:
                raise ValueError(
                    f"第 {i + 1} 个间隔缺少 enabled"
                )

            if nonlinear_cfg["enabled"]:

                activation = nonlinear_cfg.get("activation")

                if not activation:
                    raise ValueError(
                        f"第 {i + 1} 个间隔未指定 activation"
                    )

                if "params" not in nonlinear_cfg:
                    raise ValueError(
                        f"第 {i + 1} 个间隔缺少 params"
                    )

    # ==================== 网络构建 ====================

    for i in range(config.NUM_DIFFRACTION_LAYERS):

        # ==========================================
        # 1. 确定当前衍射层之前的传播距离
        # ==========================================
        if i == 0:
            # 输入光场 -> 第一个衍射层
            propagation_distance = (
                config.INPUT_TO_FIRST_LAYER_DISTANCE
            )
        else:
            # 前一个衍射层 -> 当前衍射层
            propagation_distance = config.LAYER_DISTANCE

        # ==========================================
        # 2. 衍射层
        # ==========================================
        x = DiffractionLayer(
            config.GRID_SIZE,
            config.PIXEL_PITCH,
            config.WAVELENGTH,
            propagation_distance,
            name=f"diffraction_layer_{i + 1}"
        )(x)

        # 2. 衍射层间隔
        if i < config.NUM_DIFFRACTION_LAYERS - 1:

            if config.USE_NONLINEAR:

                nonlinear_cfg = config.NONLINEAR_CONFIG[i]

                if nonlinear_cfg["enabled"]:

                    # 非线性层前的额外传播
                    if config.NONLINEAR_DISTANCE > 0:

                        x = AngularSpectrumPropagation(
                            config.GRID_SIZE,
                            config.PIXEL_PITCH,
                            config.WAVELENGTH,
                            config.NONLINEAR_DISTANCE,
                            name=f"propagation_to_nonlinear_{i + 1}"
                        )(x)

                    # 非线性层
                    x = NonlinearActivation(
                        activation=nonlinear_cfg["activation"],
                        params=nonlinear_cfg["params"],
                        name=f"nonlinear_layer_{i + 1}"
                    )(x)

    # ==================== 探测器前传播 ====================

    x = AngularSpectrumPropagation(
        config.GRID_SIZE,
        config.PIXEL_PITCH,
        config.WAVELENGTH,
        config.DETECTOR_DISTANCE,
        name="propagation_to_detector"
    )(x)

    # ==================== 探测器 ====================

    outputs = Detector(
        grid_size=config.GRID_SIZE,
        detector_regions_base500=config.DETECTOR_REGIONS_BASE500,
        name="detector"
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="D2NN_with_nonlinear"
    )



