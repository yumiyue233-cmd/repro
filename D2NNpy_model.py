# D2NNpy_model.py

import tensorflow as tf

from configs import (
    GRID_SIZE,
    NUM_DIFFRACTION_LAYERS,
    PIXEL_PITCH,
    WAVELENGTH,
    LAYER_DISTANCE,
    DETECTOR_DISTANCE,
    NONLINEAR_DISTANCE,
    USE_NONLINEAR,
    NONLINEAR_CONFIG,
)

from layers import (
    AngularSpectrumPropagation,
    NonlinearActivation,
    DiffractionLayer,
    Detector,
)


def build_d2nn():

    inputs = tf.keras.Input(
        shape=(GRID_SIZE, GRID_SIZE),
        dtype=tf.complex64,
        name="input_field"
    )

    x = inputs

    # ==================== 非线性配置检查 ====================

    # 只有启用全局非线性开关时，才检查配置
    if USE_NONLINEAR:

        expected_gaps = NUM_DIFFRACTION_LAYERS - 1

        # 检查配置数量
        if len(NONLINEAR_CONFIG) != expected_gaps:
            raise ValueError(
                f"非线性配置数量错误！"
                f"当前衍射层数量：{NUM_DIFFRACTION_LAYERS}，"
                f"需要配置 {expected_gaps} 个间隔，"
                f"实际配置 {len(NONLINEAR_CONFIG)} 个。"
            )

        # 检查各间隔配置
        for i, config in enumerate(NONLINEAR_CONFIG):

            if "enabled" not in config:
                raise ValueError(
                    f"第 {i + 1} 个间隔缺少 enabled 参数"
                )

            if config["enabled"]:

                if not config.get("activation"):
                    raise ValueError(
                        f"第 {i + 1} 个间隔启用了非线性层，"
                        f"但没有指定 activation"
                    )

    # ==================== D2NN 网络构建 ====================

    for i in range(NUM_DIFFRACTION_LAYERS):
        # 1. 构建当前衍射层
        x = DiffractionLayer(
            GRID_SIZE,
            PIXEL_PITCH,
            WAVELENGTH,
            LAYER_DISTANCE,
            name=f"diffraction_layer_{i + 1}"
        )(x)
        # 2. 判断是否存在下一个衍射层
        # 最后一层之后直接传播至探测器
        if i < NUM_DIFFRACTION_LAYERS - 1:
            # 3. 检查全局非线性开关
            if USE_NONLINEAR:
                # 获取当前衍射层之后的配置
                config = NONLINEAR_CONFIG[i]
                # 4. 判断当前间隔是否启用非线性层
                if config["enabled"]:
                    # 非线性层前的额外自由空间传播
                    if NONLINEAR_DISTANCE > 0:
                        x = AngularSpectrumPropagation(
                            GRID_SIZE,
                            PIXEL_PITCH,
                            WAVELENGTH,
                            NONLINEAR_DISTANCE,
                            name=f"propagation_to_nonlinear_{i + 1}"
                        )(x)
                    # 5. 构建当前非线性层
                    x = NonlinearActivation(
                        activation=config["activation"],
                        params=config["params"],
                        name=f"nonlinear_layer_{i + 1}"
                    )(x)

    # 6. 最后一层衍射层传播至探测器
    x = AngularSpectrumPropagation(
        GRID_SIZE,
        PIXEL_PITCH,
        WAVELENGTH,
        DETECTOR_DISTANCE,
        name="propagation_to_detector"
    )(x)

    outputs = Detector(
        GRID_SIZE,
        name="detector"
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="D2NN_with_nonlinear"
    )