
# -*- coding: utf-8 -*-
"""
PEA2PbI4 saturable absorption model.

Material:
    PEA2PbI4, 127.8 nm, 520 nm

Experimental model:
    T(I) = 1 - delta_T_NL * exp(-I / I_char) - T_ns

Intensity unit:
    GW/cm^2

Input/output:
    complex64 optical field
"""

import tensorflow as tf


# =========================================================
# 文献 Figure 2(f) 拟合参数
# =========================================================

PEA2PBI4_127_8NM_520NM = {
    "material": "PEA2PbI4",
    "thickness_nm": 127.8,
    "wavelength_nm": 520.0,

    "delta_T_NL": 0.458339,
    "I_char_GW_cm2": 1.276821,
    "T_ns": 0.391735,

    "fit_R2": 0.99929699,
    "fit_RMSE": 0.00324011,

    "data_source": "Figure 2(f)",
    "intensity_unit": "GW/cm^2",
}


# =========================================================
# 参数检查
# =========================================================

def validate_parameters(
    delta_T_NL,
    I_char_GW_cm2,
    T_ns
):
    if not 0.0 <= delta_T_NL <= 1.0:
        raise ValueError("delta_T_NL 必须位于 [0, 1]")

    if not 0.0 < I_char_GW_cm2:
        raise ValueError("I_char_GW_cm2 必须大于 0")

    if not 0.0 <= T_ns <= 1.0:
        raise ValueError("T_ns 必须位于 [0, 1]")

    if delta_T_NL + T_ns > 1.0:
        raise ValueError(
            "delta_T_NL + T_ns 不能大于 1，"
            "否则零光强透射率为负"
        )


# =========================================================
# 1. 强度透射率模型
# =========================================================

def transmission_from_intensity(
    intensity,
    delta_T_NL=0.458339,
    I_char_GW_cm2=1.276821,
    T_ns=0.391735,
):
    """
    根据入射光强计算绝对强度透射率。

    Parameters
    ----------
    intensity:
        入射光强，单位 GW/cm^2。
        可以是 Tensor 或数值。

    Returns
    -------
    transmission:
        绝对强度透射率，范围 [0, 1]。
    """

    validate_parameters(
        delta_T_NL,
        I_char_GW_cm2,
        T_ns
    )

    intensity = tf.cast(intensity, tf.float32)

    # 光强不允许为负
    tf.debugging.assert_greater_equal(
        intensity,
        0.0,
        message="入射光强不能为负"
    )

    transmission = (
        1.0
        - delta_T_NL
        * tf.exp(-intensity / I_char_GW_cm2)
        - T_ns
    )

    tf.debugging.assert_greater_equal(
        transmission,
        0.0,
        message="透射率小于 0，请检查参数"
    )

    tf.debugging.assert_less_equal(
        transmission,
        1.0,
        message="透射率大于 1，请检查参数"
    )

    return transmission


# =========================================================
# 2. 复振幅调制
# =========================================================

def apply_saturable_absorption(
    optical_field,
    intensity_scale_GW_cm2_per_unit,
    delta_T_NL=0.458339,
    I_char_GW_cm2=1.276821,
    T_ns=0.391735,
):
    """
    对复振幅光场施加饱和吸收响应。

    optical_field:
        complex64 光场

    intensity_scale_GW_cm2_per_unit:
        网络内部 |E|^2 每一个单位对应的物理光强，
        单位 GW/cm^2。

    注意：
        这个参数必须由物理标定确定，
        不能直接假定为 1。
    """

    if intensity_scale_GW_cm2_per_unit is None:
        raise ValueError(
            "必须提供光强标定参数 "
            "intensity_scale_GW_cm2_per_unit"
        )

    if intensity_scale_GW_cm2_per_unit <= 0:
        raise ValueError("光强标定参数必须大于 0")

    optical_field = tf.cast(
        optical_field,
        tf.complex64
    )

    # 网络内部相对光强
    intensity_relative = tf.math.real(
        optical_field * tf.math.conj(optical_field)
    )

    intensity_relative = tf.maximum(
        intensity_relative,
        0.0
    )

    # 转换为物理光强
    intensity_physical = (
        intensity_relative
        * intensity_scale_GW_cm2_per_unit
    )

    # 计算材料强度透射率
    transmission = transmission_from_intensity(
        intensity_physical,
        delta_T_NL,
        I_char_GW_cm2,
        T_ns
    )

    # 强度透射率转换为振幅透射系数
    amplitude_transmission = tf.sqrt(transmission)

    # 保留输入场相位
    output_field = optical_field * tf.cast(
        amplitude_transmission,
        tf.complex64
    )

    return output_field


# =========================================================
# 3. Keras 材料层
# =========================================================

@tf.keras.utils.register_keras_serializable(
    package="D2NN"
)
class SaturableAbsorption(tf.keras.layers.Layer):

    def __init__(
        self,
        intensity_scale_GW_cm2_per_unit,
        delta_T_NL=0.458339,
        I_char_GW_cm2=1.276821,
        T_ns=0.391735,
        **kwargs
    ):
        super().__init__(**kwargs)

        validate_parameters(
            delta_T_NL,
            I_char_GW_cm2,
            T_ns
        )

        if intensity_scale_GW_cm2_per_unit <= 0:
            raise ValueError(
                "intensity_scale 必须大于 0"
            )

        self.intensity_scale = float(
            intensity_scale_GW_cm2_per_unit
        )

        self.delta_T_NL = float(delta_T_NL)
        self.I_char_GW_cm2 = float(I_char_GW_cm2)
        self.T_ns = float(T_ns)

    def call(self, inputs):

        return apply_saturable_absorption(
            optical_field=inputs,
            intensity_scale_GW_cm2_per_unit=self.intensity_scale,
            delta_T_NL=self.delta_T_NL,
            I_char_GW_cm2=self.I_char_GW_cm2,
            T_ns=self.T_ns,
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "intensity_scale_GW_cm2_per_unit":
                self.intensity_scale,

            "delta_T_NL": self.delta_T_NL,
            "I_char_GW_cm2": self.I_char_GW_cm2,
            "T_ns": self.T_ns,
        })

        return config
