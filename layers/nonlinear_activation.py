
# -*- coding: utf-8 -*-
"""
统一复振幅非线性层

输入：complex64 复振幅
输出：complex64 复振幅

支持：
1. relu       : ReLU 振幅调制
2. saturable  : 饱和响应
3. sigmoid    : Sigmoid 振幅调制
4. tanh       : Tanh 振幅调制
5. softplus   : Softplus 振幅调制
6. power      : 幂律响应
7. linear     : 线性响应
8. vo2        : VO2 复折射率调制
9. pea2pbi4   : PEA2PbI4 实验饱和吸收模型

统一形式：
U_out = U_in * G(I)

G(I) = amplitude_scale * exp(i * phase_shift)
"""

import tensorflow as tf
import numpy as np

from material.PEA2PbI4_saturable_absorption import (
    transmission_from_intensity,
)

@tf.keras.utils.register_keras_serializable(package="D2NN")
class NonlinearActivation(tf.keras.layers.Layer):

    def __init__(
        self,
        activation="relu",
        params=None,
        custom_fn=None,
        epsilon=1e-8,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.activation = activation.lower()
        self.params = params or {}
        self.epsilon = float(epsilon)

        if custom_fn is not None:
            self.custom_fn = (
                tf.keras.utils.deserialize_keras_object(custom_fn)
                if isinstance(custom_fn, dict)
                else custom_fn
            )
        else:
            self.custom_fn = None

    def _intensity_to_amplitude_scale(
        self,
        intensity,
        output_intensity
    ):
        """
        将输入光强和输出光强转换为振幅比例。
        """

        ratio = output_intensity / (
                intensity + self.epsilon
        )

        safe_ratio = tf.maximum(
            ratio,
            self.epsilon
        )

        scale = tf.sqrt(safe_ratio)

        scale = tf.where(
            output_intensity > 0.0,
            scale,
            tf.zeros_like(scale)
        )

        return scale

    def call(self, inputs):

        # ==========================================
        # 1. 输入复振幅
        # ==========================================

        inputs = tf.cast(inputs, tf.complex64)

        # 计算光强
        intensity = tf.math.real(
            inputs * tf.math.conj(inputs)
        )

        intensity = tf.maximum(intensity, 0.0)

        # ==========================================
        # 2. 初始化统一振幅和相位响应
        # ==========================================

        amplitude_scale = tf.ones_like(intensity)

        phase_shift = tf.zeros_like(intensity)

        # VO2 专用复数调制系数
        modulation_complex = None

        # ==========================================
        # VO2 复折射率响应
        # ==========================================

        if self.activation == "vo2":

            wavelength = self.params["wavelength"]
            thickness = self.params["thickness"]

            n_ins = self.params["n_ins"]
            k_ins = self.params.get("k_ins", 0.0)

            n_met = self.params["n_met"]
            k_met = self.params.get("k_met", 0.0)

            n_background = self.params.get(
                "n_background", 1.0
            )

            threshold = self.params["threshold"]

            transition_width = self.params.get(
                "transition_width", 0.1
            )

            # 材料相变程度 f：0 为绝缘态，1 为金属态
            f = tf.math.sigmoid(
                (intensity - threshold)
                / transition_width
            )

            # 复折射率实部
            n_eff = n_ins + f * (n_met - n_ins)

            # 消光系数
            k_eff = k_ins + f * (k_met - k_ins)

            # 复折射率差
            delta_n = tf.complex(
                n_eff - n_background,
                k_eff
            )

            # 光学波数
            k0 = 2.0 * np.pi / wavelength

            # 复透射响应
            optical_phase = tf.cast(
                1j * k0 * thickness,
                tf.complex64
            ) * tf.cast(
                delta_n,
                tf.complex64
            )

            transmission = tf.exp(optical_phase)

            # 直接保留 VO2 的复数透射系数
            modulation_complex = transmission


        # ==========================================
        # PEA2PbI4 实验饱和吸收模型
        # ==========================================

        elif self.activation == "pea2pbi4":

            # --------------------------------------
            # 1. 获取材料参数
            # --------------------------------------

            intensity_scale = self.params.get(
                "intensity_scale_GW_cm2_per_unit",
                None
            )

            if intensity_scale is None:
                raise ValueError(
                    "PEA2PbI4 必须设置 "
                    "intensity_scale_GW_cm2_per_unit，"
                    "用于将网络内部相对光强转换为 GW/cm^2"
                )

            if intensity_scale <= 0:
                raise ValueError(
                    "intensity_scale_GW_cm2_per_unit 必须大于 0"
                )

            delta_T_NL = self.params.get(
                "delta_T_NL", 0.458339
            )

            I_char_GW_cm2 = self.params.get(
                "I_char_GW_cm2", 1.276821
            )

            T_ns = self.params.get(
                "T_ns", 0.391735
            )

            # --------------------------------------
            # 2. 网络相对光强 -> 物理光强
            # --------------------------------------

            intensity_physical = (
                intensity * intensity_scale
            )

            # --------------------------------------
            # 3. 根据实验模型计算强度透射率
            #
            # T(I) = 1
            #      - delta_T_NL * exp(-I/I_char)
            #      - T_ns
            # --------------------------------------

            transmission = transmission_from_intensity(
                intensity=intensity_physical,
                delta_T_NL=delta_T_NL,
                I_char_GW_cm2=I_char_GW_cm2,
                T_ns=T_ns,
            )

            # --------------------------------------
            # 4. 强度透射率 -> 振幅透射系数
            #
            # I_out = I_in * T
            # E_out = E_in * sqrt(T)
            # --------------------------------------

            amplitude_scale = tf.sqrt(
                tf.maximum(transmission, 0.0)
            )


        # ==========================================
        # 自定义函数
        # ==========================================

        elif self.custom_fn is not None:
            output_intensity = self.custom_fn(intensity)

            # 保证输出光强非负
            output_intensity = tf.maximum(
                output_intensity, 0.0
            )

            # 使用安全函数计算振幅比例
            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
            )
        # ==========================================
        # 1. ReLU
        # ==========================================

        elif self.activation == "relu":

            threshold = self.params.get(
                "threshold", 0.1
            )

            output_intensity = tf.nn.relu(
                intensity - threshold
            )

            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
            )

        # ==========================================
        # 2. Saturable
        # ==========================================

        elif self.activation == "saturable":

            saturation = self.params.get(
                "saturation_intensity", 1.0
            )

            output_intensity = intensity / (
                1.0 + intensity / saturation
            )

            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
            )

        # ==========================================
        # 3. Sigmoid
        # ==========================================

        elif self.activation == "sigmoid":

            gain = self.params.get("gain", 1.0)
            threshold = self.params.get("threshold", 0.0)

            output_intensity = tf.math.sigmoid(
                gain * (intensity - threshold)
            )

            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
            )

        # ==========================================
        # 4. Tanh
        # ==========================================

        elif self.activation == "tanh":

            gain = self.params.get("gain", 1.0)

            output_intensity = tf.math.tanh(
                gain * intensity
            )

            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
)

        # ==========================================
        # 5. Softplus
        # ==========================================

        elif self.activation == "softplus":

            gain = self.params.get("gain", 1.0)
            threshold = self.params.get("threshold", 0.0)

            output_intensity = tf.nn.softplus(
                gain * (intensity - threshold)
            )

            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
            )

        # ==========================================
        # 6. Power
        # ==========================================

        elif self.activation == "power":

            exponent = self.params.get(
                "exponent", 2.0
            )

            output_intensity = tf.pow(
                intensity, exponent
            )

            amplitude_scale = self._intensity_to_amplitude_scale(
                intensity,
                output_intensity
            )

        # ==========================================
        # 7. Linear
        # ==========================================

        elif self.activation == "linear":

            amplitude_scale = tf.ones_like(intensity)


        else:

            raise ValueError(
                f"未知非线性函数：{self.activation}"
            )

        # ==========================================
        # 统一复振幅输出接口
        # ==========================================

        phase_offset = self.params.get(
            "phase_offset",
            0.0
        )

        if modulation_complex is None:

            # 普通激活函数：振幅调制 + 相位调制
            phase_shift = phase_shift + phase_offset

            modulation_complex = tf.complex(
                amplitude_scale * tf.cos(phase_shift),
                amplitude_scale * tf.sin(phase_shift)
            )

        else:

            # VO2：直接使用复数透射系数
            # 额外相位偏移通过复指数施加
            modulation_complex *= tf.exp(
                tf.complex(
                    tf.zeros_like(intensity),
                    tf.ones_like(intensity) * phase_offset
                )
            )

        # 输出复振幅
        output_field = inputs * tf.cast(
            modulation_complex,
            tf.complex64
        )

        return tf.cast(output_field, tf.complex64)

    def get_config(self):

        config = super().get_config()

        config.update({
            "activation": self.activation,
            "params": self.params,
            "epsilon": self.epsilon,
            "custom_fn": (
                tf.keras.utils.serialize_keras_object(
                    self.custom_fn
                )
                if self.custom_fn is not None
                else None
            )
        })

        return config
