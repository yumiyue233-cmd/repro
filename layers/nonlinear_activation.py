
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

统一形式：
U_out = U_in * G(I)

G(I) = amplitude_scale * exp(i * phase_shift)
"""

import tensorflow as tf
import numpy as np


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

        # ==========================================
        # 3. ReLU
        # ==========================================

        if self.activation == "relu":

            threshold = self.params.get(
                "threshold", 0.1
            )

            output_intensity = tf.nn.relu(
                intensity - threshold
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        # ==========================================
        # 4. Saturable
        # ==========================================

        elif self.activation == "saturable":

            saturation = self.params.get(
                "saturation_intensity", 1.0
            )

            output_intensity = intensity / (
                1.0 + intensity / saturation
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        # ==========================================
        # 5. Sigmoid
        # ==========================================

        elif self.activation == "sigmoid":

            gain = self.params.get("gain", 1.0)
            threshold = self.params.get("threshold", 0.0)

            output_intensity = tf.math.sigmoid(
                gain * (intensity - threshold)
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        # ==========================================
        # 6. Tanh
        # ==========================================

        elif self.activation == "tanh":

            gain = self.params.get("gain", 1.0)

            output_intensity = tf.math.tanh(
                gain * intensity
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        # ==========================================
        # 7. Softplus
        # ==========================================

        elif self.activation == "softplus":

            gain = self.params.get("gain", 1.0)
            threshold = self.params.get("threshold", 0.0)

            output_intensity = tf.nn.softplus(
                gain * (intensity - threshold)
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        # ==========================================
        # 8. Power
        # ==========================================

        elif self.activation == "power":

            exponent = self.params.get(
                "exponent", 2.0
            )

            output_intensity = tf.pow(
                intensity, exponent
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        # ==========================================
        # 9. Linear
        # ==========================================

        elif self.activation == "linear":

            amplitude_scale = tf.ones_like(intensity)

        # ==========================================
        # 10. VO2 复折射率响应
        # ==========================================

        elif self.activation == "vo2":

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

            # 将 VO2 复透射响应分解成振幅和相位
            amplitude_scale = tf.abs(transmission)

            phase_shift = tf.math.angle(transmission)

        # ==========================================
        # 11. 自定义函数
        # ==========================================

        elif self.custom_fn is not None:

            output_intensity = self.custom_fn(intensity)

            output_intensity = tf.maximum(
                output_intensity, 0.0
            )

            ratio = output_intensity / (
                intensity + self.epsilon
            )

            amplitude_scale = tf.sqrt(
                tf.maximum(ratio, 0.0)
            )

        else:

            raise ValueError(
                f"未知非线性函数：{self.activation}"
            )

        # ==========================================
        # 12. 统一复振幅输出接口
        # ==========================================

        # 可选的额外相位偏移
        phase_offset = self.params.get(
            "phase_offset", 0.0
        )

        phase_shift = phase_shift + phase_offset

        # 复数调制因子
        modulation = tf.complex(
            amplitude_scale * tf.cos(phase_shift),
            amplitude_scale * tf.sin(phase_shift)
        )

        # 输出复振幅
        output_field = inputs * modulation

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
