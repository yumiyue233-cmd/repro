
# -*- coding: utf-8 -*-
"""
D2NN 自定义非线性激活层

功能：
1. 计算输入复数光场的光强
2. 对光强进行非线性变换
3. 根据变换后的光强重新计算振幅
4. 保留输入光场的相位

支持：
relu / sigmoid / tanh / softplus
power / saturable / linear
以及用户自定义 TensorFlow 函数
"""

import tensorflow as tf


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

        self.activation = activation
        self.params = params or {}
        self.epsilon = float(epsilon)

        # 支持自定义 TensorFlow 函数
        if custom_fn is not None:

            self.custom_fn = (
                tf.keras.utils.deserialize_keras_object(custom_fn)
                if isinstance(custom_fn, dict)
                else custom_fn
            )

        else:
            self.custom_fn = None

    def call(self, inputs):

        # 1. 计算输入光强
        intensity = tf.math.real(
            inputs * tf.math.conj(inputs)
        )

        # 2. 非线性变换
        if self.custom_fn is not None:

            output_intensity = self.custom_fn(intensity)

        elif self.activation == "relu":

            threshold = self.params.get("threshold", 0.1)

            output_intensity = tf.nn.relu(
                intensity - threshold
            )

        elif self.activation == "sigmoid":

            gain = self.params.get("gain", 1.0)
            threshold = self.params.get("threshold", 0.0)

            output_intensity = tf.math.sigmoid(
                gain * (intensity - threshold)
            )

        elif self.activation == "tanh":

            gain = self.params.get("gain", 1.0)

            output_intensity = tf.math.tanh(
                gain * intensity
            )

        elif self.activation == "softplus":

            gain = self.params.get("gain", 1.0)
            threshold = self.params.get("threshold", 0.0)

            output_intensity = tf.nn.softplus(
                gain * (intensity - threshold)
            )

        elif self.activation == "power":

            exponent = self.params.get("exponent", 2.0)

            output_intensity = tf.pow(
                tf.maximum(intensity, 0.0),
                exponent
            )

        elif self.activation == "saturable":

            saturation = self.params.get(
                "saturation_intensity", 1.0
            )

            output_intensity = intensity / (
                1.0 + intensity / saturation
            )

        elif self.activation == "linear":

            output_intensity = intensity

        else:

            raise ValueError(
                f"未知非线性函数：{self.activation}"
            )

        # 3. 保证输出光强非负
        output_intensity = tf.maximum(
            output_intensity,
            0.0
        )

        # 4. 计算振幅缩放比例，避免 sqrt(0) 的梯度奇异问题

        ratio = output_intensity / (
                intensity + self.epsilon
        )

        # 避免平方根的输入为0
        safe_ratio = tf.maximum(
            ratio,
            self.epsilon
        )

        scale = tf.sqrt(safe_ratio)

        # 对被 ReLU 截断的像素，仍然保持严格的零输出
        scale = tf.where(
            output_intensity > 0.0,
            scale,
            tf.zeros_like(scale)
        )

        # 5. 保留输入相位
        return inputs * tf.cast(
            scale,
            dtype=inputs.dtype
        )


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
