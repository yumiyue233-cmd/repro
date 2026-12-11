# diffraction_layer.py

import numpy as np
import tensorflow as tf

from layers.angular_spectrum import AngularSpectrumPropagation


# ==================== 相位参数约束 ====================

@tf.keras.utils.register_keras_serializable()
class PhaseFractionConstraint(tf.keras.constraints.Constraint):
    """将归一化相位参数 t 限制在 [0, 1]，实际相位为 2πt。"""

    def __call__(self, w):
        return tf.clip_by_value(w, 0.0, 1.0)

    def get_config(self):
        return {}


# ==================== 可训练衍射层 ====================

@tf.keras.utils.register_keras_serializable(package="D2NN")
class DiffractionLayer(tf.keras.layers.Layer):
    """
    衍射层采用振幅-相位联合调制。

    振幅：
        A = ReLU(alpha) / max(ReLU(alpha))

    相位：
        theta = 2π * t

    调制因子：
        T = A * exp(i * theta)

    当前保留原有传播调用位置；本次只修改调制形式。
    """

    def __init__(
        self,
        grid_size,
        pixel_pitch,
        wavelength,
        distance,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.grid_size = int(grid_size)
        self.pixel_pitch = float(pixel_pitch)
        self.wavelength = float(wavelength)
        self.distance = float(distance)

        self.propagation = AngularSpectrumPropagation(
            self.grid_size,
            self.pixel_pitch,
            self.wavelength,
            self.distance,
            name="angular_spectrum"
        )

    def build(self, input_shape):
        # 可训练振幅参数 alpha
        self.alpha = self.add_weight(
            name="alpha",
            shape=(self.grid_size, self.grid_size),
            initializer=tf.keras.initializers.RandomUniform(
                minval=0.0,
                maxval=1.0
            ),
            trainable=True
        )

        # 可训练归一化相位参数 t，实际相位 theta = 2πt
        self.theta = self.add_weight(
            name="theta",
            shape=(self.grid_size, self.grid_size),
            initializer=tf.keras.initializers.RandomUniform(
                minval=0.0,
                maxval=1.0
            ),
            trainable=True,
            constraint=PhaseFractionConstraint()
        )

        super().build(input_shape)

    def call(self, inputs):
        # 1. 保留当前传播步骤
        propagated = self.propagation(inputs)

        # 2. 振幅调制：ReLU(alpha) / max(ReLU(alpha))
        positive_alpha = tf.nn.relu(self.alpha)
        max_amplitude = tf.reduce_max(positive_alpha)
        amplitude = tf.math.divide_no_nan(
            positive_alpha,
            max_amplitude
        )

        # 3. 相位调制：theta = 2πt
        phase = 2.0 * np.pi * self.theta

        phase_factor = tf.exp(
            tf.complex(
                tf.zeros_like(phase),
                phase
            )
        )

        # 4. 联合调制：T = A * exp(i*theta)
        modulation = tf.cast(amplitude, tf.complex64) * phase_factor

        return propagated * modulation

    def get_config(self):
        config = super().get_config()

        config.update({
            "grid_size": self.grid_size,
            "pixel_pitch": self.pixel_pitch,
            "wavelength": self.wavelength,
            "distance": self.distance,
        })

        return config
