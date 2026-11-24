
# diffraction_layer.py

import numpy as np
import tensorflow as tf

from layers.angular_spectrum import AngularSpectrumPropagation


# ==================== 相位约束 ====================

@tf.keras.utils.register_keras_serializable()
class PhaseConstraint(tf.keras.constraints.Constraint):
    """将相位值限制在 [0, 2π] 范围内。"""

    def __call__(self, w):
        return tf.clip_by_value(w, 0.0, 2.0 * np.pi)

    def get_config(self):
        return {}


# ==================== 可训练衍射层 ====================

@tf.keras.utils.register_keras_serializable(package="D2NN")
class DiffractionLayer(tf.keras.layers.Layer):
    """
    先进行固定距离的角谱传播，
    再通过可训练 phase map 调制相位。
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

        self.phase = self.add_weight(
            name="phase",
            shape=(self.grid_size, self.grid_size),

            initializer=tf.keras.initializers.RandomUniform(
                minval=0.0,
                maxval=2.0 * np.pi
            ),

            trainable=True,
            constraint=PhaseConstraint(),
        )

        super().build(input_shape)

    def call(self, inputs):

        # 1. 角谱传播
        propagated = self.propagation(inputs)

        # 2. 构造相位调制因子 exp(i * phase)
        phase_modulation = tf.exp(
            tf.complex(
                tf.zeros_like(self.phase),
                self.phase
            )
        )

        # 3. 相位调制
        return propagated * phase_modulation

    def get_config(self):

        config = super().get_config()

        config.update({
            "grid_size": self.grid_size,
            "pixel_pitch": self.pixel_pitch,
            "wavelength": self.wavelength,
            "distance": self.distance,
        })

        return config
