
# -*- coding: utf-8 -*-
"""
角谱传播工具
功能：
1. 构造角谱传播传递函数
2. 实现 TensorFlow/Keras 角谱传播层
"""

import numpy as np
import tensorflow as tf


def make_angular_spectrum_transfer_function(
    grid_size,
    pixel_pitch,
    wavelength,
    distance
):
    """
    构造角谱传播传递函数 H(fx, fy) = exp(i*kz*z)。

    参数：
        grid_size: 计算网格尺寸
        pixel_pitch: 像素间距 (m)
        wavelength: 波长 (m)
        distance: 传播距离 (m)

    返回：
        complex64 类型的传播传递函数
    """

    fx = np.fft.fftshift(
        np.fft.fftfreq(grid_size, d=pixel_pitch)
    )

    fxx, fyy = np.meshgrid(fx, fx, indexing="xy")

    k0 = 2.0 * np.pi / wavelength

    kz_squared = (
        k0**2
        - (2.0 * np.pi * fxx)**2
        - (2.0 * np.pi * fyy)**2
    )

    # 传播波和倏逝波统一使用复数波矢
    kz = np.sqrt(kz_squared.astype(np.complex128))

    transfer = np.exp(1j * kz * distance)

    return tf.constant(
        transfer.astype(np.complex64),
        dtype=tf.complex64
    )


@tf.keras.utils.register_keras_serializable(package="D2NN")
class AngularSpectrumPropagation(tf.keras.layers.Layer):
    """
    固定参数的自由空间角谱传播层。

    输入：
        [batch, N, N] 复数光场

    输出：
        [batch, N, N] 传播后的复数光场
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

        # 初始化传播传递函数
        self.transfer_function = (
            make_angular_spectrum_transfer_function(
                self.grid_size,
                self.pixel_pitch,
                self.wavelength,
                self.distance
            )
        )

    def call(self, inputs):

        # 傅里叶变换
        spectrum = tf.signal.fft2d(inputs)

        # 将零频分量移动到频谱中心
        spectrum_centered = tf.signal.fftshift(
            spectrum,
            axes=(-2, -1)
        )

        # 频域传播
        propagated_centered = (
            spectrum_centered * self.transfer_function
        )

        # 频谱还原
        propagated_spectrum = tf.signal.ifftshift(
            propagated_centered,
            axes=(-2, -1)
        )

        # 逆傅里叶变换
        return tf.signal.ifft2d(propagated_spectrum)

    def get_config(self):

        config = super().get_config()

        config.update({
            "grid_size": self.grid_size,
            "pixel_pitch": self.pixel_pitch,
            "wavelength": self.wavelength,
            "distance": self.distance
        })

        return config
