
# detector.py

import tensorflow as tf


# ==================== 探测区域坐标映射 ====================


def scaled_detector_regions(
    grid_size,
    detector_regions_base500
):
    """
    将 500×500 参考坐标映射到实际计算网格。

    detector_regions_base500:
        每个探测区域为 (x0, x1, y0, y1)
    """

    regions = []

    for x0_ref, x1_ref, y0_ref, y1_ref in detector_regions_base500:

        x0 = x0_ref * grid_size // 500
        x1 = x1_ref * grid_size // 500

        y0 = y0_ref * grid_size // 500
        y1 = y1_ref * grid_size // 500

        x0 = max(0, min(grid_size, x0))
        x1 = max(0, min(grid_size, x1))

        y0 = max(0, min(grid_size, y0))
        y1 = max(0, min(grid_size, y1))

        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"探测区域映射后为空："
                f"{(x0, x1, y0, y1)}"
            )

        regions.append((x0, x1, y0, y1))

    return regions



# ==================== 探测器层 ====================

@tf.keras.utils.register_keras_serializable(package="D2NN")
class Detector(tf.keras.layers.Layer):
    """
    计算 10 个探测区域内的平均光强 |U|²。

    输入：
        complex optical field [batch, N, N]

    输出：
        每个探测区域的平均光强 [batch, 10]
    """

    def __init__(
            self,
            grid_size,
            detector_regions_base500,
            **kwargs
    ):
        super().__init__(**kwargs)

        self.grid_size = int(grid_size)

        self.detector_regions_base500 = [
            tuple(int(v) for v in region)
            for region in detector_regions_base500
        ]

        self.regions = scaled_detector_regions(
            self.grid_size,
            self.detector_regions_base500
        )

    def call(self, inputs):

        # 计算光强 |U|²
        intensity = tf.math.real(
            inputs * tf.math.conj(inputs)
        )

        region_means = []

        # 分别计算每个探测区域的平均光强
        for x0, x1, y0, y1 in self.regions:

            region_intensity = intensity[
                :, x0:x1, y0:y1
            ]

            region_means.append(
                tf.reduce_mean(
                    region_intensity,
                    axis=(1, 2)
                )
            )

        # 输出 [batch, 10]
        return tf.stack(
            region_means,
            axis=-1
        )

    def get_config(self):
        config = super().get_config()

        config.update({
            "grid_size": self.grid_size,
            "detector_regions_base500": (
                self.detector_regions_base500
            )
        })

        return config