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
                f"探测区域映射后为空：{(x0, x1, y0, y1)}"
            )

        regions.append((x0, x1, y0, y1))

    return regions


# ==================== 探测器层 ====================

@tf.keras.utils.register_keras_serializable(package="D2NN")
class Detector(tf.keras.layers.Layer):
    """
    按 Kaggle 笔记本的方式读取探测器：

    1. 每个探测区域内对光场振幅 |U| 求和；
    2. 每个样本分别除以其 10 个探测值中的最大值；
    3. 对归一化结果平方。

    输入：
        complex optical field [batch, N, N]

    输出：
        归一化并平方后的探测值 [batch, 10]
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
        # 光场振幅 |U|，而不是光强 |U|²
        amplitude = tf.abs(inputs)

        region_sums = []

        # 分别计算每个探测区域内的振幅总和
        for x0, x1, y0, y1 in self.regions:
            region_amplitude = amplitude[:, x0:x1, y0:y1]

            region_sums.append(
                tf.reduce_sum(
                    region_amplitude,
                    axis=(1, 2)
                )
            )

        # [batch, 10]
        detector_values = tf.stack(
            region_sums,
            axis=-1
        )

        # 每个样本独立归一化：除以该样本的最大探测值
        max_detector_value = tf.reduce_max(
            detector_values,
            axis=-1,
            keepdims=True
        )

        normalized_values = tf.math.divide_no_nan(
            detector_values,
            max_detector_value
        )

        # 与笔记本一致：归一化后平方
        return tf.square(normalized_values)

    def get_config(self):
        config = super().get_config()

        config.update({
            "grid_size": self.grid_size,
            "detector_regions_base500": (
                self.detector_regions_base500
            )
        })

        return config
