# utils/data_preprocessing.py

import numpy as np
import tensorflow as tf

from configs import (
    DATA_DIR,
    UPSAMPLE_SIZE,
    GRID_SIZE,
    BUFFER_SIZE,
    BATCH_SIZE,
    INPUT_ENCODING,
    INPUT_BASE_PHASE,
    INPUT_PHASE_SCALE,
    INPUT_INTENSITY_SCALE,
)

from .mnist_reader import load_mnist


def load_dataset():
    """读取训练集和测试集。"""

    train_images, train_labels = load_mnist(
        path=DATA_DIR,
        kind="train"
    )

    test_images, test_labels = load_mnist(
        path=DATA_DIR,
        kind="t10k"
    )

    train_images = np.asarray(train_images).reshape(
        -1, 28, 28, 1
    ).astype(np.float32)

    test_images = np.asarray(test_images).reshape(
        -1, 28, 28, 1
    ).astype(np.float32)

    train_labels = np.asarray(train_labels).astype(
        np.int32
    ).reshape(-1)

    test_labels = np.asarray(test_labels).astype(
        np.int32
    ).reshape(-1)

    return train_images, train_labels, test_images, test_labels


def load_test_dataset():
    """只读取测试集，不加载训练集。"""

    test_images, test_labels = load_mnist(
        path=DATA_DIR,
        kind="t10k"
    )

    test_images = np.asarray(
        test_images
    ).reshape(-1, 28, 28, 1).astype(np.float32)

    test_labels = np.asarray(
        test_labels
    ).astype(np.int32).reshape(-1)

    if len(test_images) != len(test_labels):
        raise ValueError("测试集图像数量与标签数量不一致。")

    return test_images, test_labels


def encode_input_field(
    image,
    encoding="intensity",
    base_phase=0.0,
    phase_scale=6.283185307179586,
    intensity_scale=1.0,
):
    """
    将归一化灰度图像转换为复数输入光场。

    Parameters
    ----------
    image:
        已归一化到 [0, 1] 的图像张量。

    encoding:
        "phase"     : 相位编码
        "intensity" : 强度编码

    base_phase:
        输入光场的背景相位，单位 rad。

    phase_scale:
        相位编码系数， 2*pi。

    intensity_scale:
        强度编码的尺度。
        1.0 表示相对强度；只有经过物理标定后才能将其解释为 W/m²。

    Returns
    -------
    field:
        tf.complex64 类型的复数光场。
    """

    image = tf.cast(image, tf.float32)

    # 防止图像数据超出正常范围
    image = tf.clip_by_value(image, 0.0, 1.0)

    base_phase = tf.cast(base_phase, tf.float32)

    if encoding == "phase":

        # 振幅恒定，图像信息写入相位
        amplitude = tf.ones_like(image)

        phase = (
            phase_scale * image
            + base_phase
        )

    elif encoding == "intensity":

        # 图像信息写入光强
        intensity = intensity_scale * image

        # 光强转换为振幅
        amplitude = tf.sqrt(
            tf.maximum(intensity, 0.0)
        )

        # 初始相位设为均匀背景相位
        phase = tf.ones_like(image) * base_phase

    else:
        raise ValueError(
            f"不支持的输入编码模式: {encoding}。"
            "请选择 'phase' 或 'intensity'。"
        )

    # 构造复数光场：
    # U = A * exp(i*phase)
    real_part = amplitude * tf.cos(phase)
    imag_part = amplitude * tf.sin(phase)

    field = tf.complex(
        real_part,
        imag_part
    )

    return tf.cast(field, tf.complex64)

def preprocess_image(image):
    """将单张灰度图转换成复数光场。"""

    image = tf.cast(image, tf.float32)

    image = tf.image.resize(
        image,
        [UPSAMPLE_SIZE, UPSAMPLE_SIZE],
        method="nearest"
    )


    image = tf.cast(image, tf.float32) / 255.0
    image = tf.squeeze(image, axis=-1)

    # 根据配置选择输入光场编码方式
    field = encode_input_field(
        image=image,
        encoding=INPUT_ENCODING,
        base_phase=INPUT_BASE_PHASE,
        phase_scale=INPUT_PHASE_SCALE,
        intensity_scale=INPUT_INTENSITY_SCALE,
    )

    if GRID_SIZE < UPSAMPLE_SIZE:
        raise ValueError(
            "GRID_SIZE 必须大于或等于 UPSAMPLE_SIZE。"
        )

    total_pad = GRID_SIZE - UPSAMPLE_SIZE
    pad_before = total_pad // 2
    pad_after = total_pad - pad_before

    field = tf.pad(
        field,
        paddings=[
            [pad_before, pad_after],
            [pad_before, pad_after]
        ],
        mode="CONSTANT",
        constant_values=tf.constant(
            0.0 + 0.0j,
            dtype=tf.complex64
        )
    )

    return tf.cast(field, tf.complex64)


def preprocess(image, label):
    """图像预处理，并将标签转换为 one-hot。"""

    field = preprocess_image(image)

    label = tf.one_hot(
        tf.cast(label, tf.int32),
        depth=10
    )

    return field, label


def build_dataset(images, labels, training=False):
    """构建 TensorFlow 数据集。"""

    dataset = tf.data.Dataset.from_tensor_slices(
        (images, labels)
    )

    dataset = dataset.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(BUFFER_SIZE)

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset