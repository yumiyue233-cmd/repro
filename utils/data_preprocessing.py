# utils/data_preprocessing.py

import numpy as np
import tensorflow as tf

from .mnist_reader import load_mnist


def load_dataset(data_dir):
    """读取训练集和测试集。"""

    train_images, train_labels = load_mnist(
        path=data_dir,
        kind="train"
    )

    test_images, test_labels = load_mnist(
        path=data_dir,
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

    return (
        train_images,
        train_labels,
        test_images,
        test_labels
    )


def load_test_dataset(data_dir):
    """只读取测试集，不加载训练集。"""

    test_images, test_labels = load_mnist(
        path=data_dir,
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
    encoding="amplitude",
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
        "amplitude" : 振幅编码，U = image * exp(i * base_phase)
                      与 Kaggle 笔记中将归一化灰度值直接作为
                      复数输入实部的方式一致。
        "intensity" : 强度编码，U = sqrt(intensity) * exp(i*base_phase)
        "phase"     : 相位编码，U = exp(i*(phase_scale*image+base_phase))

    base_phase:
        输入光场的背景相位，单位 rad。

    phase_scale:
        相位编码系数，默认 2*pi。

    intensity_scale:
        强度编码的尺度。仅在 encoding="intensity" 时使用。
        1.0 表示归一化相对强度，不代表 W/m²。

    Returns
    -------
    field:
        tf.complex64 类型的复数光场。
    """

    image = tf.cast(image, tf.float32)
    image = tf.clip_by_value(image, 0.0, 1.0)
    base_phase = tf.cast(base_phase, tf.float32)

    if encoding == "amplitude":
        # 直接将归一化灰度值作为光场振幅。
        # base_phase=0 时，U = image + 0j。
        amplitude = image
        phase = tf.ones_like(image) * base_phase

    elif encoding == "intensity":
        # 图像信息写入光强：I_field = intensity_scale * image。
        intensity = intensity_scale * image
        amplitude = tf.sqrt(tf.maximum(intensity, 0.0))
        phase = tf.ones_like(image) * base_phase

    elif encoding == "phase":
        # 振幅恒定，图像信息写入相位。
        amplitude = tf.ones_like(image)
        phase = phase_scale * image + base_phase

    else:
        raise ValueError(
            f"不支持的输入编码模式: {encoding}。"
            "请选择 'amplitude'、'intensity' 或 'phase'。"
        )

    # 构造复数光场：U = A * exp(i*phase)。
    real_part = amplitude * tf.cos(phase)
    imag_part = amplitude * tf.sin(phase)

    field = tf.complex(real_part, imag_part)

    return tf.cast(field, tf.complex64)


def preprocess_image(image, config):
    """
    将单张灰度图转换为指定配置的复数输入光场。

    保留原仓库的数据尺寸处理：
    28x28 -> UPSAMPLE_SIZE x UPSAMPLE_SIZE -> GRID_SIZE x GRID_SIZE。
    """

    image = tf.cast(image, tf.float32)

    # 28x28 -> UPSAMPLE_SIZE x UPSAMPLE_SIZE
    image = tf.image.resize(
        image,
        [config.UPSAMPLE_SIZE, config.UPSAMPLE_SIZE],
        method="nearest"
    )

    # 归一化至 [0, 1]
    image = image / 255.0
    image = tf.squeeze(image, axis=-1)

    # 根据配置编码为复数输入光场
    field = encode_input_field(
        image=image,
        encoding=config.INPUT_ENCODING,
        base_phase=config.INPUT_BASE_PHASE,
        phase_scale=config.INPUT_PHASE_SCALE,
        intensity_scale=config.INPUT_INTENSITY_SCALE,
    )

    # 检查网格大小
    if config.GRID_SIZE < config.UPSAMPLE_SIZE:
        raise ValueError(
            "GRID_SIZE 必须大于或等于 UPSAMPLE_SIZE"
        )

    # 居中补零至 GRID_SIZE x GRID_SIZE
    total_pad = config.GRID_SIZE - config.UPSAMPLE_SIZE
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


def preprocess(image, label, config):
    field = preprocess_image(image, config)

    label = tf.one_hot(
        tf.cast(label, tf.int32),
        depth=10
    )

    return field, label


def build_dataset(
    images,
    labels,
    config,
    training=False,
    seed=42
):
    """根据传入配置构建 TensorFlow 数据集。"""

    dataset = tf.data.Dataset.from_tensor_slices(
        (images, labels)
    )

    dataset = dataset.map(
        lambda image, label: preprocess(
            image,
            label,
            config
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=config.BUFFER_SIZE,
            seed=seed,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(config.BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
