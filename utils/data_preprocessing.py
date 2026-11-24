# utils/data_preprocessing.py

import numpy as np
import tensorflow as tf

from configs import (
    DATA_DIR,
    UPSAMPLE_SIZE,
    GRID_SIZE,
    BUFFER_SIZE,
    BATCH_SIZE,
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


def preprocess_image(image):
    """将单张灰度图转换成复数光场。"""

    image = tf.cast(image, tf.float32)

    image = tf.image.resize(
        image,
        [UPSAMPLE_SIZE, UPSAMPLE_SIZE],
        method="nearest"
    )

    image = image / 255.0
    image = tf.squeeze(image, axis=-1)

    phase = 2.0 * np.pi * image

    field = tf.exp(
        tf.complex(tf.zeros_like(phase), phase)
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