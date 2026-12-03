
# -*- coding: utf-8 -*-
"""
训练完成后，独立查看指定测试图片在 D2NN 各层中的光场信息。

功能：
1. 加载训练好的 D2NN 权重，不进行训练；
2. 从 Fashion-MNIST 测试集中读取图片；
3. 支持指定图片索引或随机抽取图片；
4. 显示原始输入图像、输入光场强度、原始图像数据；
5. 显示各衍射层、非线性层和探测器平面的光强及相位；
6. 输出十个探测器的响应和预测类别；
7. 可选择保存每张图片对应的可视化结果。
"""

import os
import numpy as np
import tensorflow as tf

# ==================== 1. 导入项目模块 ====================

from configs import (
    DATA_DIR,
    WEIGHTS_PATH,
    VIEW_RESULTS_DIR,

    UPSAMPLE_SIZE,
    GRID_SIZE,
    NUM_DIFFRACTION_LAYERS,

    PIXEL_PITCH,
    WAVELENGTH,
    LAYER_DISTANCE,
    DETECTOR_DISTANCE,

    BATCH_SIZE,

    USE_NONLINEAR,
    NONLINEAR_CONFIG,
)

from utils import (
    view_d2nn_layers,
    load_test_dataset,
    preprocess_image,
    build_dataset,

    plot_confusion_matrix,
    plot_random_test_results,
    plot_detector_layout
)

from layers import scaled_detector_regions

from D2NNpy_model import build_d2nn


# ==================== 2. 逐张查看参数 ====================

# 是否随机抽取图片
RANDOM_SAMPLE = False

# 指定测试集图片索引，索引从 0 开始
# 例如 [0, 5, 20] 表示查看测试集中的第 1、6、21 张图片
SAMPLE_INDICES = [0]

# RANDOM_SAMPLE=True 时，随机抽取的图片数量
RANDOM_COUNT = 3

# 随机数种子，保证每次随机抽样结果一致
RANDOM_SEED = 42

# 是否保存可视化图片
SAVE_FIGURES = True


# ==================== 3. 十张图片组图参数 ====================

# 组图固定随机抽取数量
GROUP_SAMPLE_COUNT = 10

# 组图固定随机种子
GROUP_RANDOM_SEED = 42


# ==================== 3. Fashion-MNIST 类别名称 ====================

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
# ==================== 4. 图像预处理 ====================
# 导入

# ==================== 5. D2NN 网络 ====================
# 导入

# ==================== 6. 逐张查看索引 ====================

def select_sample_indices(dataset_size):

    if RANDOM_SAMPLE:

        if RANDOM_COUNT <= 0:
            raise ValueError("RANDOM_COUNT 必须大于 0。")

        if RANDOM_COUNT > dataset_size:
            raise ValueError("随机抽取数量超过测试集样本数量。")

        rng = np.random.default_rng(RANDOM_SEED)

        indices = rng.choice(
            dataset_size,
            size=RANDOM_COUNT,
            replace=False
        ).tolist()

    else:

        if len(SAMPLE_INDICES) == 0:
            raise ValueError("SAMPLE_INDICES 不能为空。")

        indices = list(SAMPLE_INDICES)

        for idx in indices:
            if idx < 0 or idx >= dataset_size:
                raise IndexError(
                    f"图片索引 {idx} 超出范围。"
                )

    return indices

# ==================== 7. 组图索引 ====================
def select_group_sample_indices(dataset_size):

    if dataset_size < GROUP_SAMPLE_COUNT:
        raise ValueError("测试集图片数量不足以生成十张组图。")

    rng = np.random.default_rng(GROUP_RANDOM_SEED)

    return rng.choice(
        dataset_size,
        size=GROUP_SAMPLE_COUNT,
        replace=False
    ).tolist()


# ==================== 7. 主程序 ====================

def main():

    print("\n========== D2NN 训练后样本查看工具 ==========")

    # 创建结果保存目录
    if SAVE_FIGURES:
        os.makedirs(
            VIEW_RESULTS_DIR,
            exist_ok=True
        )

    # 读取测试集
    test_images, test_labels = load_test_dataset()

    print("测试集图像数量:", len(test_images))
    print("测试集图像形状:", test_images.shape)
    print("测试集标签形状:", test_labels.shape)

    # 十张图片组图：固定随机种子 42
    group_indices = select_group_sample_indices(
        len(test_images)
    )
    print("\n十张图片组图索引:", group_indices)

    # 逐张查看：由自定义参数决定
    view_indices = select_sample_indices(
        len(test_images)
    )
    print("\n逐张查看图片索引:", view_indices)

    # 检查权重文件
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"没有找到训练权重文件：\n{WEIGHTS_PATH}\n"
            "请先运行训练脚本，生成对应的 weights 文件。"
        )

    # ==================== 重建模型 ====================

    print("\n========== 正在重建 D2NN 模型 ==========")

    model = build_d2nn()

    # 先执行一次前向传播，确保模型变量已经创建
    dummy_field = tf.zeros(
        shape=(1, GRID_SIZE, GRID_SIZE),
        dtype=tf.complex64
    )

    _ = model(dummy_field, training=False)

    # 加载训练权重
    model.load_weights(WEIGHTS_PATH)

    print("模型权重加载成功！")
    print("权重路径:", WEIGHTS_PATH)

    # ==================== 预测整个测试集 ====================

    print("\n========== 开始测试集预测 ==========")

    # 使用与训练阶段相同的数据预处理流程
    test_dataset = build_dataset(
        test_images,
        test_labels,
        training=False
    )
    # 获取所有测试样本的探测器输出
    test_detector_outputs = model.predict(
        test_dataset,
        verbose=1
    )
    # 最大探测器响应对应预测类别
    predicted_labels = np.argmax(
        test_detector_outputs,
        axis=1
    )
    true_labels = np.asarray(
        test_labels,
        dtype=np.int32
    )
    # 绘制混淆矩阵
    confusion, test_accuracy = plot_confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        class_names=CLASS_NAMES,
        save_path=os.path.join(
            VIEW_RESULTS_DIR,
            "confusion_matrix.png"
        ),
        show=True
    )
    print(f"测试集 argmax 准确率：{test_accuracy:.4%}")
    # 保存数值结果
    np.save(
        os.path.join(
            VIEW_RESULTS_DIR,
            "confusion_matrix.npy"
        ),
        confusion
    )
    np.savez(
        os.path.join(
            VIEW_RESULTS_DIR,
            "test_predictions.npz"
        ),
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        detector_outputs=test_detector_outputs
    )


    # ==================== 随机测试结果 10×5 组图 ====================

    # 生成选中样本的复数输入光场
    selected_fields = np.stack([
        preprocess_image(test_images[idx]).numpy()
        for idx in group_indices
    ]).astype(np.complex64)

    # 创建探测器平面辅助模型
    detector_plane_model = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer(
            "propagation_to_detector"
        ).output,
        name="D2NN_detector_plane_visualization"
    )

    # 获取选中样本的探测平面复数光场
    detector_plane_fields = detector_plane_model.predict(
        selected_fields,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    # 复数光场转光强
    detector_plane_intensity = np.abs(
        detector_plane_fields
    ) ** 2

    # 获取探测器区域坐标
    detector_regions = scaled_detector_regions(
        GRID_SIZE
    )

    # 绘制 10×5 组图
    plot_random_test_results(
        test_images=test_images,
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        detector_outputs=test_detector_outputs,
        detector_plane_intensity=detector_plane_intensity,
        selected_indices=group_indices,
        detector_regions=detector_regions,
        class_names=CLASS_NAMES,
        save_path=os.path.join(
            VIEW_RESULTS_DIR,
            "random_test_results_10x5.png"
        ),
        show=True
    )

    # 保存随机抽样索引
    np.save(
        os.path.join(
            VIEW_RESULTS_DIR,
            "group_indices.npy"
        ),
        group_indices
    )

    # ==================== 探测器布局图 ====================

    plot_detector_layout(
        grid_size=GRID_SIZE,
        detector_regions=detector_regions,
        save_path=os.path.join(
            VIEW_RESULTS_DIR,
            "detector_layout.png"
        ),
        show=True
    )

    # ==================== 逐张图片查看 ====================

    for count, sample_idx in enumerate(view_indices):

        print("\n")
        print("=" * 60)
        print(f"正在查看第 {count + 1} 张图片")
        print(f"测试集索引: {sample_idx}")
        print("=" * 60)

        # 获取原始图片和真实标签
        original_image = test_images[sample_idx]
        true_label = int(test_labels[sample_idx])

        # 转换成 D2NN 输入光场
        input_field = preprocess_image(
            original_image
        )

        # 增加 batch 维度
        input_field_batch = input_field.numpy()[
            np.newaxis, ...
        ]

        # ==================== 获取网络预测结果 ====================

        detector_output = model.predict(
            input_field_batch,
            verbose=0
        )[0]

        # 探测器最大响应对应预测类别
        predicted_label = int(
            np.argmax(detector_output)
        )

        print("\n---------- 分类结果 ----------")
        print(
            f"真实类别: {true_label} - "
            f"{CLASS_NAMES[true_label]}"
        )

        print(
            f"预测类别: {predicted_label} - "
            f"{CLASS_NAMES[predicted_label]}"
        )

        print(
            "分类结果:",
            "正确" if predicted_label == true_label else "错误"
        )

        print("\n---------- 十个探测器响应 ----------")

        for detector_id, power in enumerate(
            detector_output,
            start=1
        ):
            print(
                f"探测器 {detector_id}: {power:.8f}"
            )

        # ==================== 设置保存路径 ====================

        if SAVE_FIGURES:

            save_path = os.path.join(
                VIEW_RESULTS_DIR,
                f"sample_{sample_idx}_"
                f"label_{true_label}_"
                f"pred_{predicted_label}.png"
            )

        else:
            save_path = None

        # ==================== 调用 layer_viewer ====================

        view_d2nn_layers(
            model=model,

            # 当前样本的复数输入光场
            sample_field=input_field_batch,

            # 当前 batch 只有一张图片，因此索引为 0
            sample_index=0,

            # 保存路径
            save_path=save_path,

            # 原始 28×28 灰度图像
            # 增加 batch 维度，形状为 [1,28,28,1]
            input_images=original_image[np.newaxis, ...],

            # 真实标签
            input_labels=np.array([true_label])
        )

    print("\n========== 所有样本查看完成 ==========")

    if SAVE_FIGURES:
        print("可视化结果保存目录:")
        print(VIEW_RESULTS_DIR)


if __name__ == "__main__":
    main()
