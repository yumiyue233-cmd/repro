# -*- coding: utf-8 -*-
"""
D2NN 训练后样本查看工具

功能：
1. 加载指定配置和训练权重，不进行训练；
2. 读取 Fashion-MNIST 测试集；
3. 计算整个测试集的预测结果和混淆矩阵；
4. 固定随机种子抽取 10 张图片，生成 10×5 组图；
5. 自定义索引或随机抽取样本，逐张查看 D2NN 各层光强和相位；
6. 显示探测器布局、探测器响应；
7. 可保存图片和数值结果。

运行示例：
    python D2NNpy_view_trained_samples.py

使用 PEA2PbI4 配置：
    python D2NNpy_view_trained_samples.py --config configs_PEA2PBI4
"""

import os
import argparse
import importlib

import numpy as np
import tensorflow as tf


# ==========================================================
# 1. 配置
# ==========================================================
# ==================== 配置选择 ====================

# 在这里选择要使用的配置模块
CONFIG_NAME = "configs_PEA2PBI4"

# 可选：
# CONFIG_NAME = "configs"
# CONFIG_NAME = "configs_VO2"

# 是否随机抽取逐张查看的样本
RANDOM_SAMPLE = False

# RANDOM_SAMPLE=False 时使用的测试集索引
# 例如 [0, 5, 20] 表示查看第 1、6、21 张图片
SAMPLE_INDICES = [0,1,2]

# RANDOM_SAMPLE=True 时随机抽取的数量
RANDOM_COUNT = 3

# 逐张查看的随机种子
RANDOM_SEED = 42


# ==========================================================
# 2. 10 张图片组图配置
# ==========================================================

# 固定抽取 10 张图片
GROUP_SAMPLE_COUNT = 1

# 组图随机种子
GROUP_RANDOM_SEED = 42


# ==========================================================
# 3. 结果保存配置
# ==========================================================

SAVE_FIGURES = True

# 是否保存预测结果、混淆矩阵数据和抽样索引
SAVE_NUMERIC_RESULTS = True


# ==========================================================
# 4. Fashion-MNIST 类别名称
# ==========================================================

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


# ==========================================================
# 5. 加载配置模块
# ==========================================================

def load_config(config_name="configs_PEA2PBI4"):
    """
    根据命令行参数加载配置模块。

    默认：
        configs.py

    也可以使用：
        configs_PEA2PBI4.py
    """

    try:
        config = importlib.import_module(config_name)

    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"无法导入配置模块：{config_name}\n"
            "请确认对应的 .py 文件位于项目根目录，"
            "并且模块名称填写正确。"
        ) from exc

    return config


def validate_config(config):
    """检查查看程序需要的配置项。"""

    required_items = [
        "DATA_DIR",
        "WEIGHTS_PATH",
        "VIEW_RESULTS_DIR",

        "GRID_SIZE",
        "UPSAMPLE_SIZE",
        "NUM_DIFFRACTION_LAYERS",

        "PIXEL_PITCH",
        "WAVELENGTH",
        "LAYER_DISTANCE",
        "DETECTOR_DISTANCE",
        "NONLINEAR_DISTANCE",

        "BATCH_SIZE",

        "USE_NONLINEAR",
        "NONLINEAR_CONFIG",

        "INPUT_ENCODING",
        "INPUT_BASE_PHASE",
        "INPUT_PHASE_SCALE",
        "INPUT_INTENSITY_SCALE",

        "DETECTOR_REGIONS_BASE500",
    ]

    missing = [
        name
        for name in required_items
        if not hasattr(config, name)
    ]

    if missing:
        raise AttributeError(
            "当前配置文件缺少以下参数：\n"
            + "\n".join(missing)
        )

    if config.GRID_SIZE <= 0:
        raise ValueError("GRID_SIZE 必须大于 0。")

    if config.UPSAMPLE_SIZE <= 0:
        raise ValueError("UPSAMPLE_SIZE 必须大于 0。")

    if config.UPSAMPLE_SIZE > config.GRID_SIZE:
        raise ValueError(
            "UPSAMPLE_SIZE 不能大于 GRID_SIZE。"
        )

    if config.NUM_DIFFRACTION_LAYERS < 1:
        raise ValueError(
            "NUM_DIFFRACTION_LAYERS 至少为 1。"
        )

    if config.BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE 必须大于 0。")

    # 只有启用非线性时，才检查各间隔的非线性配置。
    if config.USE_NONLINEAR:

        expected_gaps = config.NUM_DIFFRACTION_LAYERS - 1

        if len(config.NONLINEAR_CONFIG) != expected_gaps:
            raise ValueError(
                f"当前有 {config.NUM_DIFFRACTION_LAYERS} 个衍射层，"
                f"因此需要 {expected_gaps} 个非线性间隔配置；"
                f"当前实际配置数量为 {len(config.NONLINEAR_CONFIG)}。"
            )

        for i, item in enumerate(config.NONLINEAR_CONFIG):

            if not isinstance(item, dict):
                raise TypeError(
                    f"NONLINEAR_CONFIG[{i}] 必须是字典。"
                )

            if "enabled" not in item:
                raise ValueError(
                    f"NONLINEAR_CONFIG[{i}] 缺少 enabled。"
                )

            if item["enabled"]:

                if not item.get("activation"):
                    raise ValueError(
                        f"第 {i + 1} 个间隔已启用非线性，"
                        "但没有设置 activation。"
                    )

                if "params" not in item:
                    raise ValueError(
                        f"第 {i + 1} 个间隔缺少 params。"
                    )

    if len(config.DETECTOR_REGIONS_BASE500) != 10:
        raise ValueError(
            "当前查看程序按照十分类任务编写，"
            "DETECTOR_REGIONS_BASE500 必须包含 10 个区域。"
        )


# ==========================================================
# 6. 选择逐张查看的样本
# ==========================================================

def select_sample_indices(dataset_size):
    """根据 RANDOM_SAMPLE 和 SAMPLE_INDICES 选择样本。"""

    if dataset_size <= 0:
        raise ValueError("测试集为空。")

    if RANDOM_SAMPLE:

        if RANDOM_COUNT <= 0:
            raise ValueError(
                "RANDOM_COUNT 必须大于 0。"
            )

        if RANDOM_COUNT > dataset_size:
            raise ValueError(
                "RANDOM_COUNT 超过测试集样本数量。"
            )

        rng = np.random.default_rng(RANDOM_SEED)

        indices = rng.choice(
            dataset_size,
            size=RANDOM_COUNT,
            replace=False
        ).tolist()

    else:

        if len(SAMPLE_INDICES) == 0:
            raise ValueError(
                "SAMPLE_INDICES 不能为空。"
            )

        indices = list(SAMPLE_INDICES)

        for idx in indices:

            if not isinstance(idx, (int, np.integer)):
                raise TypeError(
                    f"样本索引必须是整数，当前为：{idx}"
                )

            if idx < 0 or idx >= dataset_size:
                raise IndexError(
                    f"样本索引 {idx} 超出范围，"
                    f"测试集共有 {dataset_size} 张图片。"
                )

        if len(set(indices)) != len(indices):
            raise ValueError(
                "SAMPLE_INDICES 中存在重复索引。"
            )

    return indices


# ==========================================================
# 7. 选择 10 张组图样本
# ==========================================================

def select_group_sample_indices(dataset_size):
    """固定随机种子抽取 10 张图片。"""

    if dataset_size < GROUP_SAMPLE_COUNT:
        raise ValueError(
            f"测试集只有 {dataset_size} 张图片，"
            f"不足以抽取 {GROUP_SAMPLE_COUNT} 张。"
        )

    rng = np.random.default_rng(
        GROUP_RANDOM_SEED
    )

    return rng.choice(
        dataset_size,
        size=GROUP_SAMPLE_COUNT,
        replace=False
    ).tolist()


# ==========================================================
# 8. 主程序
# ==========================================================

def main():

    # ------------------------------------------------------
    # 8.1 读取命令行配置
    # ------------------------------------------------------

    # ==================== 加载配置 ====================

    CFG = load_config(CONFIG_NAME)
    validate_config(CFG)

    print(f"\n当前使用配置：{CONFIG_NAME}")
    print(f"权重文件：{CFG.WEIGHTS_PATH}")
    print(f"结果保存目录：{CFG.VIEW_RESULTS_DIR}")

    print("\n========== D2NN 训练后样本查看工具 ==========")

    print("当前配置模块：", CONFIG_NAME)
    print("网格尺寸：", CFG.GRID_SIZE)
    print("上采样尺寸：", CFG.UPSAMPLE_SIZE)
    print("衍射层数量：", CFG.NUM_DIFFRACTION_LAYERS)
    print("输入编码：", CFG.INPUT_ENCODING)
    print("是否启用非线性：", CFG.USE_NONLINEAR)

    # ------------------------------------------------------
    # 8.2 创建结果目录
    # ------------------------------------------------------

    if SAVE_FIGURES or SAVE_NUMERIC_RESULTS:

        os.makedirs(
            CFG.VIEW_RESULTS_DIR,
            exist_ok=True
        )

    # ------------------------------------------------------
    # 8.3 导入项目模块
    # ------------------------------------------------------

    from D2NNpy_model import build_d2nn

    from utils import (
        load_test_dataset,
        build_dataset,
        preprocess_image,

        view_d2nn_layers,

        plot_confusion_matrix,
        plot_random_test_results,
        plot_detector_layout,
    )

    from layers.detector import scaled_detector_regions

    # ------------------------------------------------------
    # 8.4 读取测试集
    # ------------------------------------------------------

    print("\n========== 读取测试集 ==========")

    test_images, test_labels = load_test_dataset(
        CFG.DATA_DIR
    )

    test_labels = np.asarray(
        test_labels,
        dtype=np.int32
    ).reshape(-1)

    print("测试集图像数量：", len(test_images))
    print("测试集图像形状：", test_images.shape)
    print("测试集标签形状：", test_labels.shape)

    if len(test_images) != len(test_labels):
        raise ValueError(
            "测试集图像数量与标签数量不一致。"
        )

    # ------------------------------------------------------
    # 8.5 选择样本
    # ------------------------------------------------------

    group_indices = select_group_sample_indices(
        len(test_images)
    )

    view_indices = select_sample_indices(
        len(test_images)
    )

    print("\n10 张组图样本索引：")
    print(group_indices)

    print("\n逐张查看样本索引：")
    print(view_indices)

    # ------------------------------------------------------
    # 8.6 检查权重文件
    # ------------------------------------------------------

    if not os.path.isfile(CFG.WEIGHTS_PATH):

        raise FileNotFoundError(
            f"没有找到模型权重文件：\n"
            f"{CFG.WEIGHTS_PATH}\n\n"
            "请确认当前配置对应的训练权重已经生成。"
        )

    # ------------------------------------------------------
    # 8.7 重建模型
    # ------------------------------------------------------

    print("\n========== 重建 D2NN 模型 ==========")

    model = build_d2nn(CFG)

    # 使用符合当前配置的复数输入形状执行一次前向传播。
    # 确保模型变量已经创建。
    dummy_field = tf.zeros(
        shape=(
            1,
            CFG.GRID_SIZE,
            CFG.GRID_SIZE
        ),
        dtype=tf.complex64
    )

    _ = model(
        dummy_field,
        training=False
    )

    model.summary()

    print("\n========== 配置与模型检查 ==========")

    print("当前配置模块：", CFG.__name__)
    print("配置衍射层数量：", CFG.NUM_DIFFRACTION_LAYERS)
    print("全局非线性开关：", CFG.USE_NONLINEAR)
    print("非线性配置数量：", len(CFG.NONLINEAR_CONFIG))

    print("\n========== 实际模型结构 ==========")

    diffraction_count = 0
    nonlinear_count = 0

    for layer in model.layers:
        if layer.name.startswith("diffraction_layer_"):
            diffraction_count += 1
            print("[衍射层]", layer.name)

        elif layer.name.startswith("nonlinear_layer_"):
            nonlinear_count += 1
            print("[非线性层]", layer.name)

        elif layer.name.startswith("propagation_to_nonlinear_"):
            print("[非线性前传播]", layer.name)

        elif layer.name == "propagation_to_detector":
            print("[探测器前传播]", layer.name)

    print("\n配置衍射层数量：", CFG.NUM_DIFFRACTION_LAYERS)
    print("实际衍射层数量：", diffraction_count)
    print("实际非线性层数量：", nonlinear_count)

    # ------------------------------------------------------
    # 8.8 加载训练权重
    # ------------------------------------------------------

    print("\n========== 加载训练权重 ==========")

    model.load_weights(
        CFG.WEIGHTS_PATH
    )

    print("模型权重加载成功！")
    print("权重路径：", CFG.WEIGHTS_PATH)

    # ------------------------------------------------------
    # 8.9 构建测试数据集
    # ------------------------------------------------------

    print("\n========== 构建测试数据集 ==========")

    test_dataset = build_dataset(
        test_images,
        test_labels,
        config=CFG,
        training=False
    )

    # ------------------------------------------------------
    # 8.10 预测整个测试集
    # ------------------------------------------------------

    print("\n========== 开始测试集预测 ==========")

    test_detector_outputs = model.predict(
        test_dataset,
        verbose=1
    )

    if (
        test_detector_outputs.ndim != 2
        or test_detector_outputs.shape[1] != 10
    ):
        raise RuntimeError(
            "模型输出形状异常，"
            f"期望 [N,10]，实际为 "
            f"{test_detector_outputs.shape}。"
        )

    if not np.all(np.isfinite(test_detector_outputs)):
        raise FloatingPointError(
            "模型预测结果中出现 NaN 或 Inf，"
            "请检查模型权重和非线性层。"
        )

    predicted_labels = np.argmax(
        test_detector_outputs,
        axis=1
    )

    true_labels = test_labels

    test_accuracy = float(
        np.mean(predicted_labels == true_labels)
    )

    print(
        f"\n测试集 Argmax 准确率：{test_accuracy:.4%}"
    )

    # ------------------------------------------------------
    # 8.11 绘制混淆矩阵
    # ------------------------------------------------------

    print("\n========== 绘制混淆矩阵 ==========")

    confusion_save_path = (
        os.path.join(
            CFG.VIEW_RESULTS_DIR,
            "confusion_matrix.png"
        )
        if SAVE_FIGURES else None
    )

    confusion, confusion_accuracy = plot_confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        class_names=CLASS_NAMES,
        save_path=confusion_save_path,
        show=True
    )

    print(
        f"混淆矩阵计算准确率：{confusion_accuracy:.4%}"
    )

    # ------------------------------------------------------
    # 8.12 保存预测数值
    # ------------------------------------------------------

    if SAVE_NUMERIC_RESULTS:

        np.save(
            os.path.join(
                CFG.VIEW_RESULTS_DIR,
                "confusion_matrix.npy"
            ),
            confusion
        )

        np.savez(
            os.path.join(
                CFG.VIEW_RESULTS_DIR,
                "test_predictions.npz"
            ),
            true_labels=true_labels,
            predicted_labels=predicted_labels,
            detector_outputs=test_detector_outputs
        )

    # ------------------------------------------------------
    # 8.13 生成 10 张图片组图所需的复数输入光场
    # ------------------------------------------------------

    print("\n========== 生成 10 张组图输入光场 ==========")

    selected_fields = np.stack(
        [
            preprocess_image(
                test_images[idx],
                CFG
            ).numpy()
            for idx in group_indices
        ],
        axis=0
    ).astype(np.complex64)

    print(
        "组图输入光场形状：",
        selected_fields.shape
    )

    # ------------------------------------------------------
    # 8.14 提取探测器平面复数光场
    # ------------------------------------------------------

    print("\n========== 提取探测器平面光场 ==========")

    # D2NNpy_model.py 中已经确认存在该层：
    # name="propagation_to_detector"
    #
    # 该层输出是探测器之前的复数光场，
    # 不是十个探测器的最终响应。

    detector_plane_layer = model.get_layer(
        "propagation_to_detector"
    )

    detector_plane_model = tf.keras.Model(
        inputs=model.input,
        outputs=detector_plane_layer.output,
        name="D2NN_detector_plane_visualization"
    )

    detector_plane_fields = detector_plane_model.predict(
        selected_fields,
        batch_size=CFG.BATCH_SIZE,
        verbose=0
    )

    # 复数光场转换为光强
    detector_plane_intensity = np.abs(
        detector_plane_fields
    ) ** 2

    print(
        "探测器平面复数光场形状：",
        detector_plane_fields.shape
    )

    print(
        "探测器平面光强形状：",
        detector_plane_intensity.shape
    )

    # ------------------------------------------------------
    # 8.15 获取探测器区域
    # ------------------------------------------------------

    detector_regions = scaled_detector_regions(
        CFG.GRID_SIZE,
        CFG.DETECTOR_REGIONS_BASE500
    )

    print("\n探测器区域坐标：")

    for i, region in enumerate(
        detector_regions,
        start=1
    ):
        print(f"探测器 {i}: {region}")

    # ------------------------------------------------------
    # 8.16 绘制随机测试结果 10×5 组图
    # ------------------------------------------------------

    print("\n========== 绘制 10×5 随机测试组图 ==========")

    group_save_path = (
        os.path.join(
            CFG.VIEW_RESULTS_DIR,
            "random_test_results_10x5.png"
        )
        if SAVE_FIGURES else None
    )

    plot_random_test_results(
        test_images=test_images,
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        detector_outputs=test_detector_outputs,
        detector_plane_intensity=detector_plane_intensity,
        selected_indices=group_indices,
        detector_regions=detector_regions,
        class_names=CLASS_NAMES,
        save_path=group_save_path,
        show=True
    )

    # 保存组图样本索引
    if SAVE_NUMERIC_RESULTS:

        np.save(
            os.path.join(
                CFG.VIEW_RESULTS_DIR,
                "group_indices.npy"
            ),
            np.asarray(group_indices)
        )

    # ------------------------------------------------------
    # 8.17 绘制探测器布局
    # ------------------------------------------------------

    print("\n========== 绘制探测器布局 ==========")

    detector_layout_save_path = (
        os.path.join(
            CFG.VIEW_RESULTS_DIR,
            "detector_layout.png"
        )
        if SAVE_FIGURES else None
    )

    plot_detector_layout(
        grid_size=CFG.GRID_SIZE,
        detector_regions=detector_regions,
        save_path=detector_layout_save_path,
        show=True
    )

    # ------------------------------------------------------
    # 8.18 逐张查看指定样本
    # ------------------------------------------------------

    print("\n========== 开始逐张查看样本 ==========")

    for count, sample_idx in enumerate(
        view_indices,
        start=1
    ):

        print("\n")
        print("=" * 65)
        print(f"正在查看第 {count} 张图片")
        print(f"测试集索引：{sample_idx}")
        print("=" * 65)

        # 原始图像
        original_image = test_images[sample_idx]

        # 真实标签
        true_label = int(
            true_labels[sample_idx]
        )

        # 当前样本的复数输入光场
        input_field = preprocess_image(
            original_image,
            CFG
        )

        input_field_batch = input_field.numpy()[
            np.newaxis, ...
        ].astype(np.complex64)

        # --------------------------------------------------
        # 获取模型预测
        # --------------------------------------------------

        detector_output = model.predict(
            input_field_batch,
            verbose=0
        )[0]

        predicted_label = int(
            np.argmax(detector_output)
        )

        print("\n---------- 分类结果 ----------")

        print(
            f"真实类别：{true_label} - "
            f"{CLASS_NAMES[true_label]}"
        )

        print(
            f"预测类别：{predicted_label} - "
            f"{CLASS_NAMES[predicted_label]}"
        )

        print(
            "分类结果：",
            "正确" if predicted_label == true_label else "错误"
        )

        # --------------------------------------------------
        # 输出十个探测器的响应
        # --------------------------------------------------

        print("\n---------- 十个探测器响应 ----------")

        for detector_id, power in enumerate(
            detector_output,
            start=1
        ):
            print(
                f"探测器 {detector_id}: {power:.8f}"
            )

        # --------------------------------------------------
        # 设置保存路径
        # --------------------------------------------------

        if SAVE_FIGURES:

            save_path = os.path.join(
                CFG.VIEW_RESULTS_DIR,
                f"sample_{sample_idx}_"
                f"label_{true_label}_"
                f"pred_{predicted_label}.png"
            )

        else:
            save_path = None

        # --------------------------------------------------
        # 调用已有的层查看工具
        # --------------------------------------------------

        view_d2nn_layers(
            model=model,

            # 当前样本的复数输入光场
            sample_field=input_field_batch,

            # 当前 batch 只有一张图片
            sample_index=0,

            # 层输出图保存路径
            save_path=save_path,

            # 原始 Fashion-MNIST 图像
            input_images=original_image[
                np.newaxis, ...
            ],

            # 当前样本真实标签
            input_labels=np.asarray(
                [true_label],
                dtype=np.int32
            )
        )

    # ------------------------------------------------------
    # 8.19 结束
    # ------------------------------------------------------

    print("\n========== 所有样本查看完成 ==========")

    if SAVE_FIGURES or SAVE_NUMERIC_RESULTS:

        print("\n结果保存目录：")
        print(CFG.VIEW_RESULTS_DIR)

    print("\n本次查看使用的配置：", CONFIG_NAME)


# ==========================================================
# 9. 程序入口
# ==========================================================

if __name__ == "__main__":
    main()