
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle

from .optical_diagnostics import (
    calculate_intensity,
    calculate_intensity_stats,
)

def view_d2nn_layers(
    model,
    sample_field,
    sample_index=0,
    save_path=None,
    input_images=None,
    input_labels=None
):
    """
    查看 D2NN 中所有衍射层和非线性层的输出。

    每层显示：
        1. 光强分布 |U|^2
        2. 相位分布 angle(U)

    同时打印光强统计信息。

    参数：
        model: 已建立的 D2NN 模型
        sample_field: 输入复数光场，shape=[B,N,N]
        sample_index: 查看 batch 中第几个样本
        save_path: 层输出图片保存路径，可选
        input_images: 原始输入图像数组，可选，形状为 [B,H,W] 或 [B,H,W,C]；
                      如果只传入一张二维图像，也可以是 [H,W]
        input_labels: 输入图像对应的标签，可选，形状为 [B] 或单个标签
    """

    # 1. 自动寻找所有衍射层和非线性层
    layer_items = []

    for layer in model.layers:

        if (
            layer.name.startswith(
                ("diffraction_layer_", "nonlinear_layer_")
            )
            or layer.name == "propagation_to_detector"
        ):
            layer_items.append((layer.name, layer.output))

    if not layer_items:
        raise ValueError(
            "模型中没有找到衍射层或非线性层。"
        )

    # 2. 构建中间层输出模型
    intermediate_outputs = [
        item[1] for item in layer_items
    ]

    viewer_model = tf.keras.Model(
        inputs=model.input,
        outputs=intermediate_outputs
    )

    # 3. 统一输入格式
    sample_field = np.asarray(sample_field)

    if sample_field.ndim == 2:
        sample_field = sample_field[np.newaxis, ...]

    if sample_index >= sample_field.shape[0]:
        raise ValueError("sample_index 超出输入 batch 范围。")


    # ==================== 新增：显示原始输入图像和输入数据 ====================

    # 当前样本真正送入网络的复数光场
    selected_field = sample_field[sample_index]
    input_field_intensity = np.abs(selected_field) ** 2

    # 处理可选的原始输入图像
    selected_image = None
    if input_images is not None:
        input_images = np.asarray(input_images)

        # 允许直接传入单张二维图像
        if input_images.ndim == 2:
            selected_image = input_images
        else:
            if sample_index >= input_images.shape[0]:
                raise ValueError(
                    "sample_index 超出 input_images 的 batch 范围；"
                    "请确保 input_images 与 sample_field 顺序对应。"
                )
            selected_image = input_images[sample_index]

        # 兼容 [H,W,1] 灰度图
        if selected_image.ndim == 3 and selected_image.shape[-1] == 1:
            selected_image = selected_image[..., 0]

    selected_label = None
    if input_labels is not None:
        labels = np.asarray(input_labels)
        if labels.ndim == 0:
            selected_label = labels.item()
        else:
            if sample_index >= len(labels):
                raise ValueError("sample_index 超出 input_labels 的范围。")
            selected_label = labels[sample_index].item()

    # 如果没有提供原始图像，则明确标记：只能显示由输入光场计算出的强度图
    fig_input, input_axes = plt.subplots(1, 3, figsize=(15, 4.8))

    if selected_image is not None:
        if selected_image.ndim == 2:
            input_axes[0].imshow(selected_image, cmap="gray")
        else:
            input_axes[0].imshow(selected_image)
        input_title = "Original Input Image"
        if selected_label is not None:
            input_title += f" (Label: {selected_label})"
        input_axes[0].set_title(input_title)
        input_axes[0].set_xlabel("Pixel X")
        input_axes[0].set_ylabel("Pixel Y")
    else:
        input_axes[0].text(
            0.5, 0.5,
            "Original image not provided\n\n"
            "Pass input_images=... to display it",
            ha="center", va="center", fontsize=11
        )
        input_axes[0].set_title("Original Input Image")
        input_axes[0].axis("off")

    # 第二幅：真正输入网络的光场强度
    im_field = input_axes[1].imshow(
        input_field_intensity, cmap="inferno"
    )
    input_axes[1].set_title("Input Field Intensity |U|²")
    input_axes[1].set_xlabel("Pixel X")
    input_axes[1].set_ylabel("Pixel Y")
    fig_input.colorbar(im_field, ax=input_axes[1], fraction=0.046, pad=0.04)

    # 第三幅：输入数据矩阵可视化
    data_to_show = (
        selected_image if selected_image is not None
        else input_field_intensity
    )
    im_data = input_axes[2].imshow(data_to_show, cmap="viridis")
    data_title = "Original Image Data" if selected_image is not None else "Input Field Intensity Data"
    input_axes[2].set_title(data_title)
    input_axes[2].set_xlabel("Pixel X")
    input_axes[2].set_ylabel("Pixel Y")
    fig_input.colorbar(im_data, ax=input_axes[2], fraction=0.046, pad=0.04)

    # 统计值对应第三幅图所展示的数据
    input_data = np.asarray(data_to_show)
    input_stats = (
        f"Shape: {input_data.shape}\n"
        f"Min: {np.min(input_data):.6g}\n"
        f"Max: {np.max(input_data):.6g}\n"
        f"Mean: {np.mean(input_data):.6g}\n"
        f"Std: {np.std(input_data):.6g}"
    )
    input_axes[2].text(
        1.04, 0.98, input_stats,
        transform=input_axes[2].transAxes,
        va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85)
    )

    fig_input.suptitle(
        f"Input Sample (sample_index={sample_index})",
        fontsize=14
    )
    fig_input.tight_layout(rect=[0, 0, 1, 0.93])

    # 输入图像数据同时输出到控制台，便于检查或复制
    print("\\n========== 输入样本信息 ==========")
    print("sample_index:", sample_index)
    if selected_label is not None:
        print("输入标签:", selected_label)
    if selected_image is not None:
        print("原始输入图像形状:", selected_image.shape)
        # print("原始输入图像数据矩阵：")
        # print(np.array2string(selected_image, threshold=selected_image.size))
    else:
        print("未提供原始输入图像；下面显示的是输入光场强度数据。")
    print("输入光场形状:", selected_field.shape)
    print("输入光场强度统计:", {
        "min": float(np.min(input_field_intensity)),
        "max": float(np.max(input_field_intensity)),
        "mean": float(np.mean(input_field_intensity)),
    })

    if save_path is not None:
        save_root, save_ext = os.path.splitext(save_path)
        input_save_path = f"{save_root}_input{save_ext or '.png'}"
        fig_input.savefig(input_save_path, dpi=300, bbox_inches="tight")
        print(f"输入图像及数据已保存：{input_save_path}")

    plt.show()

    # 4. 获取每一层的输出
    layer_outputs = viewer_model.predict(
        sample_field,
        verbose=0
    )

    if not isinstance(layer_outputs, (list, tuple)):
        layer_outputs = [layer_outputs]

    # ==================== 新增：获取十个探测器响应 ====================

    detector_layer = model.get_layer("detector")

    detector_model = tf.keras.Model(
        inputs=model.input,
        outputs=detector_layer.output
    )

    detector_all = detector_model.predict(
        sample_field,
        verbose=0
    )

    # 获取当前查看的样本
    detector_output = detector_all[sample_index]

    print("\n========== 十个探测器响应 ==========")

    for i, power in enumerate(detector_output):
        print(f"探测器 {i}: {power:.6f}")

    print("预测类别:", np.argmax(detector_output))

    # 5. 计算每一层的光强和相位
    intensity_maps = []
    phase_maps = []

    for output in layer_outputs:

        field = output[sample_index]

        intensity = calculate_intensity(field)
        phase = np.angle(field)

        intensity_maps.append(intensity)
        phase_maps.append(phase)

    # 使用相同光强色标，方便比较不同层的能量变化
    # global_vmax = max(
    #     float(np.max(x)) for x in intensity_maps
    # )
    # if global_vmax <= 0:
    #     global_vmax = 1.0

    # 6. 创建查看窗口
    num_layers = len(layer_items)

    fig, axes = plt.subplots(
        num_layers,
        3,
        figsize=(16, 4 * num_layers),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 1.05]}
    )

    for i, (layer_name, _) in enumerate(layer_items):

        # 获取当前层对应的光强和相位
        intensity = intensity_maps[i]
        phase = phase_maps[i]

        # 获取当前层自己的复振幅
        field = layer_outputs[i][sample_index]

        # ==================== 第一列：光强分布 ====================
        # 每个衍射层使用独立的光强色标
        layer_vmax = float(np.max(intensity))

        if layer_vmax <= 0:
            layer_vmax = 1.0

        im1 = axes[i, 0].imshow(
            intensity,
            cmap="inferno",
            vmin=0,
            vmax=layer_vmax
        )

        axes[i, 0].set_title(f"{layer_name} - Intensity")

        fig.colorbar(
            im1,
            ax=axes[i, 0],
            fraction=0.046,
            pad=0.04
        )

        # 仅在探测器平面绘制 10 个探测区域
        if layer_name == "propagation_to_detector":

            detector_layer = model.get_layer("detector")
            detector_regions = detector_layer.regions

            for detector_id, (x0, x1, y0, y1) in enumerate(
                    detector_regions, start=1
            ):
                # imshow 中数组第 0 维对应纵轴，第 1 维对应横轴
                rect = Rectangle(
                    (y0, x0),
                    y1 - y0,
                    x1 - x0,
                    linewidth=1.8,
                    edgecolor="cyan",
                    facecolor="none"
                )

                axes[i, 0].add_patch(rect)

                # 标注探测器编号
                axes[i, 0].text(
                    y0,
                    x0,
                    str(detector_id),
                    color="white",
                    fontsize=8,
                    fontweight="bold",
                    bbox=dict(
                        facecolor="black",
                        alpha=0.65,
                        edgecolor="none"
                    )
                )

        # ==================== 第二列：相位分布 ====================
        im2 = axes[i, 1].imshow(
            phase,
            cmap="twilight",
            vmin=-np.pi,
            vmax=np.pi
        )

        axes[i, 1].set_title(
            f"{layer_name} - Phase"
        )

        fig.colorbar(
            im2,
            ax=axes[i, 1],
            fraction=0.046,
            pad=0.04
        )

        # ==================== 第三列：光强数据 ====================

        # 计算当前层光强统计数据
        # 注意：calculate_intensity_stats 的输入必须是复振幅 field，
        # 不能传入已经计算过 |U|² 的 intensity。

        stats = calculate_intensity_stats(field)

        total_power = stats["total"]
        max_power = stats["max"]
        min_power = stats["min"]
        mean_power = stats["mean"]
        zero_ratio = stats["near_zero_ratio"] * 100

        # 第三列关闭坐标轴
        axes[i, 2].axis("off")

        # 组织显示内容
        info_text = (
            f"Layer: {layer_name}\n"
            f"Total Power:\n{total_power:.6f}\n"
            f"Maximum:\n{max_power:.6f}\n"
            f"Minimum:\n{min_power:.6f}\n"
            f"Mean Intensity:\n{mean_power:.6f}\n"
            f"Near-zero Ratio:\n{zero_ratio:.2f}%"
        )

        # 仅在探测器平面显示十个探测器的响应
        if layer_name == "propagation_to_detector":
            detector_text = "\n\n========== Detector Responses ==========\n"

            for detector_id, power in enumerate(detector_output, start=1):
                detector_text += f"Detector {detector_id}: {float(power):.6f}\n"

            detector_text += (
                f"\nPredicted Class: {np.argmax(detector_output)}"
            )

            info_text += detector_text

        axes[i, 2].text(
            0.05,
            0.95,
            info_text,
            transform=axes[i, 2].transAxes,
            fontsize=11,
            verticalalignment="top",
            linespacing=1.5,
            bbox=dict(
                boxstyle="round,pad=0.6",
                facecolor="whitesmoke",
                edgecolor="gray",
                alpha=0.9
            )
        )

        axes[i, 2].set_title(f"{layer_name} - Intensity Data")

        # 第一列：光强图坐标轴
        axes[i, 0].set_xlabel("Y pixel")
        axes[i, 0].set_ylabel("X pixel")

        # 第二列：相位图坐标轴
        axes[i, 1].set_xlabel("Y pixel")
        axes[i, 1].set_ylabel("X pixel")

        # 第三列：光强数据，不显示坐标轴
        axes[i, 2].axis("off")

        # 7. 输出光强统计信息
        print(f"\n========== {layer_name} ==========")

        print("最大光强:", float(intensity.max()))
        print("最小光强:", float(intensity.min()))
        print("平均光强:", float(intensity.mean()))

        # 新增：总光强
        total_power = np.sum(intensity)
        print("总光强:", float(total_power))

        zero_ratio = np.mean(intensity < 1e-10)

        print(f"近零光强比例: {zero_ratio * 100:.2f}%")
    # ==================== 新增：绘制探测器响应柱状图 ====================

    plt.figure(figsize=(8, 4))

    plt.bar(
        np.arange(1, 11),
        detector_output
    )

    plt.xticks(np.arange(1, 11))
    plt.xlabel("Detector ID")
    plt.ylabel("Mean Intensity")
    plt.title("Ten Detector Responses")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.tight_layout()

    # 8. 保存图片
    if save_path is not None:

        os.makedirs(
            os.path.dirname(os.path.abspath(save_path)),
            exist_ok=True
        )

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"\n层输出查看结果已保存：{save_path}")

    plt.show()

    return intensity_maps, phase_maps
