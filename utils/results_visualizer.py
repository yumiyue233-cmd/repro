
# utils/results_visualizer.py

import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle


# ==========================================================
# 1. 训练曲线
# ==========================================================

def plot_training_history(
    history,
    save_path=None,
    show=True
):
    """
    绘制训练损失和准确率曲线。

    参数：
        history: Keras History 对象，或 history.history 字典
        save_path: 图片保存路径
        show: 是否显示图片
    """

    history_data = (
        history.history
        if hasattr(history, "history")
        else history
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4)
    )

    # Loss
    axes[0].plot(
        history_data.get("loss", []),
        label="train loss"
    )

    axes[0].plot(
        history_data.get("val_loss", []),
        label="validation loss"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    acc_key = "categorical_accuracy"

    if acc_key in history_data:
        axes[1].plot(
            history_data[acc_key],
            label="train accuracy"
        )

        axes[1].plot(
            history_data.get(
                "val_" + acc_key, []
            ),
            label="validation accuracy"
        )

    axes[1].set_title("Categorical Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()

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

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ==========================================================
# 2. 混淆矩阵
# ==========================================================

def plot_confusion_matrix(
    true_labels,
    predicted_labels,
    class_names,
    save_path=None,
    show=True
):
    """
    根据真实标签和预测标签绘制混淆矩阵。

    返回：
        confusion: 混淆矩阵
        accuracy: argmax 分类准确率
    """

    true_labels = np.asarray(
        true_labels,
        dtype=np.int32
    )

    predicted_labels = np.asarray(
        predicted_labels,
        dtype=np.int32
    )

    if true_labels.shape != predicted_labels.shape:
        raise ValueError(
            "真实标签和预测标签的形状必须一致。"
        )

    num_classes = len(class_names)

    if np.any(true_labels < 0) or np.any(true_labels >= num_classes):
        raise ValueError("真实标签超出类别范围。")

    if np.any(predicted_labels < 0) or np.any(predicted_labels >= num_classes):
        raise ValueError("预测标签超出类别范围。")

    confusion = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    np.add.at(
        confusion,
        (true_labels, predicted_labels),
        1
    )

    accuracy = float(
        np.mean(true_labels == predicted_labels)
    )

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    im = ax.imshow(
        confusion,
        cmap="Blues"
    )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Sample count"
    )

    ax.set(
        title=f"Confusion Matrix (Accuracy: {accuracy:.2%})",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes)
    )

    ax.set_xticklabels(
        class_names,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(class_names)

    threshold = (
        confusion.max() / 2.0
        if confusion.size else 0
    )

    for row in range(num_classes):
        for col in range(num_classes):

            ax.text(
                col,
                row,
                str(confusion[row, col]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if confusion[row, col] > threshold
                    else "black"
                ),
                fontsize=8
            )

    fig.tight_layout()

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

    if show:
        plt.show()
    else:
        plt.close(fig)

    return confusion, accuracy


# ==========================================================
# 3. 随机测试样本 10×5 组图
# ==========================================================

def plot_random_test_results(
    test_images,
    true_labels,
    predicted_labels,
    detector_outputs,
    detector_plane_intensity,
    selected_indices,
    detector_regions,
    class_names,
    save_path=None,
    show=True
):
    """
    绘制随机测试结果。

    每行包含：
        1. 原始输入图像
        2. 探测平面光强
        3. 十个探测器响应
        4. 真实标签
        5. 预测标签

    参数：
        test_images:
            原始测试图像

        true_labels:
            整个测试集真实标签

        predicted_labels:
            整个测试集预测标签

        detector_outputs:
            整个测试集的十个探测器输出

        detector_plane_intensity:
            被选中样本对应的探测平面光强
            shape = [N, GRID_SIZE, GRID_SIZE]

        selected_indices:
            被选中的测试集索引

        detector_regions:
            scaled_detector_regions(GRID_SIZE) 返回的区域

        class_names:
            类别名称
    """

    selected_indices = np.asarray(
        selected_indices,
        dtype=np.int32
    )

    num_samples = len(selected_indices)

    if num_samples == 0:
        raise ValueError("没有可显示的测试样本。")

    if len(detector_plane_intensity) != num_samples:
        raise ValueError(
            "探测平面光强数量必须与选中样本数量一致。"
        )

    fig, axes = plt.subplots(
        num_samples,
        5,
        figsize=(
            19,
            max(3.0 * num_samples, 8)
        ),
        squeeze=False,
        gridspec_kw={
            "width_ratios": [
                1.0, 1.0, 1.8, 0.75, 0.75
            ]
        }
    )

    column_titles = [
        "Input image",
        "Output intensity",
        "Detector results",
        "True label",
        "Predicted label"
    ]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=12
        )

    for row, sample_idx in enumerate(selected_indices):

        true_id = int(true_labels[sample_idx])
        pred_id = int(predicted_labels[sample_idx])

        # --------------------------------------------------
        # 第1列：原始输入图像
        # --------------------------------------------------

        ax = axes[row, 0]

        ax.imshow(
            np.squeeze(test_images[sample_idx]),
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_ylabel(
            f"Sample {row + 1}",
            fontsize=9
        )

        ax.set_xticks([])
        ax.set_yticks([])

        # --------------------------------------------------
        # 第2列：探测平面光强
        # --------------------------------------------------

        ax = axes[row, 1]

        output_image = detector_plane_intensity[row]

        ax.imshow(
            output_image,
            cmap="inferno",
            interpolation="nearest"
        )

        # 绘制十个探测器矩形区域
        for detector_id, (x0, x1, y0, y1) in enumerate(
            detector_regions
        ):

            rect = Rectangle(
                (y0 - 0.5, x0 - 0.5),
                y1 - y0,
                x1 - x0,
                linewidth=1.5,
                edgecolor="cyan",
                facecolor="none"
            )

            ax.add_patch(rect)

            ax.text(
                (y0 + y1 - 1) / 2,
                (x0 + x1 - 1) / 2,
                str(detector_id),
                color="white",
                fontsize=6,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={
                    "facecolor": "black",
                    "alpha": 0.65,
                    "edgecolor": "none",
                    "pad": 0.5
                }
            )

        ax.set_xticks([])
        ax.set_yticks([])

        # --------------------------------------------------
        # 第3列：十个探测器响应
        # --------------------------------------------------

        ax = axes[row, 2]

        values = detector_outputs[sample_idx]

        bar_colors = [
            "tab:orange"
            if cls == pred_id
            else "steelblue"
            for cls in range(len(class_names))
        ]

        ax.bar(
            np.arange(len(class_names)),
            values,
            color=bar_colors,
            width=0.8
        )

        ax.set_xticks(
            np.arange(len(class_names))
        )

        ax.set_xticklabels(
            [str(i) for i in range(len(class_names))],
            fontsize=7
        )

        ax.tick_params(
            axis="y",
            labelsize=7
        )

        ax.set_xlabel(
            "Detector / class",
            fontsize=8
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        # --------------------------------------------------
        # 第4列：真实标签
        # --------------------------------------------------

        ax = axes[row, 3]
        ax.axis("off")

        ax.text(
            0.5,
            0.5,
            f"{true_id}\n{class_names[true_id]}",
            ha="center",
            va="center",
            fontsize=10
        )

        # --------------------------------------------------
        # 第5列：预测标签
        # --------------------------------------------------

        ax = axes[row, 4]
        ax.axis("off")

        ax.text(
            0.5,
            0.5,
            f"{pred_id}\n{class_names[pred_id]}",
            ha="center",
            va="center",
            fontsize=10,
            color=(
                "green"
                if pred_id == true_id
                else "red"
            ),
            fontweight="bold"
        )

    fig.suptitle(
        "Random Test Samples: "
        "Input / Detector-plane Output / "
        "Detector Readings / Labels",
        fontsize=14,
        y=1.002
    )

    fig.tight_layout()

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

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ==========================================================
# 4. 探测器区域布局图
# ==========================================================

def plot_detector_layout(
    grid_size,
    detector_regions,
    save_path=None,
    show=True
):
    """
    绘制探测器在计算网格中的位置。
    """

    detector_plane = np.zeros(
        (grid_size, grid_size),
        dtype=np.float32
    )

    for x0, x1, y0, y1 in detector_regions:
        detector_plane[x0:x1, y0:y1] = 1.0

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    ax.imshow(
        detector_plane,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        f"{len(detector_regions)} detector regions "
        f"on {grid_size}x{grid_size} grid"
    )

    ax.set_xlabel("y pixel")
    ax.set_ylabel("x pixel")

    fig.tight_layout()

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

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
