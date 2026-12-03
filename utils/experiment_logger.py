
# utils/experiment_logger.py

import os
import json
import datetime
import numpy as np
import tensorflow as tf

import configs as cfg


def save_training_record(
    model,
    history=None,
    test_metrics=None,
    delta_n=None,
    argmax_test_accuracy=None,
    use_nonline=None,
    nonlinear_config=None,
    geometry=None
):
    """
    保存本次 D2NN 实验参数、训练历史和模型结构。

    参数：
        model:
            训练完成的 Keras 模型

        history:
            model.fit() 返回的训练历史

        test_metrics:
            model.evaluate() 返回的测试指标

        delta_n:
            材料与空气的折射率差

        argmax_test_accuracy:
            根据探测器最大光强计算的分类准确率

        use_nonline:
            是否启用非线性层

        nonlinear_config:
            非线性层配置列表
    """

    # ==================== 1. 创建保存目录 ====================

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    timestamp = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    params_path = os.path.join(
        cfg.RESULTS_DIR,
        f"training_parameters_{timestamp}.txt"
    )

    # ==================== 2. 收集实验参数 ====================

    training_params = {

        # 1. 训练时间与软件环境
        "training_time": datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,

        # 2. 输入图像与计算网格
        "UPSAMPLE_SIZE": cfg.UPSAMPLE_SIZE,
        "GRID_SIZE": cfg.GRID_SIZE,

        "input_image_original_size": "28x28",
        "input_image_channels": 1,
        "padding_method": "中心补零",

        "padding_each_side": (
            cfg.GRID_SIZE - cfg.UPSAMPLE_SIZE
        ) // 2,

        # 3. 衍射网络结构
        "NUM_DIFFRACTION_LAYERS": cfg.NUM_DIFFRACTION_LAYERS,

        "model_name": model.name,
        "input_dtype": "complex64",
        "output_classes": 10,

        "layer_names": [
            layer.name for layer in model.layers
        ],

        "layer_types": [
            layer.__class__.__name__ for layer in model.layers
        ],

        # 非线性传播参数
        "NONLINEAR_DISTANCE_m": cfg.NONLINEAR_DISTANCE,

        # 实际传播路径统计
        "propagation_geometry": geometry,

        # 实际构建的模型层
        "actual_layer_names": [
            layer.name for layer in model.layers
        ],

        # 4. 光学传播参数
        "WAVELENGTH_m": cfg.WAVELENGTH,
        "PIXEL_PITCH_m": cfg.PIXEL_PITCH,
        "LAYER_DISTANCE_m": cfg.LAYER_DISTANCE,
        "DETECTOR_DISTANCE_m": cfg.DETECTOR_DISTANCE,

        "MATERIAL_REFRACTIVE_INDEX": (
            cfg.MATERIAL_REFRACTIVE_INDEX
        ),

        "AIR_REFRACTIVE_INDEX": (
            cfg.AIR_REFRACTIVE_INDEX
        ),

        "DELTA_N": delta_n,

        # 5. 训练超参数
        "BATCH_SIZE": cfg.BATCH_SIZE,
        "EPOCHS_configured": cfg.EPOCHS,
        "LEARNING_RATE_initial": cfg.LEARNING_RATE,
        "KEEP_TRAINING": cfg.KEEP_TRAINING,

        "loss_function": "Mean Squared Error (MSE)",
        "optimizer": "Adam",
        "learning_rate_schedule": "ExponentialDecay",

        "decay_steps": 100000,
        "decay_rate": 0.96,
        "shuffle_buffer_size": cfg.BUFFER_SIZE,

        # 6. 非线性层配置
        "USE_NONLINEAR": use_nonline,

        "NONLINEAR_CONFIG": nonlinear_config,

        # 7. 模型参数量
        "trainable_parameters": int(
            np.sum([
                np.prod(w.shape)
                for w in model.trainable_weights
            ])
        ),

        "non_trainable_parameters": int(
            np.sum([
                np.prod(w.shape)
                for w in model.non_trainable_weights
            ])
        ),

        # 8. 保存路径
        "weights_path": cfg.WEIGHTS_PATH,
        "height_map_path": cfg.HEIGHT_MAP_PATH,
        "filter_height_map_path": cfg.FILTER_HEIGHT_MAP_PATH,
        "gray_image_dir": cfg.GRAY_IMAGE_DIR,
        "confusion_matrix": cfg.CONFUSION_MATRIX_PATH,
    }

    # ==================== 3. 保存训练历史 ====================

    if history is not None:

        history_data = history.history

        training_params["epochs_completed"] = len(
            history_data.get("loss", [])
        )

        training_params["training_loss"] = (
            history_data.get("loss", [])
        )

        training_params["validation_loss"] = (
            history_data.get("val_loss", [])
        )

        training_params["training_accuracy"] = (
            history_data.get("categorical_accuracy", [])
        )

        training_params["validation_accuracy"] = (
            history_data.get("val_categorical_accuracy", [])
        )

    # ==================== 4. 保存测试结果 ====================

    if test_metrics is not None:

        training_params["test_metrics"] = {
            key: float(value)
            for key, value in test_metrics.items()
        }

    if argmax_test_accuracy is not None:

        training_params["argmax_test_accuracy"] = float(
            argmax_test_accuracy
        )

    # ==================== 5. 写入 TXT 文件 ====================

    with open(params_path, "w", encoding="utf-8") as f:

        f.write(
            "========== D2NN 训练实验参数记录 ==========\n\n"
        )

        for key, value in training_params.items():

            f.write(f"{key}: ")

            f.write(
                json.dumps(
                    value,
                    ensure_ascii=False,
                    default=str
                )
            )

            f.write("\n")

        f.write("\n========== 模型结构 ==========\n")

        model.summary(
            print_fn=lambda line: f.write(line + "\n")
        )

    print(f"本次训练参数已保存至：{params_path}")

    return params_path
