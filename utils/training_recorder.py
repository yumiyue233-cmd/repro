# utils/training_recorder.py
# -*- coding: utf-8 -*-

"""
D2NN 实验记录工具

保存内容：
1. 光学与网络结构参数
2. 配置中的非线性参数
3. 模型中实际构建的非线性层及其参数
4. 训练超参数、训练历史和测试结果
5. 模型结构摘要
"""

import os
import json
from datetime import datetime

import numpy as np


def _to_jsonable(value):
    """将常见 NumPy / Python 数据转换为可写入 JSON 的类型。"""
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def extract_nonlinear_layers(model, nonlinear_config=None):
    """
    提取模型中实际构建的非线性层。

    根据 nonlinear_layer_N 的名称，
    判断非线性层位于第 N 个衍射层间隔。
    """

    nonlinear_layers = []

    for layer_index, layer in enumerate(model.layers):

        if layer.__class__.__name__ != "NonlinearActivation":
            continue

        # 从名称中提取间隔编号
        # nonlinear_layer_1 -> gap_index = 0
        try:
            gap_number = int(layer.name.rsplit("_", 1)[-1])
            gap_index = gap_number - 1
        except (ValueError, IndexError):
            gap_number = None
            gap_index = None

        # 获取该位置对应的配置
        config = None

        if (
            nonlinear_config is not None
            and gap_index is not None
            and 0 <= gap_index < len(nonlinear_config)
        ):
            config = nonlinear_config[gap_index]

        nonlinear_layers.append({

            "order": len(nonlinear_layers) + 1,

            "model_layer_index": layer_index,

            "layer_name": layer.name,

            "gap_index": gap_index,

            "between_diffraction_layers": (
                f"{gap_number}-{gap_number + 1}"
                if gap_number is not None else None
            ),

            "corresponding_config_index": gap_index,

            "configured_enabled": (
                config.get("enabled")
                if config is not None else None
            ),

            "configured_activation": (
                config.get("activation")
                if config is not None else None
            ),

            "activation": getattr(
                layer, "activation", None
            ),

            "material": (
                getattr(layer, "params", {}).get("material")
                if getattr(layer, "activation", None) == "pea2pbi4"
                else None
            ),

            "params": _to_jsonable(
                getattr(layer, "params", {})
            ),

            "epsilon": getattr(
                layer, "epsilon", None
            ),

            "custom_function": (
                repr(layer.custom_fn)
                if getattr(layer, "custom_fn", None) is not None
                else None
            )
        })

    return nonlinear_layers


def build_nonlinear_gap_records(
    nonlinear_config,
    actual_nonlinear_layers,
    use_nonlinear
):
    """
    按衍射层间隔整理非线性配置和实际构建结果。
    """

    actual_by_gap = {
        layer["gap_index"]: layer
        for layer in actual_nonlinear_layers
        if layer["gap_index"] is not None
    }

    gap_records = []

    for i, config in enumerate(nonlinear_config):

        # 配置文件中的启用状态
        configured_enabled = bool(
            config.get("enabled", False)
        )

        # 考虑全局开关后的实际预期状态
        expected_enabled = (
            bool(use_nonlinear) and configured_enabled
        )

        # 模型中是否实际存在这一位置的非线性层
        actual_layer = actual_by_gap.get(i)

        gap_records.append({

            "gap_index": i,

            "between_diffraction_layers": (
                f"{i + 1}-{i + 2}"
            ),

            "configured_enabled": configured_enabled,

            "effective_enabled": expected_enabled,

            "activation": config.get("activation"),

            "params": _to_jsonable(
                config.get("params", {})
            ),

            "actually_built": actual_layer is not None,

            "actual_layer_name": (
                actual_layer["layer_name"]
                if actual_layer else None
            ),

            "actual_activation": (
                actual_layer["activation"]
                if actual_layer else None
            ),

            "configuration_matches_model": (
                actual_layer is not None
                if expected_enabled
                else actual_layer is None
            )
        })

    return gap_records


def save_training_record(
    model,
    history=None,
    test_metrics=None,
    delta_n=None,
    argmax_test_accuracy=None,
    use_nonlinear=None,
    nonlinear_config=None,
    geometry=None,
    save_dir=None
):
    """
    保存 D2NN 训练实验记录为 TXT 文件。

    use_nonlinear:
        是否启用非线性层。未传入时读取 configs.py。

    nonlinear_config:
        configs.py 中的非线性配置列表。未传入时读取 configs.py。
    """

    from configs import (
        RESULTS_DIR,
        BATCH_SIZE,
        EPOCHS,
        LEARNING_RATE,
        KEEP_TRAINING,
        BUFFER_SIZE,
        GRID_SIZE,
        UPSAMPLE_SIZE,
        WAVELENGTH,
        PIXEL_PITCH,
        LAYER_DISTANCE,
        DETECTOR_DISTANCE,
        NONLINEAR_DISTANCE,
        NUM_DIFFRACTION_LAYERS,
        MATERIAL_REFRACTIVE_INDEX,
        AIR_REFRACTIVE_INDEX,
        USE_NONLINEAR,
        NONLINEAR_CONFIG,
    )

    # 未显式传参时，使用当前 configs.py 配置。
    if use_nonlinear is None:
        use_nonlinear = USE_NONLINEAR
    if nonlinear_config is None:
        nonlinear_config = NONLINEAR_CONFIG

    if save_dir is None:
        save_dir = RESULTS_DIR

    os.makedirs(save_dir, exist_ok=True)

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    txt_path = os.path.join(
        save_dir,
        f"training_parameters_{timestamp}.txt"
    )

    # 读取训练历史；兼容 Keras History 对象和普通字典。
    history_data = (
        history.history
        if hasattr(history, "history")
        else (history or {})
    )

    # ==================== 非线性层结构提取 ====================

    # 从实际模型中提取非线性层
    actual_nonlinear_layers = extract_nonlinear_layers(
        model=model,
        nonlinear_config=nonlinear_config
    )

    # 按照每个衍射层间隔整理配置与实际结构
    nonlinear_gap_records = build_nonlinear_gap_records(
        nonlinear_config=nonlinear_config,
        actual_nonlinear_layers=actual_nonlinear_layers,
        use_nonlinear=use_nonlinear
    )

    # 整理测试指标，兼容 NumPy 数值类型。
    if test_metrics is not None:
        test_metrics = _to_jsonable(test_metrics)

    training_params = {
        "training_time": now.strftime("%Y-%m-%d %H:%M:%S"),

        # 1. 网络与输入参数
        "model_name": model.name,
        "GRID_SIZE": GRID_SIZE,
        "UPSAMPLE_SIZE": UPSAMPLE_SIZE,
        "NUM_DIFFRACTION_LAYERS": NUM_DIFFRACTION_LAYERS,
        "input_dtype": str(model.inputs[0].dtype),
        "layer_names": [layer.name for layer in model.layers],
        "layer_types": [
            layer.__class__.__name__ for layer in model.layers
        ],

        # 2. 光学参数
        "WAVELENGTH_m": WAVELENGTH,
        "PIXEL_PITCH_m": PIXEL_PITCH,
        "LAYER_DISTANCE_m": LAYER_DISTANCE,
        "DETECTOR_DISTANCE_m": DETECTOR_DISTANCE,
        "NONLINEAR_DISTANCE_m": NONLINEAR_DISTANCE,
        "MATERIAL_REFRACTIVE_INDEX": MATERIAL_REFRACTIVE_INDEX,
        "AIR_REFRACTIVE_INDEX": AIR_REFRACTIVE_INDEX,
        "DELTA_N": delta_n,
        "PROPAGATION_GEOMETRY": geometry,

        # 3. 非线性层参数：配置值 + 实际网络结构
        # 全局非线性开关
        "USE_NONLINEAR_CONFIGURED": bool(use_nonlinear),
        # 所有间隔的非线性配置
        "NONLINEAR_CONFIG_CONFIGURED": _to_jsonable(
            nonlinear_config
        ),
        # 非线性间隔总数
        "NONLINEAR_GAP_COUNT": len(nonlinear_config),
        # 配置中启用的非线性层数量
        "NONLINEAR_LAYER_COUNT_CONFIGURED": sum(
            1 for config in nonlinear_config
            if config.get("enabled", False)
        ) if use_nonlinear else 0,
        # 实际构建的非线性层数量
        "NONLINEAR_LAYER_COUNT_ACTUAL": len(
            actual_nonlinear_layers
        ),
        # 实际构建的非线性层信息
        "NONLINEAR_LAYERS_ACTUAL": actual_nonlinear_layers,
        # 每个间隔的完整记录（包括未启用的位置）
        "NONLINEAR_GAP_RECORDS": nonlinear_gap_records,
        # 模型中是否实际存在非线性层
        "NONLINEAR_ENABLED_ACTUAL": (
                len(actual_nonlinear_layers) > 0
        ),

        # 4. 训练参数
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS_configured": EPOCHS,
        "LEARNING_RATE_initial": LEARNING_RATE,
        "KEEP_TRAINING": KEEP_TRAINING,
        "BUFFER_SIZE": BUFFER_SIZE,
        "loss_function": "Mean Squared Error (MSE)",
        "optimizer": "Adam",
        "learning_rate_schedule": "ExponentialDecay",
        "decay_steps": 100000,
        "decay_rate": 0.96,

        # 5. 模型参数量
        "trainable_parameters": int(sum(
            np.prod(w.shape) for w in model.trainable_weights
        )),
        "non_trainable_parameters": int(sum(
            np.prod(w.shape) for w in model.non_trainable_weights
        )),

        # 6. 测试结果
        "argmax_test_accuracy": (
            float(argmax_test_accuracy)
            if argmax_test_accuracy is not None else None
        ),
        "test_metrics": test_metrics,
    }

    # 7. 训练历史
    training_params["epochs_completed"] = len(
        history_data.get("loss", [])
    )
    training_params["training_loss"] = history_data.get("loss", [])
    training_params["validation_loss"] = history_data.get("val_loss", [])
    training_params["training_accuracy"] = history_data.get(
        "categorical_accuracy", []
    )
    training_params["validation_accuracy"] = history_data.get(
        "val_categorical_accuracy", []
    )

    # 8. 写入 TXT：每个参数使用 JSON 格式，便于阅读和后续解析。
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("========== D2NN 训练实验参数记录 ==========\n\n")

        for key, value in training_params.items():
            f.write(f"{key}:\n")
            f.write(json.dumps(
                _to_jsonable(value),
                ensure_ascii=False,
                indent=4
            ))
            f.write("\n\n")

        f.write("========== 模型结构 ==========\n")
        model.summary(print_fn=lambda line: f.write(line + "\n"))

    print(f"\n本次训练参数已保存至：{txt_path}")
    print(f"实际构建的非线性层数量：{len(actual_nonlinear_layers)}")

    return txt_path
