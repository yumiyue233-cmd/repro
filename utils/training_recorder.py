# -*- coding: utf-8 -*-
"""
D2NN 实验记录工具。

记录配置模块中的光学/网络参数、非线性配置、模型中实际构建的
非线性层、训练超参数、训练历史和测试结果。

本版本不再依赖 configs.py 中的全局变量；必须将本次实验实际使用的
config 模块对象传入 save_training_record()。
"""

import json
import os
from datetime import datetime

import numpy as np


def _to_jsonable(value):
    """将 NumPy、TensorFlow 和常见 Python 对象转换为 JSON 可序列化对象。"""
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

    # TensorFlow Tensor / Variable
    if hasattr(value, "numpy"):
        try:
            return _to_jsonable(value.numpy())
        except Exception:
            pass

    return repr(value)


def _config_value(config, name, default=None):
    """安全读取配置模块属性。"""
    return getattr(config, name, default)


def _model_input_dtype(model):
    try:
        return str(model.inputs[0].dtype)
    except Exception:
        return None


def extract_nonlinear_layers(model, nonlinear_config=None):
    """提取模型中实际存在的 NonlinearActivation 层及其配置。"""
    nonlinear_config = nonlinear_config or []
    records = []

    for model_layer_index, layer in enumerate(model.layers):
        if layer.__class__.__name__ != "NonlinearActivation":
            continue

        try:
            gap_number = int(layer.name.rsplit("_", 1)[-1])
            gap_index = gap_number - 1
        except (ValueError, IndexError):
            gap_number = None
            gap_index = None

        cfg = None
        if gap_index is not None and 0 <= gap_index < len(nonlinear_config):
            cfg = nonlinear_config[gap_index]

        params = getattr(layer, "params", {}) or {}
        activation = getattr(layer, "activation", None)

        records.append({
            "order": len(records) + 1,
            "model_layer_index": model_layer_index,
            "layer_name": layer.name,
            "gap_index": gap_index,
            "between_diffraction_layers": (
                f"{gap_number}-{gap_number + 1}"
                if gap_number is not None else None
            ),
            "configured_enabled": (
                bool(cfg.get("enabled", False)) if cfg is not None else None
            ),
            "configured_activation": (
                cfg.get("activation") if cfg is not None else None
            ),
            "activation": activation,
            "material": params.get("material"),
            "params": _to_jsonable(params),
            "epsilon": getattr(layer, "epsilon", None),
            "custom_function": (
                repr(getattr(layer, "custom_fn", None))
                if getattr(layer, "custom_fn", None) is not None
                else None
            ),
        })

    return records


def build_nonlinear_gap_records(
    nonlinear_config,
    actual_nonlinear_layers,
    use_nonlinear,
):
    """逐间隔对比配置预期状态与模型实际结构。"""
    actual_by_gap = {
        item["gap_index"]: item
        for item in actual_nonlinear_layers
        if item["gap_index"] is not None
    }

    records = []
    for gap_index, cfg in enumerate(nonlinear_config):
        configured_enabled = bool(cfg.get("enabled", False))
        expected_enabled = bool(use_nonlinear) and configured_enabled
        actual = actual_by_gap.get(gap_index)
        actually_built = actual is not None

        records.append({
            "gap_index": gap_index,
            "between_diffraction_layers": f"{gap_index + 1}-{gap_index + 2}",
            "configured_enabled": configured_enabled,
            "effective_enabled": expected_enabled,
            "activation": cfg.get("activation"),
            "params": _to_jsonable(cfg.get("params", {})),
            "actually_built": actually_built,
            "actual_layer_name": actual.get("layer_name") if actual else None,
            "actual_activation": actual.get("activation") if actual else None,
            "configuration_matches_model": (
                actually_built == expected_enabled
            ),
        })

    return records


def _collect_config_parameters(config):
    """
    收集配置模块中大写常量。
    排除模块、函数、类等非实验参数，保留路径字符串。
    """
    result = {}
    for name in dir(config):
        if not name.isupper():
            continue
        try:
            value = getattr(config, name)
        except Exception:
            continue
        if callable(value) or hasattr(value, "__spec__"):
            continue
        result[name] = _to_jsonable(value)
    return result


def save_training_record(
    model,
    config,
    history=None,
    test_metrics=None,
    delta_n=None,
    argmax_test_accuracy=None,
    geometry=None,
    extra_metrics=None,
):
    """
    保存本次 D2NN 实验记录，同时输出 TXT 和 JSON。

    Parameters
    ----------
    model:
        已训练的 Keras 模型。
    config:
        本次实验实际使用的配置模块，例如 configs_PEA2PBI4。
    history:
        Keras History 对象或 history 字典。
    test_metrics:
        model.evaluate(..., return_dict=True) 的结果。
    delta_n:
        用于相位高度图换算的折射率差；它不是 PEA 的吸收参数。
    argmax_test_accuracy:
        十个探测器输出取 argmax 得到的测试准确率。
    geometry:
        calculate_propagation_geometry() 返回的字典。
    extra_metrics:
        可选的其他实验指标。
    """
    if config is None:
        raise ValueError("必须传入本次实验实际使用的 config 模块。")

    save_dir = _config_value(config, "RESULTS_DIR", None)
    if not save_dir:
        raise ValueError("config.RESULTS_DIR 未设置。")
    os.makedirs(save_dir, exist_ok=True)

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    history_data = (
        history.history if hasattr(history, "history")
        else (history or {})
    )
    history_data = _to_jsonable(history_data)

    nonlinear_config = _config_value(config, "NONLINEAR_CONFIG", []) or []
    use_nonlinear = bool(_config_value(config, "USE_NONLINEAR", False))

    actual_layers = extract_nonlinear_layers(
        model=model,
        nonlinear_config=nonlinear_config,
    )
    gap_records = build_nonlinear_gap_records(
        nonlinear_config=nonlinear_config,
        actual_nonlinear_layers=actual_layers,
        use_nonlinear=use_nonlinear,
    )

    mismatches = [
        item for item in gap_records
        if not item["configuration_matches_model"]
    ]

    try:
        total_params = int(model.count_params())

        trainable_params = int(
            sum(
                np.prod(weight.shape)
                for weight in model.trainable_weights
            )
        )

        non_trainable_params = (
                total_params - trainable_params
        )



    except Exception:
        trainable_params = int(sum(
            np.prod(tuple(weight.shape))
            for weight in model.trainable_weights
        ))

    training_params = {
        "record_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "config_module": getattr(config, "__name__", repr(config)),
        "model": {
            "name": getattr(model, "name", None),
            "input_dtype": _model_input_dtype(model),
            "input_shape": _to_jsonable(
                getattr(model, "input_shape", None)
            ),
            "output_shape": _to_jsonable(
                getattr(model, "output_shape", None)
            ),
            "layer_names": [layer.name for layer in model.layers],
            "layer_types": [
                layer.__class__.__name__ for layer in model.layers
            ],
            "parameter_count": {
            "total": total_params,
            "trainable": trainable_params,
            "non_trainable": non_trainable_params,
            },
        },
        "config": _collect_config_parameters(config),
        "optical_geometry": _to_jsonable(geometry),
        "phase_height_conversion": {
            "delta_n": delta_n,
            "note": (
                "delta_n 用于把相位调制层相位换算为等效高度；"
                "请确认配置中的折射率对应实际相位调制结构，"
                "不能直接把 PEA2PbI4 的材料参数当作相位板折射率。"
            ),
        },
        "nonlinear": {
            "global_enabled": use_nonlinear,
            "configured_gap_count": len(nonlinear_config),
            "configured_enabled_layer_count": (
                sum(bool(c.get("enabled", False)) for c in nonlinear_config)
                if use_nonlinear else 0
            ),
            "actual_layer_count": len(actual_layers),
            "actual_layers": actual_layers,
            "gap_records": gap_records,
            "configuration_model_mismatches": mismatches,
        },
        "training": {
            "batch_size": _config_value(config, "BATCH_SIZE"),
            "epochs_configured": _config_value(config, "EPOCHS"),
            "epochs_completed": len(history_data.get("loss", [])),
            "learning_rate": _config_value(config, "LEARNING_RATE"),
            "optimizer": "Adam",
            "loss_function": "Mean Squared Error (MSE)",
            "keep_training": _config_value(config, "KEEP_TRAINING"),
            "history": history_data,
        },
        "test": {
            "metrics": _to_jsonable(test_metrics),
            "argmax_accuracy": (
                float(argmax_test_accuracy)
                if argmax_test_accuracy is not None else None
            ),
            "extra_metrics": _to_jsonable(extra_metrics),
        },
    }

    txt_path = os.path.join(
        save_dir, f"training_parameters_{timestamp}.txt"
    )
    json_path = os.path.join(
        save_dir, f"training_parameters_{timestamp}.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            _to_jsonable(training_params),
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("========== D2NN 训练实验参数记录 ==========\n\n")
        file.write(json.dumps(
            _to_jsonable(training_params),
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        ))
        file.write("\n\n========== 模型结构 ==========\n")
        model.summary(print_fn=lambda line: file.write(line + "\n"))

    print(f"\n实验记录 TXT：{txt_path}")
    print(f"实验记录 JSON：{json_path}")
    print(f"实际构建的非线性层数量：{len(actual_layers)}")
    if mismatches:
        print("警告：配置与模型结构不一致的非线性间隔：", mismatches)

    return txt_path
