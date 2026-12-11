import os
import numpy as np

"""--------------------- 路径依赖项 ------------------------"""
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==================== 数据路径 ====================
TEST_DIR = os.path.join(ROOT_DIR, "test")
DATA_DIR = os.path.join(ROOT_DIR, "data", "fashion")

# ==================== 训练结果目录 ====================
RESULTS_DIR = os.path.join(
    ROOT_DIR,
    "PEA2PbI4_520nm_training_results"
)

# ==================== 训练结果文件 ====================
WEIGHTS_PATH = os.path.join(
    RESULTS_DIR,
    "D2NN_PEA2PbI4_520nm.weights.h5"
)
HEIGHT_MAP_PATH = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_height_map.npy"
)
GRAY_IMAGE_DIR = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_gray_height_maps"
)
HISTORY_FIGURE_PATH = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_training_history.png"
)
CONFUSION_MATRIX_PATH = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_confusion_matrix.png"
)
LAYER_DIAGNOSTICS_PATH = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_layer_diagnostics.png"
)
LAYER_VIEWER_PATH = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_layer_viewer_before_training.png"
)
DETECTOR_LAYOUT_PATH = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_detector_layout.png"
)
VIEW_RESULTS_DIR = os.path.join(
    RESULTS_DIR,
    "PEA2PbI4_sample_layer_views"
)

"""--------------------- 神经网络项 ------------------------"""
BUFFER_SIZE = 1000
BATCH_SIZE = 100
EPOCHS = 40
KEEP_TRAINING = False
LEARNING_RATE = 0.001

UPSAMPLE_SIZE = 100
GRID_SIZE = 200
WAVELENGTH = 520e-9
PIXEL_PITCH = 1e-6
NUM_DIFFRACTION_LAYERS = 3
MATERIAL_REFRACTIVE_INDEX = 1.7227
AIR_REFRACTIVE_INDEX = 1.0003

# ==================== 光场传播距离配置 ====================
INPUT_TO_FIRST_LAYER_DISTANCE = 50e-6
LAYER_DISTANCE = 100e-6
DETECTOR_DISTANCE = 100e-6
NONLINEAR_DISTANCE = 0.0

# ==================== 输入光场编码配置 ====================
# amplitude:
#   U = image * exp(i*base_phase)
#   base_phase=0 时，U=image+0j。
#   用于匹配 Kaggle 笔记中直接将归一化图像作为复数输入实部的定义。
#
# intensity:
#   U = sqrt(image) * exp(i*base_phase)
#
# phase:
#   U = exp(i*(2*pi*image + base_phase))
INPUT_ENCODING = "amplitude"

# 初始背景相位，单位 rad
INPUT_BASE_PHASE = 0.0

# 相位编码深度；仅 INPUT_ENCODING="phase" 时使用
INPUT_PHASE_SCALE = 2.0 * np.pi

# 强度编码尺度；仅 INPUT_ENCODING="intensity" 时使用
INPUT_INTENSITY_SCALE = 1.0

# ==================== 非线性层配置 ====================
PEA_REFERENCE_INTENSITY = 1.276821
PEA_INPUT_INTENSITY_RATIO = 16.0

PEA2PBI4_CONFIG = {
    "material": "PEA2PbI4",
    "thickness_nm": 127.8,
    "wavelength_nm": 520.0,
    "delta_T_NL": 0.458339,
    "I_char_GW_cm2": 1.276821,
    "T_ns": 0.391735,
    "reference_intensity_GW_cm2": PEA_REFERENCE_INTENSITY,
    "input_intensity_ratio": PEA_INPUT_INTENSITY_RATIO,
    "intensity_scale_GW_cm2_per_unit":
        PEA_INPUT_INTENSITY_RATIO * PEA_REFERENCE_INTENSITY,
    "fit_R2": 0.99929699,
    "fit_RMSE": 0.00324011,
    "data_source": "Figure 2(f)",
}

USE_NONLINEAR = False

NONLINEAR_CONFIG = [
    {
        "enabled": True,
        "activation": "pea2pbi4",
        "params": PEA2PBI4_CONFIG.copy()
    }
    for _ in range(NUM_DIFFRACTION_LAYERS - 1)
]

# ==================== 探测器区域配置 ====================
# 500×500 参考坐标，坐标顺序为 (x0, x1, y0, y1)
# 每个区域为一个实心矩形

DETECTOR_REGIONS_BASE500 = [
    (120, 170, 120, 170),  # D1
    (120, 170, 240, 290),  # D2
    (120, 170, 360, 410),  # D3

    (220, 270, 120, 170),  # D4
    (220, 270, 200, 250),  # D5
    (220, 270, 280, 330),  # D6
    (220, 270, 360, 410),  # D7

    (320, 370, 120, 170),  # D8
    (320, 370, 240, 290),  # D9
    (320, 370, 360, 410),  # D10
]
