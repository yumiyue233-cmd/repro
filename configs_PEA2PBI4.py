import os
import numpy as np

"""--------------------- 路径依赖项 ------------------------"""
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
# ==================== 数据路径 ====================
TEST_DIR = os.path.join(ROOT_DIR, "test")
DATA_DIR = os.path.join(ROOT_DIR, "data", "fashion")
# ==================== 训练结果目录 ====================
RESULTS_DIR = os.path.join(ROOT_DIR,"PEA2PbI4_520nm_training_results")
# ==================== 训练结果文件 ====================
WEIGHTS_PATH = os.path.join(RESULTS_DIR,"D2NN_PEA2PbI4_520nm.weights.h5")   # 模型权重
HEIGHT_MAP_PATH = os.path.join(RESULTS_DIR,"PEA2PbI4_height_map.npy")   # 高度图数据
GRAY_IMAGE_DIR = os.path.join(RESULTS_DIR,"PEA2PbI4_gray_height_maps")  # 灰度高度图目录
HISTORY_FIGURE_PATH = os.path.join(RESULTS_DIR,"PEA2PbI4_training_history.png") # 训练历史曲线
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR,"PEA2PbI4_confusion_matrix.png")   # 混淆矩阵
LAYER_DIAGNOSTICS_PATH = os.path.join(RESULTS_DIR,"PEA2PbI4_layer_diagnostics.png") # 网络层诊断图
LAYER_VIEWER_PATH = os.path.join(RESULTS_DIR,"PEA2PbI4_layer_viewer_before_training.png")   # 训练前网络层查看图
DETECTOR_LAYOUT_PATH = os.path.join(RESULTS_DIR,"PEA2PbI4_detector_layout.png") # 探测器布局图
VIEW_RESULTS_DIR = os.path.join(RESULTS_DIR,"PEA2PbI4_sample_layer_views")  # 训练后样本查看结果目录

"""--------------------- 神经网络项 ------------------------"""
BUFFER_SIZE = 1000             # shuffle 缓冲区
BATCH_SIZE = 100
EPOCHS = 1                     # 训练轮数
KEEP_TRAINING = False          # True：从已有权重加载后继续训练
LEARNING_RATE = 0.001

UPSAMPLE_SIZE = 100             # 输入图像上采样尺寸
GRID_SIZE = 200                 # 衍射计算网格：
WAVELENGTH = 520e-9           # 波长，单位 m；520 nm
PIXEL_PITCH = 1e-6           # 网格采样间距，单位 m
NUM_DIFFRACTION_LAYERS = 10     # 衍射层数量
MATERIAL_REFRACTIVE_INDEX = 1.7227  # 材料折射率
AIR_REFRACTIVE_INDEX = 1.0003   # 空气折射率
# ==================== 光场传播距离配置 ====================
INPUT_TO_FIRST_LAYER_DISTANCE = 100e-6  # 单位：m   输入图像所在平面 -> 第一个衍射层
LAYER_DISTANCE = 100e-6  # 单位：m  相邻衍射层之间的传播距离
DETECTOR_DISTANCE = 100e-6  # 单位：m   最后一个衍射层 -> 探测器
NONLINEAR_DISTANCE = 0.0  # 单位：m     衍射层 -> 非线性层之前的额外传播距离

# ==================== 输入光场编码配置 ====================

# 可选：
# "phase"     ：相位编码（原有方式）
# "intensity" ：强度编码（文献对应的输入思路）
INPUT_ENCODING = "intensity"

# 初始背景相位，单位 rad
# 理想平面波入射时设为 0
INPUT_BASE_PHASE = 0.0

# 相位编码深度
# 保留原有 phase = 2*pi*image 的方式
INPUT_PHASE_SCALE = 2.0 * np.pi

# 强度编码的输入强度尺度
# 当前设为 1.0，代表归一化相对强度，不代表 W/m²。
# 后续使用真实材料参数时，需要替换为经过标定的物理强度。
INPUT_INTENSITY_SCALE = 1.0

# ==================== 非线性层配置 ====================

# PEA2PbI4 材料参数  "params": PEA2PBI4_CONFIG.copy()
PEA_REFERENCE_INTENSITY = 1.276821  # 饱和光强
PEA_INPUT_INTENSITY_RATIO = 16.0    # 16 倍参考强度


PEA2PBI4_CONFIG = {

    "material": "PEA2PbI4",

    # 实验样品
    "thickness_nm": 127.8,
    "wavelength_nm": 520.0,

    # Figure 2(f) 实验拟合参数
    "delta_T_NL": 0.458339,
    "I_char_GW_cm2": 1.276821,
    "T_ns": 0.391735,

    # 当前仿真采用 I_char 作为参考强度
    "reference_intensity_GW_cm2": PEA_REFERENCE_INTENSITY,

    "input_intensity_ratio": PEA_INPUT_INTENSITY_RATIO,

    # 网络内部 |E|^2 到物理强度的转换系数
    "intensity_scale_GW_cm2_per_unit":
        PEA_INPUT_INTENSITY_RATIO * PEA_REFERENCE_INTENSITY,

    # 拟合质量
    "fit_R2": 0.99929699,
    "fit_RMSE": 0.00324011,

    "data_source": "Figure 2(f)",
}


# 全局非线性层总开关
USE_NONLINEAR = True

# 每两个相邻衍射层之间独立设置
# 配置数量必须等于 NUM_DIFFRACTION_LAYERS - 1
# relu / sigmoid / tanh / softplus
# power / saturable / linear / VO2 / pea2pbi4
NONLINEAR_CONFIG = [
    # 衍射层1与衍射层2之间
    {
        "enabled": True,
        "activation": "pea2pbi4",
        "params": PEA2PBI4_CONFIG.copy()
    }

    for _ in range(NUM_DIFFRACTION_LAYERS - 1)
]


DETECTOR_REGIONS_BASE500 = [    # 探测区域 500x500 参考坐标，顺序为 (x0,x1,y0,y1)
    (120, 170, 120, 170),
    (120, 170, 240, 290),
    (120, 170, 360, 410),
    (220, 270, 120, 170),
    (220, 270, 200, 250),
    (220, 270, 280, 330),
    (220, 270, 360, 410),
    (320, 370, 120, 170),
    (320, 370, 240, 290),
    (320, 370, 360, 410),
]
# 映射到 GRID_SIZE 网格后，区域宽度为 floor((x1-x0)*GRID_SIZE/500)。

