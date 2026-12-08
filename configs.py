import os
import numpy as np

"""--------------------- 路径依赖项 ------------------------"""
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
# 数据路径
TEST_DIR = os.path.join(ROOT_DIR, "test")
DATA_DIR = os.path.join(ROOT_DIR, "data", "fashion")
# 结果路径
RESULTS_DIR = os.path.join(ROOT_DIR, "training_results")
WEIGHTS_PATH = os.path.join(RESULTS_DIR, "D2NN_phase_only.weights.h5")
HEIGHT_MAP_PATH = os.path.join(RESULTS_DIR, "height_map.npy")
GRAY_IMAGE_DIR = os.path.join(RESULTS_DIR, "gray_height_maps")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")
LAYER_VIEWER_PATH = os.path.join(RESULTS_DIR, "layer_viewer.png")
VIEW_RESULTS_DIR = os.path.join(RESULTS_DIR, "sample_layer_views")
# Lum结果路径
LUM_TEMPLAYER_PATH = os.path.join(RESULTS_DIR, "lum_templayer")
FILTER_HEIGHT_MAP_PATH = os.path.join(RESULTS_DIR, "filter_height_map.npy")
BASE_FSP_PATH = os.path.join(ROOT_DIR, "D2NN_Simulation.fsp")
TEMP_FILE_PATTERN = os.path.join(LUM_TEMPLAYER_PATH, "temp_layer_{}.fsp")
FINAL_FSP = os.path.join(ROOT_DIR, "D2NN_Simulation.fsp")

LUMAPIPATH = (r"C:\Program Files\ANSYS Inc\v252\Lumerical\api\python\lumapi.py")

"""--------------------- 神经网络项 ------------------------"""
BUFFER_SIZE = 1000             # shuffle 缓冲区
BATCH_SIZE = 8
EPOCHS = 50                     # 训练轮数
KEEP_TRAINING = False          # True：从已有权重加载后继续训练
LEARNING_RATE = 0.005

UPSAMPLE_SIZE = 56             # 输入图像上采样尺寸
GRID_SIZE = 56                 # 衍射计算网格：56x56（沿用原代码实际尺寸）
WAVELENGTH = 0.75e-3           # 波长，单位 m；0.75 mm，属于毫米波范围
PIXEL_PITCH = 100e-6           # 网格采样间距，单位 m
LAYER_DISTANCE = 3e-2          # 两相位层之间的传播距离，单位 m
DETECTOR_DISTANCE = 1e-2       # 第二相位层到探测器的传播距离，单位 m
NONLINEAR_DISTANCE = 0.0       # 非线性层前的额外自由空间传播距离，单位：m，默认不增加传播距离
NUM_DIFFRACTION_LAYERS = 5     # 衍射层数量
MATERIAL_REFRACTIVE_INDEX = 1.7227  # 材料折射率
AIR_REFRACTIVE_INDEX = 1.0003   # 空气折射率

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

# VO2 材料参数  "params": VO2_CONFIG.copy()

VO2_CONFIG = {
    # 光学参数
    "wavelength": WAVELENGTH,
    "thickness": 100e-9,      # VO2 薄膜厚度

    # 绝缘态复折射率
    "n_ins": 3.0,
    "k_ins": 0.5,

    # 金属态复折射率
    "n_met": 2.0,
    "k_met": 2.0,

    # 周围介质折射率
    "n_background": 1.0,

    # 相变阈值
    "threshold": 0.5,

    # 相变过渡宽度
    "transition_width": 0.1,

    # 额外相位偏移
    "phase_offset": 0.0,
}

# PEA2PbI4 材料参数  "params": PEA2PBI4_CONFIG.copy()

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
    "reference_intensity_GW_cm2": 1.276821,

    # 论文十分类任务：16 倍参考强度
    "input_intensity_ratio": 16.0,

    # 网络内部 |E|^2 到物理强度的转换系数
    "intensity_scale_GW_cm2_per_unit":
        16.0 * 1.276821,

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
        "activation": "relu",
        "params": {
            "threshold": 0.2
        }
    },
    # 衍射层2与衍射层3之间
    {
        "enabled": False,
        "activation": None,
        "params": {}
    },
    # 34
    {
        "enabled": False,
        "activation": None,
        "params": {}
    },
    # 45
    {
        "enabled": True,
        "activation": None,
        "params": {}
    },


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

"""--------------------- FDTD 项 ------------------------"""
MESH = 25e-6
FDTD_MESH_DX = MESH
FDTD_MESH_DY = MESH
FDTD_MESH_DZ = MESH

SIZE = int(GRID_SIZE)
NUM_LAYERS = int(NUM_DIFFRACTION_LAYERS)

X_PITCH = float(PIXEL_PITCH)
Y_PITCH = float(PIXEL_PITCH)
LAYER_GAP = float(LAYER_DISTANCE)
DETECTOR_GAP = float(DETECTOR_DISTANCE)
WAVELENGTH_M = float(WAVELENGTH)

MATERIAL = "<Object defined dielectric>"
MATERIAL_INDEX = float(MATERIAL_REFRACTIVE_INDEX)
BACKGROUND_INDEX = float(AIR_REFRACTIVE_INDEX)

HIDE_GUI = True

MAX_PARALLEL_PROCESSES = min(NUM_LAYERS, 4, os.cpu_count() or 1)    # 并行数量，默认最多同时启动 4 个 FDTD 会话。
# ==================== 统一全局坐标系 ====================
X_ORIGIN = 0.0 # 全局 XY 原点：整个 D2NN 网格中心
Y_ORIGIN = 0.0
Z_ORIGIN = 0.0 # 全局 Z 原点：第一层衍射层上表面
def pixel_center(i, j):
    """
    根据像素索引计算其在全局坐标系中的中心位置。
    """
    x = X_ORIGIN + (i - (SIZE - 1) / 2) * X_PITCH
    y = Y_ORIGIN + ((SIZE - 1) / 2 - j) * Y_PITCH
    return x, y
SOURCE_GAP = 2 * WAVELENGTH_M   # 光源与输入相位板之间的距离
SOURCE_BOUNDARY_GAP = 2 * WAVELENGTH_M  # 光源与 FDTD 仿真区域 z 负方向边界之间的预留距离
SOURCE_Z = Z_ORIGIN - LAYER_GAP - SOURCE_GAP  # 光源位置
# 输入图像调制层底面
IMAGE_Z_MIN = Z_ORIGIN - LAYER_GAP
# 第一层衍射层上表面
FIRST_LAYER_Z = Z_ORIGIN
# 第 k 层衍射层上表面
def get_layer_z(layer_index):
    return Z_ORIGIN + layer_index * LAYER_GAP
# 探测器位置
DETECTOR_Z = (
    Z_ORIGIN
    + (NUM_LAYERS - 1) * LAYER_GAP
    + DETECTOR_GAP
)
# 整个网格的物理尺寸
GRID_SPAN_X = SIZE * X_PITCH
GRID_SPAN_Y = SIZE * Y_PITCH