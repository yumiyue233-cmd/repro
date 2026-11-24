import os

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
EPOCHS = 1                     # 训练轮数
KEEP_TRAINING = False          # True：从已有权重加载后继续训练
LEARNING_RATE = 0.01

UPSAMPLE_SIZE = 56             # 输入图像上采样尺寸
GRID_SIZE = 56                 # 衍射计算网格：56x56（沿用原代码实际尺寸）
WAVELENGTH = 0.75e-3           # 波长，单位 m；0.75 mm，属于毫米波范围
PIXEL_PITCH = 100e-6           # 网格采样间距，单位 m
LAYER_DISTANCE = 3e-2          # 两相位层之间的传播距离，单位 m
DETECTOR_DISTANCE = 1e-2       # 第二相位层到探测器的传播距离，单位 m
NUM_DIFFRACTION_LAYERS = 2     # 衍射层数量
MATERIAL_REFRACTIVE_INDEX = 1.7227  # 材料折射率
AIR_REFRACTIVE_INDEX = 1.0003   # 空气折射率
# 非线性层配置
USE_NONLINEAR = True
# 可以分别配置每个衍射层之间的非线性函数
NONLINEAR_CONFIG = [
    {
        "activation": "relu",
        "params": {"threshold": 0.001}
    },
    # {
    #     "activation": "saturable",
    #     "params": {"saturation_intensity": 1.0}
    # },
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