import numpy as np
import tensorflow as tf

import configs_PEA2PBI4 as CFG
from D2NNpy_model import build_d2nn

# 1. 构建模型
model = build_d2nn(CFG)

# 2. 加载当前训练权重
model.load_weights(CFG.WEIGHTS_PATH)

# 3. 读取训练数据中的真实输入光场
from utils.data_preprocessing import load_dataset, build_dataset

_, _, test_images, test_labels = load_dataset(CFG.DATA_DIR)

test_dataset = build_dataset(
    test_images,
    test_labels,
    config=CFG,
    training=False,
    seed=42
)

first_batch = next(iter(test_dataset))
sample_field = first_batch[0][:1]

# 4. 提取每个衍射层的输出
layer_names = [
    f"diffraction_layer_{i}"
    for i in range(1, CFG.NUM_DIFFRACTION_LAYERS + 1)
]

outputs = [
    model.get_layer(name).output
    for name in layer_names
]

diagnostic_model = tf.keras.Model(
    inputs=model.input,
    outputs=outputs
)

# 5. 执行前向传播
layer_outputs = diagnostic_model.predict(
    sample_field,
    verbose=0
)

# 6. 统计各层总光强
print("\n========== 完整网络能量检查 ==========")

for i, output in enumerate(layer_outputs):

    power = np.sum(np.abs(output[0]) ** 2)

    if i == 0:
        ratio = 1.0
    else:
        previous_power = np.sum(
            np.abs(layer_outputs[i - 1][0]) ** 2
        )
        ratio = power / (previous_power + 1e-20)

    print(
        f"衍射层 {i + 1}: "
        f"Total Power={power:.8f}, "
        f"Energy Ratio={ratio:.8f}"
    )