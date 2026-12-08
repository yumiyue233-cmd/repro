# 非线性层光学响应测试

import tensorflow as tf
import numpy as np

from layers import NonlinearActivation


# 构造复振幅输入
amplitude = tf.ones((2, 56, 56), dtype=tf.float32)

phase = tf.random.uniform(
    (2, 56, 56),
    minval=0.0,
    maxval=2.0 * np.pi
)

field = tf.complex(
    amplitude * tf.cos(phase),
    amplitude * tf.sin(phase)
)

# 测试配置
test_configs = {

    "relu": {
        "threshold": 0.2
    },

    "saturable": {
        "saturation_intensity": 1.0
    },

    "vo2": {
        "wavelength": 633e-9,
        "thickness": 100e-9,
        "n_ins": 3.0,
        "k_ins": 0.5,
        "n_met": 2.0,
        "k_met": 2.0,
        "n_background": 1.0,
        "threshold": 0.5,
        "transition_width": 0.1
    }
}


for activation, params in test_configs.items():

    layer = NonlinearActivation(
        activation=activation,
        params=params
    )

    with tf.GradientTape() as tape:

        tape.watch(field)

        output = layer(field)

        loss = tf.reduce_mean(
            tf.abs(output) ** 2
        )

    gradients = tape.gradient(loss, field)

    print("\n==========", activation, "==========")

    print("输入类型:", field.dtype)
    print("输出类型:", output.dtype)

    print("输出最大振幅:",
          tf.reduce_max(tf.abs(output)).numpy())

    print("输出最小振幅:",
          tf.reduce_min(tf.abs(output)).numpy())

    print("输出是否包含 NaN:",
          tf.reduce_any(tf.math.is_nan(
              tf.math.real(output)
          )).numpy())

    print("梯度是否存在:", gradients is not None)

    if gradients is not None:

        print("梯度是否全部有限:",
              tf.reduce_all(
                  tf.math.is_finite(
                      tf.math.real(gradients)
                  )
                  &
                  tf.math.is_finite(
                      tf.math.imag(gradients)
                  )
              ).numpy())


def check_phase_preservation(activation, params):
    """
    检查 ReLU / Saturable 是否只改变振幅、不改变相位。
    """

    # 构造具有不同振幅和相位的复数光场
    amplitude = tf.constant(
        [[1.0, 0.8, 0.6],
         [0.9, 0.7, 0.5]],
        dtype=tf.float32
    )

    phase = tf.constant(
        [[0.2, 0.5, 1.0],
         [1.5, 2.0, 2.5]],
        dtype=tf.float32
    )

    field = tf.complex(
        amplitude * tf.cos(phase),
        amplitude * tf.sin(phase)
    )

    # 输入非线性层
    layer = NonlinearActivation(
        activation=activation,
        params=params,
        name=f"test_{activation}"
    )

    output = layer(field)

    # 计算输入和输出的相位差
    phase_difference = tf.math.angle(
        output * tf.math.conj(field)
    )

    # 排除输出振幅为零的像素
    output_amplitude = tf.abs(output)
    valid_mask = output_amplitude > 1e-7

    valid_phase_difference = tf.boolean_mask(
        phase_difference,
        valid_mask
    )

    max_phase_error = tf.reduce_max(
        tf.abs(valid_phase_difference)
    )

    print(f"\n[{activation}] 相位保持检查")
    print("有效像素数量：", tf.size(valid_phase_difference).numpy())
    print("最大相位误差：", max_phase_error.numpy(), "rad")

    assert max_phase_error.numpy() < 1e-5, (
        f"{activation} 改变了输入相位！"
    )

    print(f"{activation} 相位保持检查通过！")


def check_vo2_amplitude_phase():

    # 测试输入光场：不同位置具有不同光强
    amplitude = tf.constant(
        [[0.3, 0.5, 0.7],
         [0.8, 0.9, 1.0]],
        dtype=tf.float32
    )

    phase = tf.constant(
        [[0.2, 0.5, 1.0],
         [1.5, 2.0, 2.5]],
        dtype=tf.float32
    )

    field = tf.complex(
        amplitude * tf.cos(phase),
        amplitude * tf.sin(phase)
    )

    # VO2 测试参数
    vo2_params = {
        "wavelength": 750e-9,
        "thickness": 100e-9,

        "n_ins": 3.0,
        "k_ins": 0.5,

        "n_met": 2.0,
        "k_met": 2.0,

        "n_background": 1.0,

        "threshold": 0.5,
        "transition_width": 0.1,

        "phase_offset": 0.0,
    }

    layer = NonlinearActivation(
        activation="vo2",
        params=vo2_params,
        name="test_vo2"
    )

    output = layer(field)

    # 振幅变化
    input_amplitude = tf.abs(field)
    output_amplitude = tf.abs(output)

    amplitude_difference = tf.abs(
        output_amplitude - input_amplitude
    )

    max_amplitude_difference = tf.reduce_max(
        amplitude_difference
    )

    # 相位变化
    phase_difference = tf.math.angle(
        output * tf.math.conj(field)
    )

    max_phase_difference = tf.reduce_max(
        tf.abs(phase_difference)
    )

    print("\n[VO2] 复振幅调制检查")

    print(
        "最大振幅变化：",
        max_amplitude_difference.numpy()
    )

    print(
        "最大相位变化：",
        max_phase_difference.numpy(),
        "rad"
    )

    assert max_amplitude_difference.numpy() > 1e-6, (
        "VO2 没有产生有效的振幅变化！"
    )

    assert max_phase_difference.numpy() > 1e-6, (
        "VO2 没有产生有效的相位变化！"
    )

    print("VO2 振幅和相位调制检查通过！")


if __name__ == "__main__":

    # 1. ReLU 相位保持检查
    check_phase_preservation(
        activation="relu",
        params={"threshold": 0.1}
    )

    # 2. Saturable 相位保持检查
    check_phase_preservation(
        activation="saturable",
        params={"saturation_intensity": 1.0}
    )

    # 3. VO2 振幅和相位调制检查
    check_vo2_amplitude_phase()