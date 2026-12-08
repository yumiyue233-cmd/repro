# 钙钛矿PEA2PbI4可饱和吸收光学响应测试

import tensorflow as tf

from material.PEA2PbI4_saturable_absorption import (
    transmission_from_intensity,
    apply_saturable_absorption,
)


def test_transmission():

    intensities = tf.constant(
        [0.0, 0.1, 0.5, 1.276821, 2.71972, 10.0],
        dtype=tf.float32
    )

    transmission = transmission_from_intensity(
        intensities
    )

    print("\n光强与透射率：")

    for i, t in zip(
        intensities.numpy(),
        transmission.numpy()
    ):
        print(f"I={i:.6f}, T={t:.6f}")

    assert tf.reduce_all(
        transmission >= 0.0
    )

    assert tf.reduce_all(
        transmission <= 1.0
    )


def test_complex_field():

    field = tf.constant(
        [[1.0 + 0.0j, 0.0 + 1.0j],
         [0.5 + 0.5j, 1.0 - 1.0j]],
        dtype=tf.complex64
    )

    output = apply_saturable_absorption(
        optical_field=field,
        intensity_scale_GW_cm2_per_unit=1.0
    )

    input_intensity = tf.abs(field) ** 2
    output_intensity = tf.abs(output) ** 2

    print("\n输入光强：")
    print(input_intensity.numpy())

    print("\n输出光强：")
    print(output_intensity.numpy())

    assert output.dtype == tf.complex64

    assert tf.reduce_all(
        tf.math.is_finite(
            tf.math.real(output)
        )
    )

    assert tf.reduce_all(
        tf.math.is_finite(
            tf.math.imag(output)
        )
    )


if __name__ == "__main__":

    test_transmission()
    test_complex_field()

    print("\n所有基础测试完成。")
