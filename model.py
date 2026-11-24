# model.py

import tensorflow as tf

from configs import (
    GRID_SIZE,
    NUM_DIFFRACTION_LAYERS,
    PIXEL_PITCH,
    WAVELENGTH,
    LAYER_DISTANCE,
    DETECTOR_DISTANCE,
    USE_NONLINEAR,
    NONLINEAR_CONFIG,
)

from layers import (
    AngularSpectrumPropagation,
    NonlinearActivation,
    DiffractionLayer,
    Detector,
)


def build_d2nn():

    inputs = tf.keras.Input(
        shape=(GRID_SIZE, GRID_SIZE),
        dtype=tf.complex64,
        name="input_field"
    )

    x = inputs

    for i in range(NUM_DIFFRACTION_LAYERS):

        # 衍射层
        x = DiffractionLayer(
            GRID_SIZE,
            PIXEL_PITCH,
            WAVELENGTH,
            LAYER_DISTANCE,
            name=f"diffraction_layer_{i + 1}"
        )(x)

        # 相邻衍射层之间添加非线性层
        if USE_NONLINEAR and i < NUM_DIFFRACTION_LAYERS - 1:

            config = NONLINEAR_CONFIG[i % len(NONLINEAR_CONFIG)]

            x = NonlinearActivation(
                activation=config["activation"],
                params=config["params"],
                name=f"nonlinear_layer_{i + 1}"
            )(x)

    # 传播至探测器
    x = AngularSpectrumPropagation(
        GRID_SIZE,
        PIXEL_PITCH,
        WAVELENGTH,
        DETECTOR_DISTANCE,
        name="propagation_to_detector"
    )(x)

    outputs = Detector(
        GRID_SIZE,
        name="detector"
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="D2NN_with_nonlinear"
    )