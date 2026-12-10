"""Grad-CAM tests on tiny models with the same structure as ResTS and EfficientNet-B0.

The tiny ResTS keeps the parts that matter for Grad-CAM: a teacher encoder in the main
graph, a decoder ending in a layer named 'Mask', a student encoder that is a nested
model applied to the mask, and the head layers Flatten2 -> fc2 -> out2.
"""
import os
import sys

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plant_disease.gradcam import (find_nested_model, gradcam, gradcam_nested,  # noqa: E402
                                   overlay, preprocess)

L = tf.keras.layers
SIZE, N_CLASSES = 32, 4


def tiny_resTS():
    tf.random.set_seed(0)
    inp = L.Input((SIZE, SIZE, 3))
    t = L.Conv2D(8, 3, padding="same", activation="relu", name="teacher_conv")(inp)
    t_pool = L.MaxPooling2D(4)(t)
    t_flat = L.Flatten(name="Flatten1")(t_pool)
    fc1 = L.Dense(16, activation="relu", name="fc1")(t_flat)
    out1 = L.Dense(N_CLASSES, activation="softmax", name="out1")(fc1)
    d = L.Dense(8 * 8 * 4)(L.Dense(16, activation="relu")(out1))
    d = L.UpSampling2D(4)(L.Reshape((8, 8, 4))(d))
    mask = L.Conv2D(3, 1, activation="sigmoid", name="Mask")(d)

    s_in = L.Input((SIZE, SIZE, 3))
    s = L.Conv2D(8, 3, padding="same", activation="relu", name="student_conv")(s_in)
    student = tf.keras.Model(s_in, L.MaxPooling2D(4)(s), name="student_encoder")

    s_flat = L.Flatten(name="Flatten2")(student(mask))
    fc2 = L.Dense(16, activation="relu", name="fc2")(s_flat)
    out2 = L.Dense(N_CLASSES, activation="softmax", name="out2")(fc2)
    return tf.keras.Model(inp, [out1, out2])


def tiny_efficientnet():
    inp = L.Input((SIZE, SIZE, 3))
    x = L.Rescaling(1 / 255.0)(inp)                      # rescaling inside the model, as in Keras EfficientNet
    x = L.Conv2D(8, 3, padding="same", activation="relu", name="top_conv")(x)
    x = L.GlobalAveragePooling2D()(x)
    return tf.keras.Model(inp, L.Dense(N_CLASSES, activation="softmax")(x))


@pytest.fixture(scope="module")
def image():
    rng = np.random.default_rng(0)
    img = np.zeros((SIZE, SIZE, 3), dtype="float32")
    img[8:20, 10:24] = rng.uniform(100, 255, (12, 14, 3))  # a "lesion" on a dark background
    return img


def test_preprocessing_per_family(image):
    xc = preprocess(image, "xception")
    ef = preprocess(image, "efficientnet")
    assert xc.min() >= -1.0 and xc.max() <= 1.0
    np.testing.assert_allclose(ef[0], image)              # EfficientNet gets raw pixels
    with pytest.raises(ValueError):
        preprocess(image, "resnet")


def test_teacher_and_efficientnet_cams(image):
    resTS = tiny_resTS()
    cam, idx, prob = gradcam(resTS, preprocess(image, "xception"), "teacher_conv", output_index=0)
    assert cam.shape == (SIZE, SIZE) and 0.0 <= cam.min() and cam.max() <= 1.0
    assert 0 <= idx < N_CLASSES and 0 < prob <= 1

    eff = tiny_efficientnet()
    cam_e, _, _ = gradcam(eff, preprocess(image, "efficientnet"), "top_conv")
    assert cam_e.shape == (SIZE, SIZE)


def test_student_cam_uses_nested_encoder(image):
    resTS = tiny_resTS()
    assert find_nested_model(resTS).name == "student_encoder"
    x = preprocess(image, "xception")
    cam_s, idx_s, prob_s = gradcam_nested(resTS, x, input_layer="Mask", layer_name="student_conv",
                                          head_layers=["Flatten2", "fc2", "out2"])
    assert cam_s.shape == (SIZE, SIZE)
    # the staged forward pass must reproduce the model's own student output
    full = resTS(x, training=False)[1].numpy()[0]
    assert idx_s == int(np.argmax(full))
    assert prob_s == pytest.approx(float(full[idx_s]), rel=1e-5)


def test_overlay_shape_and_type(image):
    out = overlay(image, np.linspace(0, 1, SIZE * SIZE).reshape(SIZE, SIZE))
    assert out.shape == (SIZE, SIZE, 3) and out.dtype == np.uint8
