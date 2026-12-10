"""Grad-CAM for the ResTS teacher, the ResTS student and EfficientNet-B0.

Two bugs in the original Grad_cam.ipynb are fixed here:

1. EfficientNet-B0 received Xception preprocessing (pixels scaled to [-1, 1]).
   The Keras EfficientNet already rescales raw 0-255 pixels inside the model, so it
   must get the raw image. The saved EfficientNet heat map was computed on the wrong
   input and drawn over the preprocessed array.
2. The "student" map used `block14_sepconv2_act`, a layer of the teacher's encoder.
   The student classifies the teacher's mask with its own Xception, which is a nested
   model inside ResTS. Its Grad-CAM must come from a layer of that nested model.

Grad-CAM: Selvaraju et al., ICCV 2017, https://doi.org/10.1109/ICCV.2017.74
"""
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

# Raw 0-255 RGB in, model-ready array out.
PREPROCESSORS: Dict[str, Callable] = {
    "xception": tf.keras.applications.xception.preprocess_input,          # ResTS (teacher and student)
    "efficientnet": tf.keras.applications.efficientnet.preprocess_input,  # identity: the model rescales
}


def load_image(path: str, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """Load an RGB image as float32 in 0-255, shape (H, W, 3)."""
    img = tf.keras.preprocessing.image.load_img(path, target_size=size)
    return tf.keras.preprocessing.image.img_to_array(img).astype("float32")


def preprocess(image: np.ndarray, family: str) -> np.ndarray:
    """Return a (1, H, W, 3) batch preprocessed for `family` ('xception' or 'efficientnet')."""
    if family not in PREPROCESSORS:
        raise ValueError(f"unknown model family {family!r}; use one of {sorted(PREPROCESSORS)}")
    return PREPROCESSORS[family](np.array(image, dtype="float32", copy=True)[None, ...])


def _cam_from(conv: tf.Tensor, grads: tf.Tensor, out_size: Tuple[int, int]) -> np.ndarray:
    weights = tf.reduce_mean(grads, axis=(1, 2))                     # (1, C)
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = tf.image.resize(cam[..., None], out_size)[..., 0].numpy()
    span = cam.max() - cam.min()
    return (cam - cam.min()) / span if span > 0 else np.zeros_like(cam)


def gradcam(model: tf.keras.Model, x: np.ndarray, layer_name: str, output_index: int = 0,
            class_index: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
    """Grad-CAM for a layer that lives in the model's own graph (teacher, EfficientNet).

    Returns (heat map in [0, 1] at the input size, class index, class probability).
    """
    outputs = model.outputs if isinstance(model.outputs, (list, tuple)) else [model.outputs]
    grad_model = tf.keras.Model(inputs=model.inputs,
                                outputs=[model.get_layer(layer_name).output, outputs[output_index]])
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        idx = int(tf.argmax(preds[0])) if class_index is None else class_index
        score = preds[:, idx]
    grads = tape.gradient(score, conv)
    return _cam_from(conv, grads, x.shape[1:3]), idx, float(preds[0, idx])


def find_nested_model(model: tf.keras.Model) -> tf.keras.Model:
    """Return the single nested Model inside `model` (the ResTS student encoder)."""
    nested = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if len(nested) != 1:
        raise ValueError(f"expected one nested model, found {[l.name for l in nested]}")
    return nested[0]


def gradcam_nested(model: tf.keras.Model, x: np.ndarray, input_layer: str, layer_name: str,
                   head_layers: Sequence[str], nested_name: Optional[str] = None,
                   class_index: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
    """Grad-CAM for a layer inside a nested model (the ResTS student).

    The forward pass is split in three stages, all inside one gradient tape:
    model input -> `input_layer` output (the teacher's mask) -> nested model, returning the
    target layer and the nested output -> `head_layers` applied in order (Flatten2, fc2, out2).
    """
    nested = model.get_layer(nested_name) if nested_name else find_nested_model(model)
    to_nested = tf.keras.Model(inputs=model.inputs, outputs=model.get_layer(input_layer).output)
    inner = tf.keras.Model(inputs=nested.inputs,
                           outputs=[nested.get_layer(layer_name).output, nested.outputs[0]])
    head = [model.get_layer(name) for name in head_layers]
    with tf.GradientTape() as tape:
        conv, h = inner(to_nested(x, training=False), training=False)
        for layer in head:
            h = layer(h)
        idx = int(tf.argmax(h[0])) if class_index is None else class_index
        score = h[:, idx]
    grads = tape.gradient(score, conv)
    return _cam_from(conv, grads, x.shape[1:3]), idx, float(h[0, idx])


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heat map over the raw 0-255 image; returns uint8 RGB."""
    try:
        from matplotlib import colormaps
        jet = colormaps["jet"]
    except ImportError:  # matplotlib < 3.5
        import matplotlib.cm as cm
        jet = cm.get_cmap("jet")
    heat = jet(cam)[..., :3] * 255.0
    blended = (1 - alpha) * np.asarray(image, dtype="float32") + alpha * heat
    return np.clip(blended, 0, 255).astype("uint8")
