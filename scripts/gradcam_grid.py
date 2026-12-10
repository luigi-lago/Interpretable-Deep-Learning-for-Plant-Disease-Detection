"""Grad-CAM grid for ResTS teacher, ResTS student and EfficientNet-B0.

Picks a seeded sample of test images (by default one per class for the first 6 classes
found) and draws, for each, the image and the three heat maps with each model's own
preprocessing. Replaces the single-image figures of notebooks/Grad_cam.ipynb.

Usage (from the repository root):
    python scripts/gradcam_grid.py --test-dir data/test --n-classes 6 --out images/gradcam_grid.png
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tensorflow as tf  # noqa: E402

from plant_disease.gradcam import gradcam, gradcam_nested, load_image, overlay, preprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", default="data/test")
    ap.add_argument("--rests", default="models/ResTS_trained_model")
    ap.add_argument("--efficientnet", default="models/EfficientNetB0_trained_model.h5")
    ap.add_argument("--n-classes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--teacher-layer", default="block14_sepconv2_act")
    ap.add_argument("--student-layer", default="block14_sepconv2_act",
                    help="layer inside the student's nested Xception")
    ap.add_argument("--student-input", default="Mask")
    ap.add_argument("--student-head", default="Flatten2,fc2,out2")
    ap.add_argument("--efficientnet-layer", default="top_conv")
    ap.add_argument("--out", default="images/gradcam_grid.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    resTS = tf.keras.models.load_model(args.rests, compile=False)
    eff = tf.keras.models.load_model(args.efficientnet, compile=False)
    size = (args.image_size, args.image_size)
    rng = random.Random(args.seed)
    all_classes = sorted(c for c in os.listdir(args.test_dir) if os.path.isdir(os.path.join(args.test_dir, c)))
    classes = rng.sample(all_classes, min(args.n_classes, len(all_classes)))
    short = lambda c: c.replace("___", ": ").replace("_", " ")
    head = args.student_head.split(",")

    fig, axes = plt.subplots(len(classes), 4, figsize=(8, 2.1 * len(classes)), squeeze=False)
    for row, cls in zip(axes, classes):
        files = sorted(os.listdir(os.path.join(args.test_dir, cls)))
        img = load_image(os.path.join(args.test_dir, cls, rng.choice(files)), size)
        x_res, x_eff = preprocess(img, "xception"), preprocess(img, "efficientnet")
        maps = [
            ("Teacher", gradcam(resTS, x_res, args.teacher_layer, output_index=0)),
            ("Student", gradcam_nested(resTS, x_res, args.student_input, args.student_layer, head)),
            ("EfficientNet-B0", gradcam(eff, x_eff, args.efficientnet_layer)),
        ]
        row[0].imshow(img.astype("uint8"))
        row[0].set_title("True: " + short(cls)[:30], fontsize=7, loc="left")
        for ax, (name, (cam, idx, prob)) in zip(row[1:], maps):
            ax.imshow(overlay(img, cam))
            ax.set_title(f"{name}: {short(all_classes[idx])[:22]} ({prob:.2f})", fontsize=7, loc="left")
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
