"""Evaluate ResTS (teacher and student heads) and EfficientNet-B0 on the test set.

Replaces the comparison in notebooks/model_comparison.ipynb with a fuller one:
accuracy, macro and weighted F1, per-class metrics, confusion matrices, McNemar's
exact test and a paired bootstrap CI for each pair of models, inference timing with
warm-up and repeats, parameter counts, and a CSV with every test prediction.

Usage (from the repository root):
    python scripts/evaluate.py --test-dir data/test \
        --rests models/ResTS_trained_model --efficientnet models/EfficientNetB0_trained_model.h5
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tensorflow as tf  # noqa: E402

from plant_disease.evaluation import (confusion, mcnemar_exact,  # noqa: E402
                                      paired_bootstrap_accuracy_diff, per_class_report,
                                      summary_metrics)
from plant_disease.gradcam import PREPROCESSORS  # noqa: E402
from plant_disease.timing import time_inference  # noqa: E402


def make_generator(test_dir, family, batch_size, size):
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(preprocessing_function=PREPROCESSORS[family])
    return datagen.flow_from_directory(test_dir, target_size=size, batch_size=batch_size,
                                       class_mode="categorical", shuffle=False)


def save_confusion_png(cm, class_names, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    short = [c.replace("___", ": ").replace("_", " ")[:32] for c in class_names]
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticklabels(short, fontsize=6)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Share of the true class (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", default="data/test")
    ap.add_argument("--rests", default="models/ResTS_trained_model")
    ap.add_argument("--efficientnet", default="models/EfficientNetB0_trained_model.h5")
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--timing-repeats", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    size = (args.image_size, args.image_size)

    resTS = tf.keras.models.load_model(args.rests, compile=False)
    eff = tf.keras.models.load_model(args.efficientnet, compile=False)
    gen_x = make_generator(args.test_dir, "xception", args.batch_size, size)
    gen_e = make_generator(args.test_dir, "efficientnet", args.batch_size, size)
    assert gen_x.filenames == gen_e.filenames, "both generators must see the images in the same order"

    class_names = [c for c, _ in sorted(gen_x.class_indices.items(), key=lambda kv: kv[1])]
    y_true = gen_x.classes
    n = len(y_true)

    pred_resTS = resTS.predict(gen_x, steps=len(gen_x), verbose=0)
    preds = {"ResTeacher": np.argmax(pred_resTS[0], axis=1),
             "ResStudent": np.argmax(pred_resTS[1], axis=1),
             "EfficientNetB0": np.argmax(eff.predict(gen_e, steps=len(gen_e), verbose=0), axis=1)}

    results = {"n_test_images": int(n), "n_classes": len(class_names), "models": {}, "pairs": {}}
    params = {"ResTeacher": resTS.count_params(), "ResStudent": resTS.count_params(),
              "EfficientNetB0": eff.count_params()}
    for name, p in preds.items():
        results["models"][name] = {**summary_metrics(y_true, p), "parameters": int(params[name])}
        rep = per_class_report(y_true, p, class_names)
        with open(os.path.join(args.out, f"per_class_{name}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["class", "precision", "recall", "f1", "support"])
            for c in class_names:
                r = rep[c]
                w.writerow([c, round(r["precision"], 4), round(r["recall"], 4), round(r["f1-score"], 4),
                            int(r["support"])])
        save_confusion_png(confusion(y_true, p, len(class_names)), class_names,
                           f"{name}: confusion matrix on the test set (n = {n})",
                           os.path.join(args.out, f"confusion_{name}.png"))

    for a, b in (("ResTeacher", "EfficientNetB0"), ("ResStudent", "EfficientNetB0"),
                 ("ResTeacher", "ResStudent")):
        results["pairs"][f"{a} vs {b}"] = {
            "mcnemar": mcnemar_exact(y_true, preds[a], preds[b]),
            "accuracy_diff_bootstrap": paired_bootstrap_accuracy_diff(y_true, preds[a], preds[b],
                                                                      n_boot=args.n_boot),
        }

    results["timing"] = {
        "ResTS (both heads, one pass)": time_inference(
            lambda: resTS.predict(gen_x, steps=len(gen_x), verbose=0), n, repeats=args.timing_repeats),
        "EfficientNetB0": time_inference(
            lambda: eff.predict(gen_e, steps=len(gen_e), verbose=0), n, repeats=args.timing_repeats),
        "device": [d.name for d in tf.config.list_physical_devices()],
    }

    with open(os.path.join(args.out, "test_predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "true", *preds])
        for i, f in enumerate(gen_x.filenames):
            w.writerow([f, class_names[y_true[i]], *(class_names[preds[m][i]] for m in preds)])

    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    for name, m in results["models"].items():
        print(f"{name:15s} acc {m['accuracy']:.4f}  macro-F1 {m['f1_macro']:.4f}  "
              f"weighted-F1 {m['f1_weighted']:.4f}")
    for pair, r in results["pairs"].items():
        d = r["accuracy_diff_bootstrap"]
        print(f"{pair:32s} diff {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  "
              f"McNemar p = {r['mcnemar']['p_value']:.3g}")
    print(f"Results written to {args.out}/")


if __name__ == "__main__":
    main()
