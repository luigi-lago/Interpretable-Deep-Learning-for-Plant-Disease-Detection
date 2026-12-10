import csv
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plant_disease.evaluation import (mcnemar_exact, paired_bootstrap_accuracy_diff,  # noqa: E402
                                      per_class_report, summary_metrics)
from plant_disease.split import plan_split, split_dataset  # noqa: E402
from plant_disease.timing import time_inference  # noqa: E402


def test_macro_f1_exposes_small_class():
    # 95 images of class 0 all right, 5 of class 1 all wrong
    y_true = np.array([0] * 95 + [1] * 5)
    y_pred = np.zeros(100, dtype=int)
    m = summary_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.95)
    assert m["f1_weighted"] > 0.9
    assert m["f1_macro"] < 0.5          # the small class is invisible in weighted F1


def test_per_class_report_has_all_classes():
    rep = per_class_report([0, 1, 2, 2], [0, 1, 2, 1], class_names=["a", "b", "c"])
    assert set(["a", "b", "c", "macro avg"]) <= set(rep)


def test_mcnemar_known_values():
    y = np.zeros(20, dtype=int)
    a = np.zeros(20, dtype=int)              # A always right
    b = np.zeros(20, dtype=int); b[:6] = 1   # B wrong on 6
    r = mcnemar_exact(y, a, b)
    assert (r["a_right_b_wrong"], r["a_wrong_b_right"]) == (6, 0)
    assert r["p_value"] == pytest.approx(2 / 2 ** 6)   # two-sided exact binomial, k = 0, n = 6
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0


def test_bootstrap_ci_contains_difference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 2000)
    a = np.where(rng.random(2000) < 0.9, y, (y + 1) % 3)
    b = np.where(rng.random(2000) < 0.8, y, (y + 1) % 3)
    r = paired_bootstrap_accuracy_diff(y, a, b, n_boot=500)
    assert r["ci_low"] < r["diff"] < r["ci_high"]
    assert r["ci_low"] > 0


def test_plan_split_is_reproducible_and_disjoint():
    files = [f"img_{i}.jpg" for i in range(100)]
    p1, p2 = plan_split(files, seed=7), plan_split(list(reversed(files)), seed=7)
    assert p1 == p2                                    # order of listing does not matter
    assert [len(p1[k]) for k in ("train", "val", "test")] == [70, 15, 15]
    assert set(p1["train"]).isdisjoint(p1["test"])
    assert plan_split(files, seed=8) != p1


def test_split_dataset_writes_manifest(tmp_path):
    src = tmp_path / "raw"
    for cls, n in (("A", 20), ("B", 7)):
        (src / cls).mkdir(parents=True)
        for i in range(n):
            (src / cls / f"{cls}_{i}.JPG").write_bytes(b"x")
    manifest = tmp_path / "results" / "split_manifest.csv"
    rows = split_dataset(str(src), str(tmp_path / "data"), seed=42, manifest_path=str(manifest))
    assert len(rows) == 27
    with open(manifest) as fh:
        assert len(list(csv.DictReader(fh))) == 27
    assert len(os.listdir(tmp_path / "data" / "test" / "A")) == 20 - 14 - 3
    again = split_dataset(str(src), str(tmp_path / "data2"), seed=42, copy=False)
    assert again == rows


def test_timing_reports_per_image():
    r = time_inference(lambda: sum(range(1000)), n_images=10, warmup=1, repeats=3)
    assert r["repeats"] == 3 and r["ms_per_image"] >= 0
