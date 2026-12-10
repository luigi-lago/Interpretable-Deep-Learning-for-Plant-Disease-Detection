"""Reproducible train/val/test split of the PlantVillage class folders.

The original notebook (data_separation.ipynb) shuffled with `random.shuffle` and no
seed, so the November 2024 split cannot be rebuilt. This version sorts the file
list, shuffles with a seeded generator and writes a manifest (file, class, split),
so any later run can check exactly which images were used for testing.
"""
import csv
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def plan_split(files: List[str], train_ratio: float = 0.70, val_ratio: float = 0.15,
               seed: int = 42) -> Dict[str, List[str]]:
    """Assign each file to train, val or test for one class, deterministically."""
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("ratios must satisfy 0 < train, 0 <= val and train + val < 1")
    files = sorted(files)
    random.Random(seed).shuffle(files)
    n_train = int(len(files) * train_ratio)
    n_val = int(len(files) * val_ratio)
    return {"train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:]}


def split_dataset(source_dir: str, output_dir: str, train_ratio: float = 0.70,
                  val_ratio: float = 0.15, seed: int = 42,
                  manifest_path: Optional[str] = None, copy: bool = True) -> List[Tuple[str, str, str]]:
    """Split every class folder of `source_dir` into output_dir/{train,val,test}/<class>.

    Each class is split separately (stratified). The seed of each class is derived from
    `seed` and the class name, so adding a class does not change the others.
    Returns the manifest rows (relative path, class, split).
    """
    rows = []
    for class_name in sorted(os.listdir(source_dir)):
        class_path = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        files = [f for f in os.listdir(class_path) if f.lower().endswith(IMAGE_EXTENSIONS)]
        class_seed = (seed * 1_000_003 + sum(map(ord, class_name))) % (2 ** 32)
        plan = plan_split(files, train_ratio, val_ratio, class_seed)
        for split_name, split_files in plan.items():
            dst_dir = os.path.join(output_dir, split_name, class_name)
            os.makedirs(dst_dir, exist_ok=True)
            for f in split_files:
                if copy:
                    shutil.copy2(os.path.join(class_path, f), os.path.join(dst_dir, f))
                rows.append((os.path.join(class_name, f), class_name, split_name))

    if manifest_path:
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
        with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "class", "split"])
            writer.writerows(rows)
    return rows
