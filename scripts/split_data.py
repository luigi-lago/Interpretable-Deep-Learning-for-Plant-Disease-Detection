"""Seeded, stratified 70/15/15 split of data/raw into data/{train,val,test}, with a manifest.

Usage (from the repository root):
    python scripts/split_data.py --source data/raw --output data --seed 42
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plant_disease.split import split_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/raw")
    ap.add_argument("--output", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-ratio", type=float, default=0.70)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--manifest", default="results/split_manifest.csv")
    args = ap.parse_args()
    rows = split_dataset(args.source, args.output, args.train_ratio, args.val_ratio,
                         args.seed, manifest_path=args.manifest)
    print(dict(Counter(split for _, _, split in rows)), f"manifest: {args.manifest}")


if __name__ == "__main__":
    main()
