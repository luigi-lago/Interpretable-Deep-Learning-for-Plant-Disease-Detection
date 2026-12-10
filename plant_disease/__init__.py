"""Helpers for the ResTS vs EfficientNet-B0 plant disease study.

Modules:
    split       reproducible train/val/test split with a manifest
    evaluation  metrics, confusion matrix, McNemar test, paired bootstrap
    timing      inference timing with warm-up and repeats
    gradcam     Grad-CAM with the right preprocessing for each model
"""
