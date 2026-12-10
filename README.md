# Plant Disease Detection with ResTS and EfficientNet-B0

This project compares two deep learning architectures for classifying plant diseases from leaf images:

- **ResTS** (Residual Teacher-Student): an interpretable architecture with a teacher encoder, a decoder and a student encoder.
- **EfficientNet-B0**: a compact convolutional network.

Both are evaluated on the 38 classes of the PlantVillage dataset, and Grad-CAM is used to see which image regions drive each model's prediction.

This was a group project for the MBA in Data Science & Advanced Analytics at Faculdade Impacta (November 2024). The code, training and analysis in this repository were done by Luigi Lago.

## Results (November 2024 run)

The dataset has 54,305 PlantVillage images in 38 classes, split 70/15/15 within each class: 37,997 for training, 8,129 for validation and 8,179 for testing. Both models were trained for 15 epochs with SGD (learning rate 1e-4, momentum 0.9), batch size 8 and the same data augmentation, on one GPU with TensorFlow 2.4.1.

| Model | Test accuracy | Test F1 (weighted) | Parameters | Test-set inference | Training time per epoch |
|---|---|---|---|---|---|
| ResTS, teacher head | 96.4% | 0.964 | 153.4 M (whole ResTS) | 127.5 s (both heads, one pass) | 1,630-1,846 s |
| ResTS, student head | 96.2% | 0.962 | (same model) | (same pass) | (same run) |
| EfficientNet-B0 | 95.5% | 0.956 | 20.1 M | 29.4 s | 349-401 s |

EfficientNet-B0 is 0.9 percentage points less accurate than the ResTS teacher. In exchange, it has 7.6 times fewer parameters and runs inference 4.3 times faster.

### How to read these numbers

- **The 0.9-point gap was not tested statistically.** The 2024 run did not save the test predictions. `scripts/evaluate.py` now computes McNemar's exact test and a paired bootstrap interval.
- **Weighted F1 hides the small classes.** Class sizes range from 152 images (potato, healthy) to 5,507 (orange, citrus greening). `scripts/evaluate.py` also reports macro F1, per-class metrics and confusion matrices.
- **The training-time comparison favours EfficientNet.** ResTS was compiled with `run_eagerly=True`, which slows training. The inference times are single runs with no warm-up.
- **The images are lab photos on plain backgrounds.** Accuracy on field photos would be lower and was not measured.
- **The 2024 split cannot be rebuilt.** It was shuffled without a seed. Images were split one by one, not by plant or leaf.

## Grad-CAM: what changed

The three 2024 images now sit in `images/original_2024/`. Only the teacher map is valid:

| Image | Status |
|---|---|
| `gradcam_resTS_teacher.png` | Valid. Grad-CAM on the teacher's last Xception block. |
| `gradcam_resTS_student.png` | Not the student's attention. It used a layer of the teacher's encoder; the student classifies the teacher's mask with its own nested Xception. |
| `gradcam_efficientnet.png` | Invalid. EfficientNet-B0 received Xception preprocessing (pixels in [-1, 1]) instead of raw 0-255 pixels. The saved overlay was also drawn on the preprocessed array, which is why it looks washed out. |

`plant_disease/gradcam.py` fixes both problems:

- `gradcam()` handles layers in the model's own graph (the teacher and EfficientNet-B0).
- `gradcam_nested()` handles the student. It splits the forward pass into three stages: image to mask, mask through the student's nested Xception, then the student's head. The tests check that this staged pass reproduces the model's own student output.
- Each model gets its own preprocessing.

`scripts/gradcam_grid.py` draws the three maps side by side for a seeded sample of test images, replacing the single-image figures.

## Repository structure

```bash
├── notebooks/                 # original 2024 notebooks, kept with their outputs
│   ├── data_separation.ipynb
│   ├── EfficienetB0_training.ipynb
│   ├── ResTS_training.ipynb
│   ├── model_comparison.ipynb
│   └── Grad_cam.ipynb
├── plant_disease/             # tested helpers added in 2026
│   ├── split.py               # seeded, stratified split with a manifest
│   ├── evaluation.py          # macro/weighted F1, per-class report, McNemar, paired bootstrap
│   ├── timing.py              # inference timing with warm-up and repeats
│   └── gradcam.py             # Grad-CAM with the right preprocessing and the student's own layer
├── scripts/
│   ├── split_data.py
│   ├── evaluate.py
│   └── gradcam_grid.py
├── tests/                     # pytest; Grad-CAM tests use tiny models with the ResTS structure
├── images/original_2024/      # Grad-CAM images of the 2024 run (see the table above)
├── Classes.py                 # index -> class name
└── requirements.txt
```

Data (`data/`) and trained weights (`models/`) are not versioned.

## Reproducing

1. **Get the data.** Put the PlantVillage colour images in `data/raw/<class>/`.
2. **Split it.** Run `python scripts/split_data.py --seed 42`. This writes `data/{train,val,test}` and `results/split_manifest.csv`.
3. **Train.** Run `notebooks/EfficienetB0_training.ipynb` and `notebooks/ResTS_training.ipynb`. Note that the 2024 ResTS notebook saves to `data/models/ResTS_trained_model.h5`, while the comparison notebook loads `models/ResTS_trained_model`. Save the model where you will load it from.
4. **Evaluate.** Run `python scripts/evaluate.py --rests <path> --efficientnet <path>`. It writes these files to `results/`:
   - `metrics.json`
   - per-class CSVs
   - confusion matrices
   - every test prediction
5. **Explain.** Run `python scripts/gradcam_grid.py --rests <path> --efficientnet <path>`.
6. **Test.** Run `python -m pytest -q`.

The code was tested with TensorFlow 2.22 (Keras 3) on CPU. The 2024 run used TensorFlow 2.4.1 (see `requirements.txt`).

## References

- Shah, D. et al. (2022). ResTS: Residual Deep interpretable architecture for plant disease detection. *Information Processing in Agriculture*. https://doi.org/10.1016/j.inpa.2021.06.001
- Tan, M., Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. https://doi.org/10.48550/arXiv.1905.11946
- Hughes, D. P., Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. https://doi.org/10.48550/arXiv.1511.08060
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*. https://doi.org/10.1109/ICCV.2017.74
