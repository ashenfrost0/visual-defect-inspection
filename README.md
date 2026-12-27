# Visual Defect Inspection

Train a compact PyTorch CNN that classifies grayscale surfaces as clean, scratched, pitted, or contaminated. The repository includes a deterministic image generator, CPU training, held-out evaluation, and single-image prediction.

```sh
python -m pip install -r requirements.txt
python inspection.py train --out artifacts/run
python inspection.py sample --label scratch --out artifacts/sample.png
python inspection.py predict --image artifacts/sample.png --weights artifacts/run/weights.pt
python -m unittest -v
```

The generator varies texture, lighting, defect position, orientation, and size. Training, validation, and testing use independent seeded image streams. The checkpoint is selected by validation macro F1, and the test set supplies per-class scores and a confusion matrix. In the matrix, rows are true classes and columns are predicted classes.

Use the synthetic classifier to exercise the training and inference pipeline. A production inspection system needs representative labeled photos, part-level and acquisition-session splits, calibration under lighting and camera shifts, and acceptable false-reject and missed-defect rates. Model scores on simulated textures do not establish those rates.
