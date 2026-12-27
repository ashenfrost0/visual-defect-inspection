"""Train and run a compact convolutional classifier for synthetic surface defects."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


CLASSES = ("clean", "scratch", "pitting", "contamination")
SIZE = 48
SPLIT_SEEDS = {"train": 11, "validation": 23, "test": 37}


def surface(rng: np.random.Generator, label: int) -> np.ndarray:
    y, x = np.indices((SIZE, SIZE), dtype=np.float32)
    phase, angle = rng.uniform(0, 2 * np.pi, size=2)
    rotation = x * np.cos(angle) + y * np.sin(angle)
    image = 0.58 + rng.uniform(-0.16, 0.14)
    image = image + 0.04 * np.sin(0.36 * rotation + phase) + rng.normal(0, 0.045, x.shape)
    image += rng.uniform(-0.12, 0.12) * (x / SIZE - 0.5)
    cx, cy = rng.uniform(11, SIZE - 11, size=2)
    if label == 1:
        orientation = rng.uniform(0, np.pi)
        along = (x - cx) * np.cos(orientation) + (y - cy) * np.sin(orientation)
        across = -(x - cx) * np.sin(orientation) + (y - cy) * np.cos(orientation)
        image -= rng.uniform(0.20, 0.39) * np.exp(-0.5 * (across / rng.uniform(0.50, 1.15)) ** 2) * (
            np.abs(along) < rng.uniform(9, 20)
        )
    elif label == 2:
        for _ in range(rng.integers(5, 11)):
            px, py = rng.uniform(5, SIZE - 5, size=2)
            radius = rng.uniform(0.8, 2.1)
            image -= rng.uniform(0.24, 0.50) * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * radius**2))
    elif label == 3:
        spread_x, spread_y = rng.uniform(3.5, 8.0, size=2)
        patch = np.exp(-0.5 * (((x - cx) / spread_x) ** 2 + ((y - cy) / spread_y) ** 2))
        image += patch * (rng.uniform(0.18, 0.35) + 0.07 * np.sin(0.8 * x + 0.7 * y))
    return np.clip(image, 0, 1).astype(np.float32)


def make_split(label: str, per_class: int, seed: int) -> TensorDataset:
    if per_class < 1 or seed < 0:
        raise ValueError("sample counts must be positive and the seed must be nonnegative")
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPLIT_SEEDS[label]]))
    classes = np.repeat(np.arange(len(CLASSES)), per_class)
    images = np.stack([surface(rng, item) for item in classes])
    shuffle = rng.permutation(len(classes))
    return TensorDataset(torch.from_numpy(images[shuffle, None]), torch.from_numpy(classes[shuffle]))


class DefectNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Dropout(0.15),
            nn.Linear(48 * 3 * 3, len(CLASSES)),
        )

    def forward(self, images):
        return self.layers(images)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    matrix = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)
    for batch, labels in loader:
        predicted = model(batch).argmax(dim=1)
        indices = labels * len(CLASSES) + predicted
        matrix += torch.bincount(indices, minlength=len(CLASSES) ** 2).reshape(matrix.shape)
    true = matrix.diag().float()
    precision = true / matrix.sum(dim=0).clamp(min=1)
    recall = true / matrix.sum(dim=1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-9)
    return {
        "accuracy": float(true.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "class_order": list(CLASSES),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(CLASSES)
        },
    }


def train(out: Path, samples: int, epochs: int, seed: int, threads: int) -> dict:
    if min(epochs, samples, threads) < 1:
        raise ValueError("epochs, samples per class, and threads must be positive")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    loader = DataLoader(
        make_split("train", samples, seed), batch_size=32, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation = DataLoader(make_split("validation", max(24, samples // 4), seed), batch_size=32)
    testing = DataLoader(make_split("test", max(24, samples // 4), seed), batch_size=32)
    model = DefectNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_fn = nn.CrossEntropyLoss()
    best_score = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        metrics = evaluate(model, validation)
        history.append({"epoch": epoch, "loss": total_loss / len(loader.dataset), "validation_macro_f1": metrics["macro_f1"]})
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_epoch = epoch
            best_parameters = deepcopy(model.state_dict())
    model.load_state_dict(best_parameters)
    report = {
        "seed": seed, "best_epoch": best_epoch, "training_examples": len(loader.dataset),
        "validation_examples": len(validation.dataset), "test_examples": len(testing.dataset),
        "history": history, "held_out_test": evaluate(model, testing),
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_parameters, out / "weights.pt")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


@torch.inference_mode()
def predict(image_path: Path, weights: Path) -> dict:
    model = DefectNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    with Image.open(image_path) as original:
        image = original.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)[None, None]
    probabilities = torch.softmax(model(tensor)[0], dim=0).tolist()
    winner = int(np.argmax(probabilities))
    return {"label": CLASSES[winner], "confidence": probabilities[winner],
            "probabilities": dict(zip(CLASSES, probabilities))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--samples-per-class", type=int, default=192)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--seed", type=int, default=41)
    fit.add_argument("--threads", type=int, default=2)
    sample = commands.add_parser("sample")
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--label", choices=CLASSES, default="scratch")
    sample.add_argument("--seed", type=int, default=240)
    infer = commands.add_parser("predict")
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            report = train(args.out, args.samples_per_class, args.epochs, args.seed, args.threads)
            print(json.dumps(report["held_out_test"], indent=2))
        elif args.command == "sample":
            args.out.parent.mkdir(parents=True, exist_ok=True)
            pixels = surface(np.random.default_rng(args.seed), CLASSES.index(args.label))
            Image.fromarray(np.rint(255 * pixels).astype(np.uint8)).save(args.out)
        else:
            print(json.dumps(predict(args.image, args.weights), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"inspection: {error}\n")


if __name__ == "__main__":
    main()
