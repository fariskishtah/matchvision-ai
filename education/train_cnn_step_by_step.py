"""Lecture-aligned jersey crop CNN. Requires REAL labeled train/A, train/B, val/A, val/B images."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import yaml


class JerseyDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int):
        self.samples = [(p, team) for team, label in [("A", 0), ("B", 1)]
                        for p in sorted((root / split / team).glob("*"))
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        self.image_size = image_size
        if not self.samples:
            raise ValueError(f"No labeled images in {root / split}; use real jersey crops")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, team = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB").resize((self.image_size, self.image_size))
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1))
        return tensor, torch.tensor(0 if team == "A" else 1, dtype=torch.long)


class SmallCNN(nn.Module):
    def __init__(self, filters: int = 16, dropout: float = 0.25, activation: str = "relu"):
        super().__init__()
        act = nn.ReLU if activation == "relu" else nn.Tanh
        self.features = nn.Sequential(
            nn.Conv2d(3, filters, 3, padding=1), act(), nn.MaxPool2d(2),
            nn.Conv2d(filters, filters * 2, 3, padding=1), act(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(filters * 2 * 4 * 4, 2))

    def forward(self, images):
        return self.classifier(self.features(images))  # raw logits for CrossEntropyLoss


def evaluate(model, loader, criterion, device):
    model.eval()  # disables dropout
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return {"loss": loss_sum / total, "accuracy": correct / total}


def train(data_root: Path, config_path: Path, output: Path):
    config = yaml.safe_load(config_path.read_text())["education"]
    torch.manual_seed(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    train_data = JerseyDataset(data_root, "train", config["image_size"])
    val_data = JerseyDataset(data_root, "val", config["image_size"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=config["batch_size"], shuffle=False)
    model = SmallCNN(config["filters"], config["dropout"], config["activation"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_type = torch.optim.Adam if config["optimizer"] == "adam" else torch.optim.SGD
    optimizer = optimizer_type(model.parameters(), lr=config["learning_rate"])
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss, total_correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)  # 1. batch on device
            optimizer.zero_grad()                                # 2. clear old gradients
            logits = model(images)                               # 3. forward pass
            loss = criterion(logits, labels)                     # 4. cross entropy
            loss.backward()                                      # 5. backpropagation
            optimizer.step()                                     # 6. update weights
            total_loss += loss.item() * len(labels)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
        train_metrics = {"loss": total_loss / total, "accuracy": total_correct / total}
        val_metrics = evaluate(model, val_loader, criterion, device)
        record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(record)
        print(json.dumps(record))
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch}, output / "best.pt")
    (output / "history.json").write_text(json.dumps(history, indent=2))
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/student_config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("models/education_cnn"))
    args = parser.parse_args()
    train(args.data, args.config, args.output)

