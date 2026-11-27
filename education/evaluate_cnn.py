"""Final test evaluation for the trained educational jersey classifier."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from train_cnn_step_by_step import JerseyDataset, SmallCNN, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/education_cnn/best.pt"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = SmallCNN(config["filters"], config["dropout"], config["activation"])
    model.load_state_dict(checkpoint["state_dict"])
    data = JerseyDataset(args.data, "test", config["image_size"])
    metrics = evaluate(model, DataLoader(data, batch_size=config["batch_size"]), nn.CrossEntropyLoss(), "cpu")
    result = {"test_samples": len(data), "source_group": "B1606b0e6_1-26-", "metrics": metrics,
              "note": "Same small dataset, independent source clip; does not establish cross-match accuracy"}
    args.checkpoint.with_name("test_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
