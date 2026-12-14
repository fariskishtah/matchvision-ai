"""Thin wrapper over the production grass edge (matchvision.product.analysis)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from matchvision.product.analysis import GRASS_COLUMNS as COLUMNS, grass_top, above_grass as _above


def above_grass(x, y, top, W, H):
    return _above({"x": x, "y": y}, top, W, H)
