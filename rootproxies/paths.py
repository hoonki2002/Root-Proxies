"""Locations of data, work files and the external R-DSProbe code, taken from environment variables.

RP_WORK         work root: displacements/ (trained models), banks/ (probe training sets), probes/ (probe states), logs/   [./work]
RP_DATA         data root; must contain cifar100/ (a Hugging Face `datasets` save_to_disk copy of CIFAR-100)       [./data]
RDSPROBE_DIR    checkout of the official R-DSProbe implementation with patches/rdsprobe_modelj_data.patch applied.
                Model-J layer data are expected in $RDSPROBE_DIR/data/<TREE>/<split>, root checkpoints in $RDSPROBE_DIR/references.
MJ_DATA_RESNET  Model-J data root for the ResNet tree (layer 98), if it is kept apart from the other trees  [$RDSPROBE_DIR/data]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TREES = ("SupViT", "MAE", "DINO", "ResNet")
LAYER = {"SupViT": 53, "MAE": 65, "DINO": 47, "ResNet": 98}  # probed layer, in the indexing of the official R-DSProbe code
ROOT_FILE = {"SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "DINO": "DINO.bin", "ResNet": "ResNet.bin"}


def work() -> Path:
    return Path(os.environ.get("RP_WORK", "work")).resolve()


def data() -> Path:
    return Path(os.environ.get("RP_DATA", "data")).resolve()


def rdsprobe_dir() -> Path:
    d = os.environ.get("RDSPROBE_DIR")
    if not d:
        raise SystemExit("Set RDSPROBE_DIR to a checkout of the official R-DSProbe code (with patches/rdsprobe_modelj_data.patch applied).")
    return Path(d).resolve()


def use_rdsprobe() -> Path:
    """Make the `dsprobe` package of the R-DSProbe checkout importable and return the checkout path."""
    d = rdsprobe_dir()
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    return d


def modelj_data(tree: str) -> Path:
    """Root of the Model-J layer data (HF cache layout <root>/<TREE>/<split>/models--...)."""
    if tree == "ResNet" and os.environ.get("MJ_DATA_RESNET"):
        return Path(os.environ["MJ_DATA_RESNET"]).resolve()
    return rdsprobe_dir() / "data"


def root_checkpoint(tree: str) -> Path:
    return rdsprobe_dir() / "references" / ROOT_FILE[tree]


def displacements() -> Path:
    return work() / "displacements"


def banks() -> Path:
    return work() / "banks"


def probes() -> Path:
    return work() / "probes"
