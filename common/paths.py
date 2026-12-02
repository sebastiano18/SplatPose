"""Locations of shared artifacts on the team Drive (docs/DATA_CONTRACT.md §1)."""
import os
from pathlib import Path

ENV_VAR = "SPLATPOSE_ROOT"

# Objects used throughout the project (decision log, 2026-12-02).
CLASSES = ("02Unicorn", "03Mallard", "07Owl", "16Cat")


def root() -> Path:
    """Root of the shared Drive folder, read from the SPLATPOSE_ROOT variable.

    On Colab, for example: os.environ["SPLATPOSE_ROOT"] = "/content/drive/MyDrive/SplatPose_shared"
    """
    value = os.environ.get(ENV_VAR)
    if not value:
        raise RuntimeError(
            f"{ENV_VAR} is not set. Point it to the shared Drive folder, "
            f"e.g. /content/drive/MyDrive/SplatPose_shared"
        )
    return Path(value)


def mad_dir() -> Path:
    return root() / "data" / "MAD-Sim"


def splat_dir(run: str, cls: str) -> Path:
    return root() / "splats" / run / cls


def splat_ply(run: str, cls: str, iteration: int = 30000) -> Path:
    return splat_dir(run, cls) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"


def run_dir(run: str, cls: str) -> Path:
    return root() / "runs" / run / cls


def synth_dir(dataset: str, cls: str) -> Path:
    return root() / "synthetic" / dataset / cls


def detector_dir(experiment: str) -> Path:
    return root() / "detector" / experiment
