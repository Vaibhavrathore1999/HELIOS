"""Local paths for HELIOS. Set these environment variables before a run."""

import os
from pathlib import Path


def _path(name, default):
    return str(Path(os.environ.get(name, default)).expanduser())


DATA_PATH = _path("HELIOS_DATA_ROOT", "data/datasets")
aid_root = _path("HELIOS_AID_ROOT", str(Path(DATA_PATH) / "AID"))
nwpu_root = _path("HELIOS_NWPU_ROOT", str(Path(DATA_PATH) / "NWPU-RESISC45"))
rssdivcs_root = _path("HELIOS_RSSDIVCS_ROOT", str(Path(DATA_PATH) / "RSSDIVCS"))

dino_pretrain_path = _path("HELIOS_DINO_WEIGHTS", "weights/dino_vitbase16_pretrain.pth")
dinov2_pretrain_path = _path("HELIOS_DINOV2_WEIGHTS", "weights/dinov2_vitb14_reg4_pretrain.pth")
exp_root = _path("HELIOS_OUTPUT_ROOT", "outputs")
