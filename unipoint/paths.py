"""Default locations for optional, locally supplied body assets."""
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT
HPC_ROOT = Path(os.environ.get("UNIPOINT_HPC_ROOT", PROJECT_ROOT / "external")).expanduser().resolve()
SSHMR_ROOT = HPC_ROOT / "SS-HMR"
M4HUMAN_ROOT = HPC_ROOT / "M4Human-main"
MMDATASET_ROOT = HPC_ROOT / "mmDataset"
DEFAULT_PYTHON = Path(sys.executable)
PYTHON = Path(os.environ.get("UNIPOINT_PYTHON", str(DEFAULT_PYTHON))).expanduser().resolve()
