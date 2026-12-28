"""Use the bundled data when present, otherwise use the workspace dataset."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
if not DATA_ROOT.is_dir():
    DATA_ROOT = PROJECT_ROOT.parent / "data"
