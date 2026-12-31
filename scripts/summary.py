"""Count the parameters of the current model without reading data or checkpoints."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nets.mixture import MixtureRAMS


def count(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    model = MixtureRAMS()
    print(f"RamsMoeNet parameters: {count(model):,}")
    print(f"Expert stage including alignment: {count(model.mixture):,}")
    print(f"Local alignment: {count(model.mixture.alignment):,}")
