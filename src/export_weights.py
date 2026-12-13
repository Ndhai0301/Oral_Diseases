"""Export trained weights as compact fp16 files for a GitHub release (weights/<run>.pt + weights/<run>.json).

    python src/export_weights.py vit_small_group convnext_tiny_group
The demo (src/app.py) loads weights/<run>.pt (+ .json) when outputs/<run>/ is absent.
"""
import shutil
import sys

import torch

from config import OUT_DIR, ROOT

if __name__ == "__main__":
    out = ROOT / "weights"
    out.mkdir(exist_ok=True)
    for run in sys.argv[1:]:
        state = torch.load(OUT_DIR / run / "best.pt", map_location="cpu")
        half = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
        torch.save(half, out / f"{run}.pt")
        shutil.copy(OUT_DIR / run / "config.json", out / f"{run}.json")   # model name and input size for the demo
        print(run, f"{(out / f'{run}.pt').stat().st_size / 1e6:.1f} MB")
