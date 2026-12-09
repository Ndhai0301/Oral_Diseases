"""Entry point for the Oral Diseases classification project.

    python main.py prepare            # index, de-duplicate, group and split the data
    python main.py eda                # EDA figures -> reports/figures/
    python main.py train --model convnext_tiny --epochs 15
    python main.py all                # every experiment reported in the report (13 runs)
    python main.py cv                 # group 3-fold cross-validation of the 4 pretrained models (12 runs)
    python main.py evaluate           # results table + figures (+ Grad-CAM for the best run)
    python main.py stats              # bootstrap CIs, ensembles, cross-validation summary
    python main.py demo               # Gradio web demo
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

# Experiments reported in the report: (run name, extra CLI args)
EXPERIMENTS = [
    # main comparison, leakage-free group split
    ("simple_cnn_group", ["--model", "simple_cnn", "--lr", "1e-3", "--epochs", "30", "--patience", "8"]),
    ("resnet50_group", ["--model", "resnet50"]),
    ("efficientnet_b0_group", ["--model", "efficientnet_b0"]),
    ("convnext_tiny_group", ["--model", "convnext_tiny", "--lr", "5e-4"]),
    ("vit_small_group", ["--model", "vit_small", "--lr", "5e-4"]),
    # ablations (EfficientNet-B0)
    ("efficientnet_b0_random", ["--model", "efficientnet_b0", "--split", "random"]),
    ("efficientnet_b0_scratch", ["--model", "efficientnet_b0", "--scratch", "--epochs", "30", "--patience", "8"]),
    ("efficientnet_b0_noaug", ["--model", "efficientnet_b0", "--no_augment"]),
    # seed study for the augmentation ablation (seed 42 = the runs above)
    *[(f"efficientnet_b0_group_s{s}", ["--model", "efficientnet_b0", "--seed", str(s)]) for s in (1, 2)],
    *[(f"efficientnet_b0_noaug_s{s}", ["--model", "efficientnet_b0", "--no_augment", "--seed", str(s)]) for s in (1, 2)],
    # higher input resolution (fine texture: calculus deposits, gingival margin)
    ("convnext_tiny_group_r320", ["--model", "convnext_tiny", "--lr", "5e-4", "--img_size", "320"]),
]

# Group 3-fold cross-validation of the pretrained models (same recipe as the main comparison)
CV_MODELS = [("efficientnet_b0", []), ("resnet50", []),
             ("convnext_tiny", ["--lr", "5e-4"]), ("vit_small", ["--lr", "5e-4"])]
CV_EXPERIMENTS = [(f"{m}_cv{f}", ["--model", m, "--split", f"cv{f}", *a]) for m, a in CV_MODELS for f in range(3)]


def run(script, args):
    cmd = [sys.executable, str(SRC / script), *args]
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    if len(sys.argv) < 2:
        print(__doc__); return
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "prepare":
        run("prepare_data.py", rest)
    elif cmd == "eda":
        run("eda.py", rest)
    elif cmd == "train":
        run("train.py", rest)
    elif cmd in ("all", "cv"):
        out = Path(__file__).resolve().parent / "outputs"
        for name, args in (EXPERIMENTS if cmd == "all" else CV_EXPERIMENTS):
            if (out / name / "results.json").exists() and "--force" not in rest:
                print(f"skip {name} (done)"); continue
            run("train.py", ["--name", name, *args])
    elif cmd == "evaluate":
        run("evaluate.py", rest)
    elif cmd == "stats":
        run("stats.py", rest)
    elif cmd == "demo":
        run("app.py", rest)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
