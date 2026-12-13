"""Evaluation tables and plots for the end-to-end notebook.

    python src/evaluate.py                 # update results and per-class reports
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve

from config import CLASSES, OUT_DIR, SPLIT_DIR, resolve_raw_path
from dataset import build_transforms
from models import build_model, gradcam_target_layer

SHORT = ["Calculus", "Caries", "Gingivitis", "Hypodontia", "Ulcer", "Discolor."]


def _finish_figure(fig, inline):
    if inline:
        from io import BytesIO
        from IPython.display import Image as NotebookImage, display

        output = BytesIO()
        fig.savefig(output, format="png", dpi=150, bbox_inches="tight")
        display(NotebookImage(data=output.getvalue()), clear=False)
    plt.close(fig)


def collect():
    rows = [json.loads(p.read_text()) for p in sorted(OUT_DIR.glob("*/results.json"))]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # macro one-vs-rest AUC from saved predictions
    df["test_auc"] = [roc_auc_score(d["y"], d["probs"], multi_class="ovr", average="macro")
                      for d in (np.load(OUT_DIR / n / "test_preds.npz") for n in df.name)]
    # photo-level score: average the probabilities of all test images of one near-duplicate group
    groups = pd.read_csv(SPLIT_DIR / "splits.csv").set_index("path").group
    gacc, gf1 = [], []
    for n in df.name:
        d = np.load(OUT_DIR / n / "test_preds.npz", allow_pickle=True)
        g = groups.loc[[str(p) for p in d["paths"]]].to_numpy()
        pg = pd.DataFrame(d["probs"]).groupby(g).mean()
        yg = pd.Series(d["y"]).groupby(g).first().loc[pg.index]
        gacc.append(accuracy_score(yg, pg.to_numpy().argmax(1)))
        gf1.append(f1_score(yg, pg.to_numpy().argmax(1), average="macro"))
    df["test_group_acc"], df["test_group_macro_f1"] = gacc, gf1
    df = df.sort_values("test_macro_f1", ascending=False)
    df.to_csv(OUT_DIR / "results_table.csv", index=False)
    cols = ["name", "model", "split", "pretrained", "augment", "params_m", "epochs_run",
            "best_val_macro_f1", "test_acc", "test_macro_f1", "test_auc", "test_group_acc",
            "test_group_macro_f1", "ms_per_image"]
    (OUT_DIR / "results_table.md").write_text(df[cols].to_markdown(index=False, floatfmt=".4f"))
    print(df[cols].to_string(index=False))
    return df


def seed_table(df):
    """mean +- std over seeds for configurations that were repeated (name, name_s1, name_s2, ...)."""
    base = df.name.str.replace(r"_s\d+$", "", regex=True)
    rep = base[df.name.str.contains(r"_s\d+$")].unique()
    if len(rep) == 0:
        return
    t = df[base.isin(rep)].assign(config=base).groupby("config")[["test_acc", "test_macro_f1", "test_auc", "test_group_acc"]] \
        .agg(["mean", "std", "count"])
    t.to_csv(OUT_DIR / "seed_table.csv")
    print(t.round(4))


def write_classification_report(name):
    d = np.load(OUT_DIR / name / "test_preds.npz", allow_pickle=True)
    probs, y = d["probs"], d["y"]
    pred = probs.argmax(1)
    rep = classification_report(y, pred, target_names=CLASSES, digits=4, output_dict=True)
    (OUT_DIR / name / "classification_report.json").write_text(json.dumps(rep, indent=2))
    print(name); print(classification_report(y, pred, target_names=CLASSES, digits=4))
    return d, pred


def plot_run(name, inline=False):
    d, pred = write_classification_report(name)
    probs, y = d["probs"], d["y"]

    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SHORT, yticklabels=SHORT, ax=ax[0], cbar=False)
    ax[0].set(xlabel="Predicted", ylabel="True", title="Confusion matrix (counts)")
    sns.heatmap(cm / cm.sum(1, keepdims=True), annot=True, fmt=".2f", cmap="Blues",
                xticklabels=SHORT, yticklabels=SHORT, ax=ax[1], cbar=False, vmin=0, vmax=1)
    ax[1].set(xlabel="Predicted", ylabel="True", title="Row-normalised (recall)")
    fig.tight_layout(); _finish_figure(fig, inline)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for c in range(len(CLASSES)):
        fpr, tpr, _ = roc_curve(y == c, probs[:, c])
        ax.plot(fpr, tpr, label=f"{SHORT[c]} (AUC={roc_auc_score(y == c, probs[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC one-vs-rest: {name}")
    ax.legend(fontsize=8); fig.tight_layout(); _finish_figure(fig, inline)


def plot_curves(names, inline=False):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, n in enumerate(names):
        col = f"C{k}"
        h = pd.DataFrame(json.loads((OUT_DIR / n / "history.json").read_text()))
        ax[0].plot(h.epoch, h.train_loss, color=col, label=f"{n} train")
        ax[0].plot(h.epoch, h.val_loss, "--", color=col, label=f"{n} val")
        ax[1].plot(h.epoch, h.train_acc, color=col, label=n)
        ax[2].plot(h.epoch, h.val_macro_f1, color=col, label=n)
    ax[0].set(title="Loss (solid = train with label smoothing, dashed = val)", xlabel="epoch")
    ax[1].set(title="Train accuracy", xlabel="epoch")
    ax[2].set(title="Validation macro-F1", xlabel="epoch")
    ax[2].legend(fontsize=7)
    fig.tight_layout(); _finish_figure(fig, inline)


def plot_comparison(df, inline=False):
    main = df[(df.split == "group") & df.pretrained & df.augment | (df.model == "simple_cnn") & (df.split == "group")]
    main = main.drop_duplicates("model").sort_values("test_macro_f1")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(main.model, main.test_macro_f1, color="#4C72B0", label="macro-F1")
    ax.scatter(main.test_acc, main.model, color="#DD8452", zorder=3, label="accuracy")
    for i, v in enumerate(main.test_macro_f1):
        ax.text(v - 0.005, i, f"{v:.3f}", va="center", ha="right", color="white", fontsize=9)
    ax.set(xlim=(max(0, main.test_macro_f1.min() - 0.15), 1.0), xlabel="test score",
           title="Model comparison (leakage-free test set)")
    ax.legend(loc="lower right"); fig.tight_layout()
    _finish_figure(fig, inline)


def gradcam(name, n_per_class=2, seed=0, inline=False):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    cfg = json.loads((OUT_DIR / name / "config.json").read_text())
    d = np.load(OUT_DIR / name / "test_preds.npz", allow_pickle=True)
    model = build_model(cfg["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(OUT_DIR / name / "best.pt", map_location="cpu"))
    model.eval()
    reshape = None
    if cfg["model"] == "vit_small":
        def reshape(t, h=14, w=14):
            return t[:, 1:, :].reshape(t.size(0), h, w, t.size(2)).permute(0, 3, 1, 2)
    cam = GradCAM(model=model, target_layers=[gradcam_target_layer(model, cfg["model"])], reshape_transform=reshape)
    tf = build_transforms(cfg["img_size"], train=False)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASSES), 2 * n_per_class, figsize=(3 * 2 * n_per_class, 2.6 * len(CLASSES)))
    for c in range(len(CLASSES)):
        idx = rng.choice(np.where(d["y"] == c)[0], n_per_class, replace=False)
        for k, i in enumerate(idx):
            img = Image.open(resolve_raw_path(str(d["paths"][i]))).convert("RGB").resize((cfg["img_size"],) * 2)
            g = cam(input_tensor=tf(img).unsqueeze(0), targets=None)[0]
            vis = show_cam_on_image(np.asarray(img, dtype=np.float32) / 255, g, use_rgb=True)
            p = d["probs"][i].argmax()
            axes[c, 2 * k].imshow(img); axes[c, 2 * k].set_title(f"true: {SHORT[c]}", fontsize=9)
            axes[c, 2 * k + 1].imshow(vis)
            axes[c, 2 * k + 1].set_title(f"pred: {SHORT[p]} ({d['probs'][i][p]:.2f})", fontsize=9,
                                         color="green" if p == c else "red")
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout(); _finish_figure(fig, inline)


def show_errors(name, k=12, inline=False):
    d = np.load(OUT_DIR / name / "test_preds.npz", allow_pickle=True)
    wrong = np.where(d["probs"].argmax(1) != d["y"])[0]
    wrong = wrong[np.argsort(-d["probs"][wrong].max(1))][:k]
    if len(wrong) == 0:
        return
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    for a, i in zip(axes.ravel(), wrong):
        a.imshow(Image.open(resolve_raw_path(str(d["paths"][i]))).convert("RGB"))
        p = d["probs"][i].argmax()
        a.set_title(f"T:{SHORT[d['y'][i]]} P:{SHORT[p]} ({d['probs'][i][p]:.2f})", fontsize=9)
    fig.suptitle(f"Most confident errors: {name}"); fig.tight_layout()
    _finish_figure(fig, inline)


def run_notebook():
    df = collect()
    if df.empty:
        return df
    main_runs = df[~df.name.str.contains(r"_s\d+$")]
    group_runs = main_runs[main_runs.split == "group"]
    best = group_runs.name.iloc[0]
    plot_comparison(main_runs, inline=True)
    plot_curves([n for n in group_runs.name if "noaug" not in n and "scratch" not in n], inline=True)
    plot_run(best, inline=True)
    show_errors(best, inline=True)
    seed_table(df)
    return df


if __name__ == "__main__":
    df = collect()
    if not df.empty:
        for n in df.name:
            write_classification_report(n)
        seed_table(df)
