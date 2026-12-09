"""Exploratory data analysis figures (run after prepare_data.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import CACHE_DIR, CLASSES, FIG_DIR, RAW_DIR, SPLIT_DIR


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLIT_DIR / "splits.csv")
    emb = np.load(CACHE_DIR / "dinov2_emb.npy")

    # 1. images vs. distinct groups per class
    g = df.groupby("label").agg(images=("path", "size"), groups=("group", "nunique")).reindex(CLASSES)
    src = df.pivot_table(index="label", columns="source", values="path", aggfunc="size", fill_value=0).reindex(CLASSES)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    src.plot.bar(stacked=True, ax=ax[0], color={"original": "#4C72B0", "augmented": "#DD8452", "mixed": "#8C8C8C"})
    ax[0].set(title="Images per class by folder type", ylabel="images", xlabel="")
    ax[0].tick_params(axis="x", rotation=25)
    x = np.arange(len(CLASSES))
    ax[1].bar(x - 0.2, g.images, 0.4, label="images")
    ax[1].bar(x + 0.2, g.groups, 0.4, label="distinct groups (≈ unique photos)")
    ax[1].set_xticks(x, CLASSES, rotation=25); ax[1].legend(loc="upper left"); ax[1].set_ylim(0, 3400)
    ax[0].set_ylim(0, 3400); ax[0].legend(loc="upper left"); ax[1].set_title("Images vs. near-duplicate groups")
    for i, (a, b) in enumerate(zip(g.images, g.groups)):
        ax[1].text(i - 0.2, a, str(a), ha="center", va="bottom", fontsize=8)
        ax[1].text(i + 0.2, b, str(b), ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_class_distribution.png", dpi=150); plt.close(fig)

    # 2. sample grid
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(15, 2.4 * len(CLASSES)))
    for r, c in enumerate(CLASSES):
        sub = df[df.label == c]
        for k, p in enumerate(rng.choice(sub.path, 6, replace=False)):
            axes[r, k].imshow(Image.open(RAW_DIR / p).convert("RGB")); axes[r, k].axis("off")
        axes[r, 0].set_title(c, loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_samples.png", dpi=100); plt.close(fig)

    # 3. image sizes
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c in CLASSES:
        s = df[df.label == c]
        ax.scatter(s.width, s.height, s=6, alpha=0.4, label=c)
    ax.set(xlabel="width (px)", ylabel="height (px)", title="Image resolution"); ax.legend(fontsize=8, markerscale=3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_image_sizes.png", dpi=150); plt.close(fig)

    # 4. one group: an original and its augmented copies
    per = df.groupby("group").agg(n=("path", "size"), o=("source", lambda x: (x == "original").sum()))
    big = per[(per.o == 1) & (per.n >= 8)].sort_values("n").index[len(per[(per.o == 1) & (per.n >= 8)]) // 2]
    members = df[df.group == big].sort_values("source", key=lambda s: s != "original").head(8)
    fig, axes = plt.subplots(1, len(members), figsize=(2.4 * len(members), 2.6))
    for a, (_, r) in zip(np.atleast_1d(axes), members.iterrows()):
        a.imshow(Image.open(RAW_DIR / r.path).convert("RGB")); a.axis("off"); a.set_title(r.source, fontsize=9)
    fig.suptitle(f"One near-duplicate group ({r.label}, {r.width}x{r.height}px): original + offline augmented copies")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_duplicate_group.png", dpi=120); plt.close(fig)

    # 5. t-SNE of DINOv2 embeddings (one point per image, coloured by class)
    from sklearn.manifold import TSNE
    xy = TSNE(n_components=2, init="pca", perplexity=40, random_state=0).fit_transform(emb[df.emb_row])
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in CLASSES:
        m = (df.label == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.5, label=c)
    ax.set(title="t-SNE of DINOv2 features (tight clumps = an original + its augmented copies)")
    ax.legend(markerscale=4, fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_tsne.png", dpi=150); plt.close(fig)

    # 6. split composition
    t = df.pivot_table(
        index="label", columns="split_group", values="path", aggfunc="size").reindex(CLASSES)[["train", "val", "test"]]
    t.to_csv(SPLIT_DIR / "split_table.csv")
    print(t)
    print(g)


if __name__ == "__main__":
    main()
