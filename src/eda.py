"""Exploratory data analysis figures (run after prepare_data.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import CACHE_DIR, CLASSES, SPLIT_DIR, resolve_raw_path


def _finish_figure(fig, inline):
    if inline:
        from io import BytesIO
        from IPython.display import Image as NotebookImage, display

        output = BytesIO()
        fig.savefig(output, format="png", dpi=150, bbox_inches="tight")
        display(NotebookImage(data=output.getvalue()), clear=False)
    plt.close(fig)


def _display_image_grid(items, columns):
    from io import BytesIO
    from IPython.display import Image as NotebookImage, display
    from PIL import ImageDraw

    thumb_width, thumb_height = 160, 120
    cell_width, cell_height = 180, 148
    rows = (len(items) + columns - 1) // columns
    grid = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(grid)

    for index, (path, label) in enumerate(items):
        with Image.open(resolve_raw_path(path)) as source:
            thumb = source.convert("RGB")
        thumb.thumbnail((thumb_width, thumb_height))
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        grid.paste(thumb, (x + (cell_width - thumb.width) // 2, y))
        draw.text((x + 4, y + 126), label, fill="black")

    output = BytesIO()
    grid.save(output, format="PNG")
    display(NotebookImage(data=output.getvalue()))


def _display_eda_images(df):
    from IPython.display import Markdown, display

    rng = np.random.default_rng(1)
    samples = []
    for label in CLASSES:
        paths = rng.choice(df.loc[df.label == label, "path"], 6, replace=False)
        samples.extend((path, label) for path in paths)
    display(Markdown("### Sample images"))
    _display_image_grid(samples, columns=6)

    per = df.groupby("group").agg(n=("path", "size"), o=("source", lambda x: (x == "original").sum()))
    candidates = per[(per.o == 1) & (per.n >= 8)].sort_values("n")
    group_id = candidates.index[len(candidates) // 2]
    members = df[df.group == group_id].sort_values("source", key=lambda s: s != "original").head(8)
    first = members.iloc[0]
    display(Markdown(
        f"### Near-duplicate group ({first.label}, {first.width}x{first.height}px)"
    ))
    _display_image_grid([(row.path, row.source) for row in members.itertuples()], columns=4)


def _plot_eda(df, emb, groups, inline):
    # 1. images vs. distinct groups per class
    src = df.pivot_table(index="label", columns="source", values="path", aggfunc="size", fill_value=0).reindex(CLASSES)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    src.plot.bar(stacked=True, ax=ax[0], color={"original": "#4C72B0", "augmented": "#DD8452", "mixed": "#8C8C8C"})
    ax[0].set(title="Images per class by folder type", ylabel="images", xlabel="")
    ax[0].tick_params(axis="x", rotation=25)
    x = np.arange(len(CLASSES))
    ax[1].bar(x - 0.2, groups.images, 0.4, label="images")
    ax[1].bar(x + 0.2, groups.groups, 0.4, label="distinct groups (≈ unique photos)")
    ax[1].set_xticks(x, CLASSES, rotation=25); ax[1].legend(loc="upper left"); ax[1].set_ylim(0, 3400)
    ax[0].set_ylim(0, 3400); ax[0].legend(loc="upper left"); ax[1].set_title("Images vs. near-duplicate groups")
    for i, (a, b) in enumerate(zip(groups.images, groups.groups)):
        ax[1].text(i - 0.2, a, str(a), ha="center", va="bottom", fontsize=8)
        ax[1].text(i + 0.2, b, str(b), ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); _finish_figure(fig, inline)

    # 2. image sizes
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c in CLASSES:
        s = df[df.label == c]
        ax.scatter(s.width, s.height, s=6, alpha=0.4, label=c)
    ax.set(xlabel="width (px)", ylabel="height (px)", title="Image resolution"); ax.legend(fontsize=8, markerscale=3)
    fig.tight_layout(); _finish_figure(fig, inline)

    # 3. t-SNE of DINOv2 embeddings (one point per image, coloured by class)
    from sklearn.manifold import TSNE
    xy = TSNE(n_components=2, init="pca", perplexity=40, random_state=0).fit_transform(emb[df.emb_row])
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in CLASSES:
        m = (df.label == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.5, label=c)
    ax.set(title="t-SNE of DINOv2 features (tight clumps = an original + its augmented copies)")
    ax.legend(markerscale=4, fontsize=8); ax.axis("off")
    fig.tight_layout(); _finish_figure(fig, inline)


def main(inline=False):
    df = pd.read_csv(SPLIT_DIR / "splits.csv")
    emb = np.load(CACHE_DIR / "dinov2_emb.npy")
    groups = df.groupby("label").agg(images=("path", "size"), groups=("group", "nunique")).reindex(CLASSES)

    if inline:
        _display_eda_images(df)
        _plot_eda(df, emb, groups, inline)

    # 6. split composition
    t = df.pivot_table(
        index="label", columns="split_group", values="path", aggfunc="size").reindex(CLASSES)[["train", "val", "test"]]
    t.to_csv(SPLIT_DIR / "split_table.csv")
    print(t)
    print(groups)


if __name__ == "__main__":
    main()
