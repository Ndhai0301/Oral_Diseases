"""Data preparation: index -> clean -> near-duplicate grouping -> leakage-free split.

1. Index every image of the 6 classes (path, label, source folder type, size, md5).
2. Drop unreadable files and exact byte duplicates (md5).
3. Embed every image with a frozen DINOv2 ViT-S/14 (flip-invariant: features averaged over
   the image and its horizontal / vertical / both flips).
4. Group near-duplicates (an original + its offline-augmented copies), see assign_groups().
   Images whose near-identical copy carries a different class label are removed.
5. Split by group into train/val/test (~70/15/15 of the images of every class), plus a naive
   random image-level split of the same proportions, used only for the leakage ablation.
6. Group K-fold (default K=3): every eligible group is in the test fold exactly once, so the
   model comparison does not hinge on one particular test set (columns split_cv0..cv{K-1}).
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import CACHE_DIR, CLASSES, IMG_EXTS, RAW_DIR, SEED, SOURCES, SPLIT_DIR, resolve_raw_path


# --------------------------------------------------------------------------- 1. index
def build_index() -> pd.DataFrame:
    rows = []
    for label, rel, source in SOURCES:
        folder = resolve_raw_path(rel)
        assert folder.is_dir(), f"missing folder: {folder}"
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                print(f"[skip] unreadable: {p}")
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            rows.append(dict(path=str(p.relative_to(RAW_DIR)), label=label, source=source,
                             width=w, height=h, md5=md5))
    df = pd.DataFrame(rows)
    n0 = len(df)
    # exact duplicates: keep the first occurrence (originals are listed before augmented)
    conflict = df.groupby("md5")["label"].nunique()
    bad = set(conflict[conflict > 1].index)
    if bad:
        print(f"[warn] {len(bad)} identical files carry different labels -> removed")
        df = df[~df.md5.isin(bad)]
    df = df.drop_duplicates("md5").reset_index(drop=True)
    print(f"indexed {n0} images, {len(df)} after removing exact duplicates")
    return df


# --------------------------------------------------------------------------- 2. embed
@torch.no_grad()
def embed(df: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
    import timm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, img_size=224).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])

    feats = []
    for i in tqdm(range(0, len(df), batch_size), desc="embedding"):
        batch = torch.stack([tf(Image.open(resolve_raw_path(p)).convert("RGB"))
                             for p in df.path.iloc[i:i + batch_size]]).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            f = sum(model(x).float() for x in (batch, batch.flip(3), batch.flip(2), batch.flip(2, 3)))
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(feats).numpy().astype(np.float32)


# --------------------------------------------------------------------------- 3. group
class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def assign_groups(df: pd.DataFrame, emb: np.ndarray, near_dup: float):
    """Near-duplicate groups.

    Key observation: the author's offline augmentation (Keras-style rotation / shear / zoom /
    flip with edge filling) keeps the image resolution. Every original therefore shares its
    exact (width, height) with its augmented copies: in the 'mixed' folders every resolution
    occurs a multiple of ~9 times (1 original + 8 copies) and never only once.
    So: group = (class, width, height) bucket, then
      * an augmented image whose size matches no original joins the bucket of its most
        similar original (DINOv2 cosine similarity);
      * buckets of the same class that contain near-identical images (cosine >= near_dup,
        e.g. the same photo saved at two resolutions) are merged.
    Returns group ids and the indices of cross-class near-duplicates (label conflicts).
    """
    n = len(df)
    uf = UnionFind(n)
    key = (df.label + "|" + df.width.astype(str) + "x" + df.height.astype(str)).to_numpy()
    first = {}
    for i, k in enumerate(key):
        if k in first:
            uf.union(i, first[k])
        else:
            first[k] = i
    orphans = 0
    for label in df[df.source == "original"].label.unique():
        o = df.index[(df.label == label) & (df.source == "original")].to_numpy()
        okeys = set(key[o])
        a = df.index[(df.label == label) & (df.source == "augmented")].to_numpy()
        a = a[[key[i] not in okeys for i in a]]
        if len(a):
            best = o[(emb[a] @ emb[o].T).argmax(1)]
            for ai, oi in zip(a, best):
                uf.union(ai, oi)
            orphans += len(a)
    sim = emb @ emb.T
    np.fill_diagonal(sim, 0)
    ii, jj = np.where(np.triu(sim >= near_dup, 1))
    lab = df.label.to_numpy()
    same = lab[ii] == lab[jj]
    for i, j in zip(ii[same], jj[same]):
        uf.union(i, j)
    conflicts = np.unique(np.r_[ii[~same], jj[~same]])
    roots = np.array([uf.find(i) for i in range(n)])
    _, gid = np.unique(roots, return_inverse=True)
    info = dict(size_buckets=len(first), augmented_without_size_match=int(orphans),
                within_class_near_dup_pairs=int(same.sum()), cross_class_near_dup_pairs=int((~same).sum()),
                cross_class_conflict_images=int(len(conflicts)))
    return gid, conflicts, info


# --------------------------------------------------------------------------- 4. split
def group_split(df, val_frac=0.15, test_frac=0.15, max_eval_group=60, seed=SEED):
    """Per class, shuffle the groups and fill test then val up to the target share of images.
    Very large groups (one resolution shared by many different photos, e.g. 612x408) are
    kept in train so that val/test stay made of many independent photos."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index, dtype=object)
    for label, d in df.groupby("label"):
        sizes = d.groupby("group").size()
        eligible = sizes[sizes <= max_eval_group].index.to_numpy().copy()
        rng.shuffle(eligible)
        total, filled = len(d), {"test": 0, "val": 0}
        part = "test"
        for g in eligible:
            if part == "test" and filled["test"] >= test_frac * total:
                part = "val"
            if part == "val" and filled["val"] >= val_frac * total:
                break
            split[d.index[d.group == g]] = part
            filled[part] += sizes[g]
    return split.to_numpy()


def group_kfold(df, k=3, val_frac=0.15, max_eval_group=60, seed=SEED):
    """Group K-fold cross-validation splits, stratified by class.

    Per class, the eligible groups (<= max_eval_group images) are dealt to K folds, largest
    first into the currently smallest fold, so folds hold a similar number of images. For fold f:
    test = fold f, val = other eligible groups filled up to val_frac of the class, train = rest
    (including the large groups, which are never evaluated, as in group_split)."""
    rng = np.random.default_rng(seed + 1)
    out = {f: pd.Series("train", index=df.index, dtype=object) for f in range(k)}
    for label, d in df.groupby("label"):
        sizes = d.groupby("group").size()
        eligible = sizes[sizes <= max_eval_group]
        order = eligible.index.to_numpy().copy()
        rng.shuffle(order)
        order = sorted(order, key=lambda g: -eligible[g])       # stable: random among equal sizes
        fold_of, load = {}, np.zeros(k)
        for g in order:
            f = int(load.argmin()); fold_of[g] = f; load[f] += eligible[g]
        for f in range(k):
            out[f][d.index[d.group.map(fold_of).eq(f)]] = "test"
            others = [g for g in order if fold_of[g] != f]
            rng.shuffle(others)
            filled = 0
            for g in others:
                if filled >= val_frac * len(d):
                    break
                out[f][d.index[d.group == g]] = "val"; filled += eligible[g]
    return {f"split_cv{f}": s.to_numpy() for f, s in out.items()}


def random_split(df, val_frac=0.15, test_frac=0.15):
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=test_frac, stratify=df.label_idx, random_state=SEED)
    tr, val = train_test_split(rest, test_size=val_frac / (1 - test_frac),
                               stratify=df.label_idx.iloc[rest], random_state=SEED)
    split = np.array(["train"] * len(df), dtype=object)
    split[val], split[test] = "val", "test"
    return split


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--near_dup", type=float, default=0.98, help="cosine similarity of near-identical images")
    ap.add_argument("--max_eval_group", type=int, default=60)
    ap.add_argument("--folds", type=int, default=3, help="group K-fold cross-validation folds")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    index_csv, emb_npy = CACHE_DIR / "index.csv", CACHE_DIR / "dinov2_emb.npy"
    if index_csv.exists() and emb_npy.exists():
        df, emb = pd.read_csv(index_csv), np.load(emb_npy)
    else:
        df = build_index()
        emb = embed(df)
        df.to_csv(index_csv, index=False)
        np.save(emb_npy, emb)
    n_files = sum(1 for _, rel, _ in SOURCES for p in resolve_raw_path(rel).iterdir()
                  if p.suffix.lower() in IMG_EXTS)
    n_unique = len(df)

    gid, conflicts, info = assign_groups(df, emb, args.near_dup)
    df["group"] = gid
    df["emb_row"] = np.arange(len(df))
    df = df.drop(index=conflicts).reset_index(drop=True)
    df["label_idx"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
    df["split_group"] = group_split(df, max_eval_group=args.max_eval_group)
    df["split_random"] = random_split(df)
    for col, v in group_kfold(df, k=args.folds, max_eval_group=args.max_eval_group).items():
        df[col] = v

    for col in ["split_group"] + [c for c in df if c.startswith("split_cv")]:
        assert (df.groupby("group")[col].nunique() == 1).all(), f"a group crosses {col}"
    test_count = sum((df[c] == "test").astype(int) for c in df if c.startswith("split_cv"))
    assert test_count.max() == 1, "an image is in more than one test fold"
    ev = df.split_random != "train"
    leak = df[ev].group.isin(df[~ev].group).mean()

    summary = {
        "files_in_archive_folders": n_files,
        "after_exact_duplicate_removal": n_unique,
        "after_label_conflict_removal": len(df),
        "n_groups": int(df.group.nunique()),
        "grouping": info,
        "per_class": df.groupby("label").agg(images=("path", "size"), groups=("group", "nunique"),
                                             originals=("source", lambda s: int((s == "original").sum())))
                       .to_dict("index"),
        "group_split": df.groupby(["label", "split_group"]).size().unstack(1).fillna(0).astype(int).to_dict("index"),
        "group_split_groups": df.groupby(["label", "split_group"]).group.nunique().unstack(1).fillna(0)
                                .astype(int).to_dict("index"),
        "random_split_eval_images_sharing_group_with_train": float(leak),
        "cv_folds": {c: df[c].value_counts().to_dict() for c in df if c.startswith("split_cv")},
    }
    df.to_csv(SPLIT_DIR / "splits.csv", index=False)
    (SPLIT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
