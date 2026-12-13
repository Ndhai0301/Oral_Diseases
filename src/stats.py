"""Statistical robustness of the results.

* Cluster bootstrap 95% CIs: the test set is resampled by near-duplicate group (within each
  class), because images of one group are not independent observations.
* Paired bootstrap of the differences between models (same resamples for both models).
* Group 3-fold cross-validation summary (mean +- std over folds, pooled out-of-fold scores).
* Probability-averaging ensembles of the pretrained models.

    python src/stats.py          # needs the runs in outputs/ (main comparison + *_cv0..2)
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from config import CLASSES, OUT_DIR, SEED, SPLIT_DIR

B = 2000
MAIN = ["vit_small_group", "convnext_tiny_group", "resnet50_group", "efficientnet_b0_group", "simple_cnn_group"]
PRETRAINED = ["efficientnet_b0", "resnet50", "convnext_tiny", "vit_small"]
LABEL = {"vit_small": "ViT-S/16", "convnext_tiny": "ConvNeXt-T", "resnet50": "ResNet-50",
         "efficientnet_b0": "EfficientNet-B0", "simple_cnn": "SimpleCNN"}
GROUPS = pd.read_csv(SPLIT_DIR / "splits.csv").set_index("path").group


def _finish_figure(fig, inline):
    if inline:
        from io import BytesIO
        from IPython.display import Image as NotebookImage, display

        output = BytesIO()
        fig.savefig(output, format="png", dpi=150, bbox_inches="tight")
        display(NotebookImage(data=output.getvalue()), clear=False)
    plt.close(fig)


def load(name):
    d = np.load(OUT_DIR / name / "test_preds.npz", allow_pickle=True)
    return d["probs"], d["y"], np.array([str(p) for p in d["paths"]])


def scores(probs, y):
    pred = probs.argmax(1)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro", labels=range(len(CLASSES)))


def resamples(y, paths, b=B, seed=SEED):
    """Index arrays of a class-stratified cluster bootstrap over near-duplicate groups."""
    rng = np.random.default_rng(seed)
    g = GROUPS.loc[paths].to_numpy()
    members = {}
    for c in np.unique(y):
        gs = pd.unique(g[y == c])
        members[c] = [np.where(g == k)[0] for k in gs]
    out = []
    for _ in range(b):
        idx = [members[c][j] for c in members for j in rng.integers(0, len(members[c]), len(members[c]))]
        out.append(np.concatenate(idx))
    return out


def ci(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def bootstrap_table(runs):
    """CIs of accuracy and macro-F1 for runs evaluated on the same test set, plus paired differences."""
    preds = {n: load(n) for n in runs}
    y, paths = preds[runs[0]][1], preds[runs[0]][2]
    for n in runs:
        assert (preds[n][2] == paths).all(), f"{n} was evaluated on another test set"
    idx = resamples(y, paths)
    boot = {n: np.array([scores(preds[n][0][i], y[i]) for i in idx]) for n in runs}
    rows = []
    for n in runs:
        acc, f1 = scores(preds[n][0], y)
        (al, ah), (fl, fh) = ci(boot[n][:, 0]), ci(boot[n][:, 1])
        rows.append(dict(name=n, test_acc=acc, acc_lo=al, acc_hi=ah, test_macro_f1=f1, f1_lo=fl, f1_hi=fh))
    pair = []
    for a, b in itertools.combinations(runs, 2):
        d = boot[a][:, 1] - boot[b][:, 1]
        lo, hi = ci(d)
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        pair.append(dict(a=a, b=b, f1_diff=scores(preds[a][0], y)[1] - scores(preds[b][0], y)[1],
                         lo=lo, hi=hi, p_two_sided=p, significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows), pd.DataFrame(pair)


def ensemble(names, out_name):
    """Average the test probabilities of several runs and save them as a pseudo-run."""
    ps = [load(n) for n in names]
    probs = np.mean([p[0] for p in ps], axis=0)
    run = OUT_DIR / out_name
    run.mkdir(exist_ok=True)
    np.savez(run / "test_preds.npz", probs=probs, y=ps[0][1], paths=ps[0][2])
    acc, f1 = scores(probs, ps[0][1])
    return dict(name=out_name, members=names, test_acc=acc, test_macro_f1=f1)


def cv_summary(inline=False):
    rows, per_class = [], []
    pooled = {}
    for m in PRETRAINED + ["ensemble"]:
        P, Y = [], []
        for f in range(3):
            names = [f"{x}_cv{f}" for x in PRETRAINED] if m == "ensemble" else [f"{m}_cv{f}"]
            if not all((OUT_DIR / n / "test_preds.npz").exists() for n in names):
                break
            ps = [load(n) for n in names]
            probs, y = np.mean([p[0] for p in ps], 0), ps[0][1]
            acc, f1 = scores(probs, y)
            cls_f1 = f1_score(y, probs.argmax(1), average=None, labels=range(len(CLASSES)))
            rows.append(dict(model=m, fold=f, test_acc=acc, test_macro_f1=f1, n_test=len(y)))
            per_class.append(dict(model=m, fold=f, **dict(zip(CLASSES, cls_f1))))
            P.append(probs); Y.append(y)
        else:
            pooled[m] = (np.concatenate(P), np.concatenate(Y))
    if not rows:
        return None
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT_DIR / "cv_folds.csv", index=False)
    summ = folds.groupby("model").agg(acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"),
                                      f1_mean=("test_macro_f1", "mean"), f1_std=("test_macro_f1", "std"),
                                      folds=("fold", "count"))
    for m, (p, y) in pooled.items():
        summ.loc[m, "pooled_acc"], summ.loc[m, "pooled_macro_f1"] = scores(p, y)
    summ = summ.sort_values("f1_mean", ascending=False)
    summ.to_csv(OUT_DIR / "cv_summary.csv")
    pc = pd.DataFrame(per_class).groupby("model")[CLASSES].mean().loc[summ.index]
    pc.to_csv(OUT_DIR / "cv_per_class_f1.csv")

    # paired comparison across folds: per-fold macro-F1 differences
    piv = folds.pivot(index="fold", columns="model", values="test_macro_f1")
    wins = {f"{a} > {b}": int((piv[a] > piv[b]).sum()) for a, b in itertools.permutations(piv.columns, 2)}
    (OUT_DIR / "cv_wins.json").write_text(json.dumps(wins, indent=2))

    if inline:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        order = [m for m in summ.index[::-1]]
        for i, m in enumerate(order):
            v = folds[folds.model == m].test_macro_f1
            ax.scatter(v, [i] * len(v), color="#9aa5b1", zorder=2, s=22, label="fold" if i == 0 else None)
            ax.errorbar(v.mean(), i, xerr=v.std(), fmt="o", color="#0F4C5C", capsize=4, zorder=3,
                        label="mean ± std" if i == 0 else None)
            ax.text(v.mean(), i + 0.22, f"{v.mean():.3f}", ha="center", fontsize=8.5)
        ax.set_yticks(range(len(order)), [LABEL.get(m, "Ensemble (4 models)") for m in order])
        ax.set(xlabel="test macro-F1", title="Group 3-fold cross-validation")
        ax.legend(loc="lower right", fontsize=8); fig.tight_layout()
        _finish_figure(fig, inline)
    print(summ.round(4)); print(pc.round(3))
    return summ


def plot_ci(t, inline=False):
    if not inline:
        return
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(t))
    ax.errorbar(t.test_macro_f1, y, xerr=[t.test_macro_f1 - t.f1_lo, t.f1_hi - t.test_macro_f1],
                fmt="o", color="#0F4C5C", capsize=4, label="macro-F1")
    ax.errorbar(t.test_acc, y + 0.18, xerr=[t.test_acc - t.acc_lo, t.acc_hi - t.test_acc],
                fmt="s", color="#E36414", capsize=4, ms=4, label="accuracy")
    ax.set_yticks(y, [n.replace("_group", "") for n in t.name])
    ax.set(xlabel="test score (95% cluster-bootstrap CI)", title="Main split: uncertainty of the test scores")
    ax.legend(loc="lower right", fontsize=8); fig.tight_layout()
    _finish_figure(fig, inline)


def main(inline=False):
    ens = [ensemble(["vit_small_group", "convnext_tiny_group", "resnet50_group"], "ensemble3_group"),
           ensemble([f"{m}_group" for m in PRETRAINED], "ensemble4_group")]
    print(pd.DataFrame(ens))
    runs = MAIN + ["ensemble3_group", "ensemble4_group"]
    extra = [n for n in ["convnext_tiny_group_r320"] if (OUT_DIR / n / "test_preds.npz").exists()]
    t, pair = bootstrap_table(runs + extra)
    t.to_csv(OUT_DIR / "bootstrap_ci.csv", index=False)
    pair.to_csv(OUT_DIR / "bootstrap_pairwise.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(pair.round(4).to_string(index=False))
    plot_ci(t[t.name.isin(MAIN + ["ensemble3_group"])], inline=inline)
    cv_summary(inline=inline)


if __name__ == "__main__":
    main()
