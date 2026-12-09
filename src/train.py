"""Train one experiment and evaluate it on the held-out test set.

Example:
    python src/train.py --model efficientnet_b0 --epochs 15
    python src/train.py --model efficientnet_b0 --split random --name effb0_random_split
    python src/train.py --model convnext_tiny --lr 5e-4 --split cv1 --name convnext_tiny_cv1
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from config import CLASSES, OUT_DIR, SEED
from dataset import make_loaders
from models import build_model, param_groups


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs.append(logits.float().softmax(1).cpu()); ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def metrics(probs, y):
    pred = probs.argmax(1)
    return {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = OUT_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    loaders, (tr, va, te), counts = make_loaders(args.split, args.img_size, args.batch_size,
                                                 augment=not args.no_augment, workers=args.workers)
    print(f"[{args.name}] train={len(tr)} val={len(va)} test={len(te)} device={device}")

    model = build_model(args.model, len(CLASSES), pretrained=not args.scratch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # class-balanced weights (inverse frequency, normalised to mean 1)
    w = (counts.sum() / counts) / (counts.sum() / counts).mean()
    criterion = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(param_groups(model, args.model, args.lr,
                                         1.0 if args.scratch else args.backbone_lr_mult, args.weight_decay))
    steps = args.epochs * len(loaders["train"])
    warm = len(loaders["train"])  # 1 epoch warm-up, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    history, best, bad = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        vp, vy = predict(model, loaders["val"], device)
        vm = metrics(vp, vy)
        vloss = nn.functional.cross_entropy(torch.from_numpy(np.log(vp + 1e-9)), torch.from_numpy(vy)).item()
        rec = dict(epoch=epoch, train_loss=tot / n, train_acc=correct / n, val_loss=vloss,
                   val_acc=vm["acc"], val_macro_f1=vm["macro_f1"], time=time.time() - t0)
        history.append(rec)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        if vm["macro_f1"] > best:
            best, bad = vm["macro_f1"], 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping"); break

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    tp, ty = predict(model, loaders["test"], device)
    t0 = time.time(); predict(model, loaders["test"], device); infer = (time.time() - t0) / len(ty) * 1000
    np.savez(run_dir / "test_preds.npz", probs=tp, y=ty, paths=np.array(te.path))
    res = dict(name=args.name, model=args.model, split=args.split,
               pretrained=not args.scratch and args.model != "simple_cnn",
               augment=not args.no_augment, img_size=args.img_size, params_m=n_params / 1e6,
               epochs_run=len(history), best_val_macro_f1=best,
               test_acc=metrics(tp, ty)["acc"], test_macro_f1=metrics(tp, ty)["macro_f1"],
               ms_per_image=infer)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    (run_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="efficientnet_b0",
                   choices=["simple_cnn", "resnet50", "efficientnet_b0", "convnext_tiny", "vit_small"])
    p.add_argument("--name", default=None)
    p.add_argument("--split", default="group", choices=["group", "random", "cv0", "cv1", "cv2"],
                   help="group = main leakage-free split, random = naive split (ablation), cvK = group K-fold")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr_mult", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--scratch", action="store_true", help="random init instead of ImageNet weights")
    p.add_argument("--no_augment", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=SEED)
    return p


if __name__ == "__main__":
    a = get_parser().parse_args()
    a.name = a.name or f"{a.model}_{a.split}"
    train(a)
