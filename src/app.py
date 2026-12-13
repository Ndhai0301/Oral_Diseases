"""Gradio demo: upload an intra-oral photo -> class probabilities + Grad-CAM heat-map.

    python src/app.py --run convnext_tiny_group
"""
import argparse
import json

import gradio as gr
import numpy as np
import torch
from PIL import Image

from config import CLASSES, OUT_DIR, ROOT

WEIGHTS_DIR = ROOT / "weights"
from dataset import build_transforms
from models import build_model, gradcam_target_layer


def load(run):
    # config: outputs/<run>/config.json after training here, weights/<run>.json next to downloaded weights
    cfgs = [p for p in (OUT_DIR / run / "config.json", WEIGHTS_DIR / f"{run}.json") if p.exists()]
    if not cfgs:
        raise SystemExit(f"Unknown run '{run}'. Train it (python main.py all) or download {run}.pt and {run}.json "
                         f"from the repository's GitHub release into {WEIGHTS_DIR}/ (see README).")
    cfg = json.loads(cfgs[0].read_text())
    model = build_model(cfg["model"], len(CLASSES), pretrained=False)
    # trained here -> outputs/<run>/best.pt ; downloaded from the GitHub release -> weights/<run>.pt
    for w in (OUT_DIR / run / "best.pt", WEIGHTS_DIR / f"{run}.pt"):
        if w.exists():
            state = torch.load(w, map_location="cpu")
            model.load_state_dict({k: v.float() for k, v in state.items()})
            return model.eval(), cfg
    raise SystemExit(f"No weights for '{run}'. Train it (python main.py all) or download {run}.pt and {run}.json from the "
                     f"repository's GitHub release into {WEIGHTS_DIR}/ (see README).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run name (default: best on the test set, else the first file in weights/)")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    run = args.run
    if run is None and (OUT_DIR / "results_table.csv").exists():
        import pandas as pd
        t = pd.read_csv(OUT_DIR / "results_table.csv")
        t = t[(t.split == "group") & t.name.map(lambda n: (OUT_DIR / n / "best.pt").exists() or (WEIGHTS_DIR / f"{n}.pt").exists())]
        run = t.sort_values("test_macro_f1").name.iloc[-1] if len(t) else None
    if run is None:
        found = sorted(WEIGHTS_DIR.glob("*.json"))
        if not found:
            raise SystemExit("No trained model found: run python main.py all, or download weights (see README).")
        run = found[0].stem
    model, cfg = load(run)
    tf = build_transforms(cfg["img_size"], train=False)

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    reshape = None
    if cfg["model"] == "vit_small":
        def reshape(t, h=14, w=14):
            return t[:, 1:, :].reshape(t.size(0), h, w, t.size(2)).permute(0, 3, 1, 2)
    cam = GradCAM(model=model, target_layers=[gradcam_target_layer(model, cfg["model"])], reshape_transform=reshape)

    def predict(img: Image.Image):
        img = img.convert("RGB")
        x = tf(img).unsqueeze(0)
        with torch.no_grad():
            p = model(x).softmax(1)[0].numpy()
        g = cam(input_tensor=x, targets=None)[0]
        small = np.asarray(img.resize((cfg["img_size"],) * 2), dtype=np.float32) / 255
        heat = Image.fromarray(show_cam_on_image(small, g, use_rgb=True)).resize(img.size)
        return {c: float(v) for c, v in zip(CLASSES, p)}, heat

    gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Intra-oral photo"),
        outputs=[gr.Label(num_top_classes=6, label="Prediction"), gr.Image(label="Grad-CAM")],
        title="Oral Disease Classifier",
        description=f"Model: {run}. Research prototype for education only, not a medical device.",
    ).launch(share=args.share)


if __name__ == "__main__":
    main()
