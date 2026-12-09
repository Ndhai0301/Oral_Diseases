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
    cfg = json.loads((OUT_DIR / run / "config.json").read_text())
    model = build_model(cfg["model"], len(CLASSES), pretrained=False)
    # trained here -> outputs/<run>/best.pt ; downloaded from the GitHub release -> weights/<run>.pt
    for w in (OUT_DIR / run / "best.pt", WEIGHTS_DIR / f"{run}.pt"):
        if w.exists():
            state = torch.load(w, map_location="cpu")
            model.load_state_dict({k: v.float() for k, v in state.items()})
            return model.eval(), cfg
    raise SystemExit(f"No weights for '{run}'. Train it (python main.py all) or download {run}.pt from the "
                     f"repository's GitHub release into {WEIGHTS_DIR}/ (see README).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder in outputs/ (default: best on the test set)")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    run = args.run
    if run is None:
        import pandas as pd
        t = pd.read_csv(OUT_DIR / "results_table.csv")
        run = t[t.split == "group"].sort_values("test_macro_f1").name.iloc[-1]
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
