"""Gradio demo: upload a product image -> defect verdict + heatmap.

First train and save models:
  python run.py --method patchcore --data_root data/mvtec_ad --save_model
Then:
  python app.py --models results/patchcore/models
"""
import argparse
import sys
from pathlib import Path

import gradio as gr
import matplotlib.cm as cm
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import denormalize, image_transform  # noqa: E402
from patchcore import PatchCore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="results/patchcore/models")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    paths = {p.stem: p for p in sorted(Path(args.models).glob("*.pt"))}
    if not paths:
        sys.exit(f"No models in {args.models}. Run run.py with --save_model first.")
    cache = {}
    tf = image_transform()

    def infer(image, category):
        if image is None:
            return None, "Upload an image."
        if category not in cache:
            cache[category] = PatchCore.load(paths[category])
        model = cache[category]
        x = tf(image.convert("RGB")).unsqueeze(0)
        score, amap = model.predict(x)
        score, amap = float(score[0]), amap[0].numpy()

        thr = model.threshold
        heat = np.clip(amap / (2 * thr if thr else amap.max() + 1e-12), 0, 1)
        rgb = denormalize(x[0]).permute(1, 2, 0).numpy()
        overlay = (0.55 * rgb + 0.45 * cm.jet(heat)[..., :3]).clip(0, 1)

        if thr is None:
            verdict = f"Anomaly score: {score:.3f}"
        else:
            verdict = (f"{'DEFECT' if score >= thr else 'OK'} | score {score:.3f} "
                       f"(threshold {thr:.3f})")
        return (overlay * 255).astype(np.uint8), verdict

    demo = gr.Interface(
        fn=infer,
        inputs=[gr.Image(type="pil", label="Product image"),
                gr.Dropdown(list(paths), value=next(iter(paths)), label="Product category")],
        outputs=[gr.Image(label="Anomaly heatmap"), gr.Textbox(label="Verdict")],
        title="Industrial Defect Detection (PatchCore)",
        description="Trained only on defect-free images from MVTec AD. "
                    "Red regions are where the model thinks the defect is.",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
