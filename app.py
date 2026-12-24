"""Gradio demo with two tabs:

  1. Product defects (MVTec AD): upload an image, or pick a random test image, and get an
     OK / DEFECT verdict plus a PatchCore heatmap of where the defect is.
  2. Wafer maps (WM-811K): draw a random test wafer and see the CNN's defect-pattern
     prediction with class probabilities.

Needs (each tab works on its own if the other's files are missing):
  python run.py --method patchcore --data_root data/mvtec_ad --save_model     # tab 1
  python train_wafer.py --sampler balanced --augment --tag balanced_aug        # tab 2

  python app.py            # then open the local URL it prints
  python app.py --share    # temporary public link (about 72 h)
"""
import argparse
import random
import sys
from pathlib import Path

import gradio as gr
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from data import denormalize, image_transform  # noqa: E402
from patchcore import PatchCore  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ tab 1: MVTec
def build_defect_tab(models_dir, data_root):
    paths = {p.stem: p for p in sorted(Path(models_dir).glob("*.pt"))}
    if not paths:
        gr.Markdown(f"No PatchCore models found in `{models_dir}`. Run "
                    "`python run.py --method patchcore --data_root data/mvtec_ad --save_model` first.")
        return
    cache, tf = {}, image_transform()

    def infer(image, category):
        if image is None:
            return None, "Upload an image or click *Random test image*."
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
            verdict = f"Anomaly score {score:.3f}"
        else:
            verdict = f"{'DEFECT' if score >= thr else 'OK'}  (score {score:.3f}, threshold {thr:.3f})"
        return (overlay * 255).astype(np.uint8), verdict

    def random_example(category):
        files = sorted((Path(data_root) / category / "test").glob("*/*.png"))
        if not files:
            return None, None, f"No test images found under {data_root}/{category}/test"
        f = random.choice(files)
        img = Image.open(f).convert("RGB")
        heat, verdict = infer(img, category)
        return img, heat, f"{verdict}\nTrue label: {f.parent.name}  ({f.name})"

    gr.Markdown("PatchCore (implemented from scratch) trained **only on defect-free images**. "
                "Red regions show where the model thinks the defect is.")
    with gr.Row():
        with gr.Column():
            category = gr.Dropdown(list(paths), value=next(iter(paths)), label="Product category")
            image = gr.Image(type="pil", label="Product image")
            with gr.Row():
                run_btn = gr.Button("Detect", variant="primary")
                rand_btn = gr.Button("Random test image")
        with gr.Column():
            heat_out = gr.Image(label="Anomaly heatmap")
            verdict_out = gr.Textbox(label="Verdict", lines=2)
    run_btn.click(infer, [image, category], [heat_out, verdict_out])
    rand_btn.click(random_example, [category], [image, heat_out, verdict_out])


# ---------------------------------------------------------------- tab 2: wafers
def render_wafer(m, size=320):
    palette = np.array([[255, 255, 255], [217, 217, 217], [37, 125, 224]], dtype=np.uint8)
    rgb = palette[np.clip(m, 0, 2)]
    return np.array(Image.fromarray(rgb).resize((size, size), Image.NEAREST))


def build_wafer_tab(model_path, data_path):
    if not Path(model_path).exists() or not Path(data_path).exists():
        gr.Markdown(f"Wafer model or data not found (`{model_path}`, `{data_path}`). Run "
                    "`prepare_wm811k.py` and `train_wafer.py --sampler balanced --augment --tag balanced_aug`.")
        return
    from train_wafer import build_model, to_input
    ckpt = torch.load(model_path, map_location="cpu")
    classes = ckpt["classes"]
    model = build_model(ckpt["args"]["model"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()

    d = np.load(data_path)
    test = d["split"] == "test"
    X, y = d["X_lab"][test], d["y_lab"][test]

    def predict(true_class):
        pool = np.arange(len(y)) if true_class == "any" else np.where(y == classes.index(true_class))[0]
        i = int(np.random.choice(pool))
        with torch.no_grad():
            p = torch.softmax(model(to_input(torch.from_numpy(X[i:i + 1]).to(DEVICE))), 1)[0].cpu().numpy()
        pred = classes[int(p.argmax())]
        truth = classes[int(y[i])]
        mark = "correct" if pred == truth else "wrong"
        return (render_wafer(X[i]), {c: float(v) for c, v in zip(classes, p)},
                f"True pattern: **{truth}**  |  Predicted: **{pred}** ({mark})  |  test wafer #{i}")

    gr.Markdown("CNN trained on WM-811K with balanced sampling + augmentation "
                "(73.8% macro-F1 on 118,595 unseen test wafers from new production lots). "
                "Grey = good die, blue = defective die.")
    with gr.Row():
        with gr.Column():
            true_class = gr.Dropdown(["any"] + list(classes), value="any", label="Draw a test wafer of class")
            btn = gr.Button("Random test wafer", variant="primary")
            wafer_img = gr.Image(label="Wafer map")
        with gr.Column():
            probs = gr.Label(num_top_classes=5, label="Predicted pattern")
            info = gr.Markdown()
    btn.click(predict, [true_class], [wafer_img, probs, info])


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="results/patchcore/models")
    ap.add_argument("--data_root", default="data/mvtec_ad")
    ap.add_argument("--wafer_model", default="results/wafer/balanced_aug/model.pt")
    ap.add_argument("--wafer_data", default="data/wm811k/wm811k_64.npz")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    with gr.Blocks(title="Industrial defect detection") as demo:
        gr.Markdown("# Industrial defect detection\nProduct surface defects (MVTec AD) and "
                    "semiconductor wafer-map patterns (WM-811K).")
        with gr.Tab("Product defects (MVTec AD)"):
            build_defect_tab(args.models, args.data_root)
        with gr.Tab("Wafer maps (WM-811K)"):
            build_wafer_tab(args.wafer_model, args.wafer_data)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
