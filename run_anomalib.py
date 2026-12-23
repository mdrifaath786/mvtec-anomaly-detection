"""Phase 2b: benchmark recent methods from the Anomalib library with OUR metrics.

Every model's anomaly maps and image scores are evaluated with src/metrics.py, so the
numbers are directly comparable with run.py (PatchCore / autoencoder).

Models
  efficient_ad : EfficientAD (Batzner et al., WACV 2024), student-teacher distillation, built for speed
  dinomaly     : Dinomaly (Guo et al., CVPR 2025), DINOv2-based reconstruction, recent SOTA
  winclip      : WinCLIP (Jeong et al., CVPR 2023), ZERO-SHOT: no training images at all, just text prompts

Examples
  python run_anomalib.py --model winclip      --data_root data/mvtec_ad
  python run_anomalib.py --model efficient_ad --data_root data/mvtec_ad --max_steps 10000
  python run_anomalib.py --model dinomaly     --data_root data/mvtec_ad --max_steps 5000
  python run_anomalib.py --model dinomaly --dataset mvtec_ad2 --data_root data/mvtec_ad2 --categories can

Needs a separate environment with anomalib (Python 3.10-3.12), see README.
"""
import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "src"))
from metrics import evaluate  # noqa: E402

def _patch_anomalib_mask_validator():
    """Root-cause workaround for Anomalib's MVTec AD 2 loader: images without a mask get
    mask_path = NaN (a float), which Anomalib's path validator rejects. Treat NaN as 'no
    mask'. This runs at import time, so it also applies inside DataLoader worker processes
    (on Windows they re-import this script)."""
    import math
    try:
        import anomalib.data.validators.torch.image as _img
    except Exception:
        return
    original = _img.validate_path
    if getattr(original, "_nan_safe", False):
        return

    def nan_safe_validate_path(path, *args, **kwargs):
        if isinstance(path, float) and math.isnan(path):
            return None
        return original(path, *args, **kwargs)

    nan_safe_validate_path._nan_safe = True
    _img.validate_path = nan_safe_validate_path


_patch_anomalib_mask_validator()

AD_CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
           "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
AD2_CATS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]

# Training budget per model. The papers train longer (EfficientAD: 70k steps); these
# defaults keep a 15-category run to a few hours on a laptop GPU. Report what you used.
DEFAULT_STEPS = {"efficient_ad": 10000, "dinomaly": 5000, "winclip": 0}
DEFAULT_TRAIN_BS = {"efficient_ad": 1, "dinomaly": 8, "winclip": 8}


def build_model(name, category):
    from anomalib.models import Dinomaly, EfficientAd, WinClip
    if name == "efficient_ad":
        return EfficientAd(visualizer=False)
    if name == "dinomaly":
        return Dinomaly(visualizer=False)
    if name == "winclip":
        return WinClip(class_name=category.replace("_", " "), k_shot=0, visualizer=False)
    raise ValueError(name)


def _fix_missing_mask_paths(datamodule):
    """Work around an Anomalib MVTec AD 2 bug: good images get mask_path = NaN (a float),
    which Anomalib's own validator then rejects ("Path must be None, a string, or Path
    object, got <class 'float'>"). Replace non-string mask paths with "" after every setup."""
    original_setup = datamodule.setup

    def setup(stage=None):
        original_setup(stage)
        for ds in list(vars(datamodule).values()):
            samples = getattr(ds, "samples", None)
            if samples is None or "mask_path" not in getattr(samples, "columns", []):
                continue
            fixed = samples.copy()
            fixed["mask_path"] = fixed["mask_path"].apply(lambda v: v if isinstance(v, str) else "")
            try:
                ds.samples = fixed
            except AttributeError:
                ds._samples = fixed

    datamodule.setup = setup
    return datamodule


def build_datamodule(args, category):
    from anomalib.data import MVTecAD, MVTecAD2
    kw = dict(root=args.data_root, category=category, train_batch_size=args.train_batch_size,
              eval_batch_size=args.eval_batch_size, num_workers=args.workers)
    if args.dataset == "mvtec_ad2":
        return _fix_missing_mask_paths(MVTecAD2(test_type="public", **kw))
    return MVTecAD(**kw)


def _get(batch, name):
    v = getattr(batch, name, None)
    if v is None and isinstance(batch, dict):
        v = batch.get(name)
    return v


def collect(predictions):
    """Flatten anomalib prediction batches into numpy arrays at mask resolution."""
    labels, scores, masks, maps = [], [], [], []
    for b in predictions:
        amap = _get(b, "anomaly_map").detach().float().cpu()
        if amap.dim() == 3:
            amap = amap.unsqueeze(1)                     # (B,1,H,W)
        gt_mask = _get(b, "gt_mask")
        if gt_mask is None:
            gt_mask = torch.zeros(amap.shape[0], *amap.shape[-2:])
        gt_mask = gt_mask.detach().float().cpu()
        if gt_mask.dim() == 4:
            gt_mask = gt_mask[:, 0]
        if amap.shape[-2:] != gt_mask.shape[-2:]:
            amap = F.interpolate(amap, size=gt_mask.shape[-2:], mode="bilinear", align_corners=False)
        labels += _get(b, "gt_label").int().view(-1).tolist()
        scores.append(_get(b, "pred_score").detach().float().cpu().view(-1).numpy())
        maps.append(amap[:, 0].numpy())
        masks.append(gt_mask.numpy() > 0.5)
    return np.array(labels), np.concatenate(scores), np.concatenate(masks), np.concatenate(maps)


def free_memory():
    """Release the previous category's model/engine before the next one is built.
    Lightning objects reference each other in cycles, so they are only freed by the
    garbage collector; without this, RAM crept up until OpenBLAS failed to allocate."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_previous(out_dir):
    """Rows already in results.csv (for --resume)."""
    f = out_dir / "results.csv"
    if not f.exists():
        return []
    rows = []
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["category"] == "MEAN":
                continue
            rows.append({k: (v if k == "category" else float(v) if v not in ("", "nan") else float("nan"))
                         for k, v in r.items()})
    return rows


def run_category(args, category, out_dir):
    from anomalib.engine import Engine

    torch.manual_seed(args.seed)
    datamodule = build_datamodule(args, category)
    model = build_model(args.model, category)

    steps = args.max_steps if args.max_steps is not None else DEFAULT_STEPS[args.model]
    engine = Engine(accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
                    max_steps=max(steps, 1), default_root_dir=str(out_dir / "anomalib_runs" / category),
                    logger=False,
                    # Skip the per-epoch validation pass during training: it is not used for model
                    # selection here and nearly doubled EfficientAD's training time. Score
                    # calibration still runs once inside engine.predict().
                    check_val_every_n_epoch=args.val_every)

    t0 = time.perf_counter()
    if args.model != "winclip":                         # zero-shot needs no training
        engine.fit(model=model, datamodule=datamodule)
    fit_s = time.perf_counter() - t0

    # Pass the datamodule (not just a dataloader): anomalib first runs a validation pass
    # to calibrate score normalisation, and its predict loader defaults to the test set.
    datamodule.setup()
    t0 = time.perf_counter()
    preds = engine.predict(model=model, datamodule=datamodule)
    infer_s = time.perf_counter() - t0

    labels, scores, masks, maps = collect(preds)
    del preds
    res = evaluate(labels, scores, masks, maps, with_pro=not args.no_pro)
    train_data = getattr(datamodule, "train_data", None)
    n_train = 0 if args.model == "winclip" else (len(train_data) if train_data is not None else -1)
    res.update(category=category, method=args.model, n_train=n_train, n_test=len(labels), fit_seconds=round(fit_s, 1),
               ms_per_image=round(1000 * infer_s / len(labels), 2), steps=steps)
    return res


CSV_COLS = ["category", "image_auroc", "pixel_auroc", "au_pro", "best_f1", "precision", "recall",
            "ms_per_image", "fit_seconds", "n_train", "n_test"]


def write_csv(rows, out_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = {c: float(np.nanmean([r.get(c, np.nan) for r in rows])) for c in CSV_COLS[1:]}
    mean["category"] = "MEAN"
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows + [mean]:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(DEFAULT_STEPS), required=True)
    ap.add_argument("--dataset", choices=["mvtec_ad", "mvtec_ad2"], default="mvtec_ad")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="training steps per category")
    ap.add_argument("--train_batch_size", type=int, default=None)
    ap.add_argument("--eval_batch_size", type=int, default=8)
    ap.add_argument("--val_every", type=int, default=100000,
                    help="validate every N epochs during training (default: effectively never)")
    ap.add_argument("--workers", type=int, default=1,
                    help="data-loading worker processes (each is a full Python process on Windows)")
    ap.add_argument("--resume", action="store_true",
                    help="keep categories already in <out>/<tag>/results.csv and run only the rest")
    ap.add_argument("--no_pro", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.categories = args.categories or (AD2_CATS if args.dataset == "mvtec_ad2" else AD_CATS)
    if args.train_batch_size is None:
        args.train_batch_size = DEFAULT_TRAIN_BS[args.model]
    if args.model == "efficient_ad" and args.train_batch_size != 1:
        sys.exit("EfficientAD requires --train_batch_size 1")

    tag = args.tag or (args.model + ("_ad2" if args.dataset == "mvtec_ad2" else ""))
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'} | output: {out_dir}")

    rows = load_previous(out_dir) if args.resume else []
    done = {r["category"] for r in rows}
    if done:
        print(f"resuming: {len(done)} categories already done ({', '.join(sorted(done))})")
    for cat in args.categories:
        if cat in done:
            continue
        print(f"\n=== {cat} ===")
        r = run_category(args, cat, out_dir)
        free_memory()
        rows.append(r)
        print(f"image AUROC {r['image_auroc']:.4f} | pixel AUROC {r['pixel_auroc']:.4f} | "
              f"AU-PRO {r.get('au_pro', float('nan')):.4f} | F1 {r['best_f1']:.3f} | "
              f"{r['ms_per_image']} ms/img")
        mean = write_csv(rows, out_dir)

    print(f"\nMEAN over {len(rows)} categories: image AUROC {mean['image_auroc']:.4f} | "
          f"pixel AUROC {mean['pixel_auroc']:.4f} | AU-PRO {mean['au_pro']:.4f}")
    print(f"saved -> {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()