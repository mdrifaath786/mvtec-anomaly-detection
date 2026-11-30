"""Train + evaluate anomaly detectors on MVTec AD / MVTec AD 2.

Examples
  python run.py --method patchcore   --data_root data/mvtec_ad
  python run.py --method autoencoder --data_root data/mvtec_ad --categories bottle screw
  python run.py --method patchcore   --data_root data/mvtec_ad --coreset_ratio 0.01 --save_model
  # Phase 2: DINOv2 foundation-model backbone (input must be a multiple of 14)
  python run.py --backbone dinov2_vits14 --distance cosine --resize 512 --crop 448 --data_root data/mvtec_ad
  # Phase 2: MVTec AD 2 (public test split, whole image resized to a square)
  python run.py --dataset mvtec_ad2 --data_root data/mvtec_ad2 --categories can fabric
"""
import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import AD2_CATEGORIES, CATEGORIES, MVTecAD2Dataset, MVTecDataset, denormalize  # noqa: E402

DATASETS = {
    # name: (dataset class, default categories, default resize, default crop)
    "mvtec_ad": (MVTecDataset, CATEGORIES, 256, 224),
    "mvtec_ad2": (MVTecAD2Dataset, AD2_CATEGORIES, 448, 0),
}
from metrics import evaluate  # noqa: E402
from visualize import save_examples  # noqa: E402


def build_model(args):
    if args.method == "patchcore":
        from patchcore import PatchCore
        return PatchCore(backbone=args.backbone, coreset_ratio=args.coreset_ratio, distance=args.distance)
    if args.method == "autoencoder":
        from autoencoder import AutoencoderDetector
        return AutoencoderDetector(epochs=args.epochs)
    raise ValueError(args.method)


def run_category(args, category, out_dir):
    normalize = args.method == "patchcore"  # AE reconstructs raw [0,1] pixels
    kw = dict(resize=args.resize, crop=args.crop, normalize=normalize)
    ds_cls = DATASETS[args.dataset][0]
    train_ds = ds_cls(args.data_root, category, "train", **kw)
    test_ds = ds_cls(args.data_root, category, "test", **kw)
    if args.n_train:  # few-shot experiments: use only the first N good images
        train_ds.samples = train_ds.samples[: args.n_train]

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=args.method != "patchcore",
                          num_workers=args.workers)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    torch.manual_seed(args.seed)
    model = build_model(args)

    t0 = time.perf_counter()
    fit_info = model.fit(train_dl)
    fit_s = time.perf_counter() - t0

    labels, scores, masks, maps, images, defects = [], [], [], [], [], []
    infer_s = 0.0
    for batch in test_dl:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        s, m = model.predict(batch["image"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_s += time.perf_counter() - t

        labels += batch["label"].tolist()
        defects += batch["defect"]
        scores.append(s.numpy())
        maps.append(m.numpy())
        masks.append(batch["mask"][:, 0].numpy().astype(bool))
        images.append(batch["image"])

    scores, maps, masks = np.concatenate(scores), np.concatenate(maps), np.concatenate(masks)
    images = torch.cat(images)

    res = evaluate(labels, scores, masks, maps, with_pro=not args.no_pro)
    res.update(category=category, method=args.method, n_train=len(train_ds), n_test=len(test_ds),
               fit_seconds=round(fit_s, 1), ms_per_image=round(1000 * infer_s / len(test_ds), 2),
               **{k: v for k, v in fit_info.items()})

    # per-defect-type image AUROC (good images vs each defect type) -> failure analysis
    from sklearn.metrics import roc_auc_score
    labels_np, defects_np = np.array(labels), np.array(defects)
    per_defect = {}
    for d in sorted(set(defects) - {"good"}):
        sel = (defects_np == "good") | (defects_np == d)
        per_defect[d] = round(float(roc_auc_score(labels_np[sel], scores[sel])), 4)
    res["per_defect_image_auroc"] = per_defect

    if args.num_vis:
        to_rgb = denormalize if normalize else (lambda x: x)
        save_examples(images, masks, maps, labels, defects, scores, res["threshold"],
                      out_dir / "examples" / category, to_rgb, n=args.num_vis)
    if args.save_model and args.method == "patchcore":
        model.threshold = res["threshold"]
        model.save(out_dir / "models" / f"{category}.pt")
    return res


CSV_COLS = ["category", "image_auroc", "pixel_auroc", "au_pro", "best_f1", "precision", "recall",
            "ms_per_image", "fit_seconds", "n_train", "n_test"]


def write_csv(rows, out_dir):
    with warnings.catch_warnings():  # AU-PRO column is all-NaN when --no_pro is used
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
    ap.add_argument("--method", choices=["patchcore", "autoencoder"], default="patchcore")
    ap.add_argument("--dataset", choices=list(DATASETS), default="mvtec_ad")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--categories", nargs="+", default=None, help="default: all of the dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--backbone", default="wide_resnet50_2",
                    help="torchvision CNN (wide_resnet50_2, resnet18) or dinov2_vits14 / dinov2_vitb14")
    ap.add_argument("--distance", choices=["l2", "cosine"], default="l2")
    ap.add_argument("--coreset_ratio", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=100, help="autoencoder only")
    ap.add_argument("--n_train", type=int, default=0, help="limit #train images (few-shot study)")
    ap.add_argument("--resize", type=int, default=None, help="default: 256 (AD) / 448 (AD2)")
    ap.add_argument("--crop", type=int, default=None, help="0 = no crop. default: 224 (AD) / 0 (AD2)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--num_vis", type=int, default=6)
    ap.add_argument("--no_pro", action="store_true", help="skip AU-PRO (slow-ish)")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="output sub-folder name (default: derived from method)")
    args = ap.parse_args()

    _, cats, def_resize, def_crop = DATASETS[args.dataset]
    args.categories = args.categories or cats
    args.resize = args.resize if args.resize is not None else def_resize
    args.crop = args.crop if args.crop is not None else def_crop

    tag = args.tag or (args.method + (f"_n{args.n_train}" if args.n_train else ""))
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'} | output: {out_dir} | "
          f"dataset: {args.dataset} | input: resize {args.resize}, crop {args.crop or 'none'}")

    rows = []
    for cat in args.categories:
        print(f"\n=== {cat} ===")
        r = run_category(args, cat, out_dir)
        rows.append(r)
        print(f"image AUROC {r['image_auroc']:.4f} | pixel AUROC {r['pixel_auroc']:.4f} | "
              f"AU-PRO {r.get('au_pro', float('nan')):.4f} | F1 {r['best_f1']:.3f} | "
              f"{r['ms_per_image']} ms/img")
        with open(out_dir / "per_defect.json", "w") as f:
            json.dump({x["category"]: x["per_defect_image_auroc"] for x in rows}, f, indent=2)
        mean = write_csv(rows, out_dir)  # saved after every category, so nothing is lost if stopped

    print(f"\nMEAN over {len(rows)} categories: image AUROC {mean['image_auroc']:.4f} | "
          f"pixel AUROC {mean['pixel_auroc']:.4f} | AU-PRO {mean['au_pro']:.4f}")
    print(f"saved -> {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
