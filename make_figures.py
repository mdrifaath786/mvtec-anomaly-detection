"""Phase 4: build the README figures from your own results into docs/img/.

  python make_figures.py

Charts (from results/*.csv):
  mvtec_ad_comparison.png   image AUROC and AU-PRO for every method on MVTec AD
  mvtec_ad2_comparison.png  PatchCore vs Dinomaly per category on MVTec AD 2
  wafer_strategies.png      macro-F1 of each class-imbalance strategy on WM-811K
  wafer_examples.png        one test wafer map per defect class
Copied from earlier runs:
  heatmap_example.png       a PatchCore detection (Phase 1)
  can_failure.png           the MVTec AD 2 'can' reflection false alarm
  wafer_confusion.png       confusion matrix of the best wafer model
Missing inputs are skipped with a note, so it works at any stage of the project.
"""
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path("results")
OUT = Path("docs/img")

# reference palette (light mode): slot 1 = own implementation, slot 2 = Anomalib library
OWN, LIB = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
GOOD_DIE, DEFECT_DIE = "#d9d9d9", "#257de0"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def note(msg):
    print(f"  - skipped: {msg}")


def read_rows(path):
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean_row(path):
    rows = read_rows(path)
    if not rows:
        return None
    for r in rows:
        if r["category"] == "MEAN":
            return r
    return None


def fnum(v):
    try:
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def style_axis(ax, xmax=100):
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def hbar(ax, labels, values, colors, fmt="{:.1f}%", err=None):
    y = np.arange(len(labels))
    err = list(err) if err is not None else [0.0] * len(values)
    ax.barh(y, values, height=0.62, color=colors)
    for yi, v, e in zip(y, values, err):
        label = fmt.format(v) + (f" ± {e:.1f}" if e > 0 else "")
        ax.text(v + 1, yi, label, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()


# --------------------------------------------------------------------------- charts
def chart_mvtec_ad():
    runs = [  # (results folder, label, own?)
        ("autoencoder", "Autoencoder", True),
        ("winclip", "WinCLIP (zero-shot)", False),
        ("efficient_ad", "EfficientAD", False),
        ("patchcore", "PatchCore WRN-50 @224", True),
        ("patchcore_dinov2s", "PatchCore DINOv2 @448", True),
        ("patchcore_wrn448", "PatchCore WRN-50 @448", True),
        ("dinomaly", "Dinomaly", False),
    ]
    data = []
    for folder, label, own in runs:
        r = mean_row(RES / folder / "results.csv")
        if r is None:
            note(f"{folder}/results.csv not found")
            continue
        data.append((label, 100 * fnum(r["image_auroc"]), 100 * (fnum(r.get("au_pro")) or 0), own))
    if len(data) < 2:
        return note("not enough MVTec AD results for mvtec_ad_comparison.png")
    data.sort(key=lambda d: -d[1])   # best first (top)
    labels = [d[0] for d in data]
    colors = [OWN if d[3] else LIB for d in data]

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(data) + 1.6), sharey=True)
    for ax, idx, title in ((axes[0], 1, "Image AUROC (is the part defective?)"),
                           (axes[1], 2, "AU-PRO (where is the defect?)")):
        hbar(ax, labels, [d[idx] for d in data], colors)
        style_axis(ax, xmax=108)
        ax.set_title(title, loc="left")
        ax.set_xlabel("%  (mean over 15 categories)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=OWN), plt.Rectangle((0, 0), 1, 1, color=LIB)]
    fig.legend(handles, ["own implementation", "Anomalib (scored with own metrics)"],
               loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("MVTec AD: 7 methods, 5 families", x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "mvtec_ad_comparison.png", dpi=150)
    plt.close(fig)
    print("  + mvtec_ad_comparison.png")


def chart_mvtec_ad2():
    pc, dm = read_rows(RES / "patchcore_ad2_aspect" / "results.csv"), read_rows(RES / "dinomaly_ad2" / "results.csv")
    if not pc or not dm:
        return note("MVTec AD 2 results not found")
    pcd = {r["category"]: r for r in pc if r["category"] != "MEAN"}
    dmd = {r["category"]: r for r in dm if r["category"] != "MEAN"}
    cats = [c for c in pcd if c in dmd]
    if not cats:
        return note("no common MVTec AD 2 categories")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    y = np.arange(len(cats))
    h = 0.36
    for ax, key, title in ((axes[0], "image_auroc", "Image AUROC"), (axes[1], "au_pro", "AU-PRO")):
        a = [100 * fnum(pcd[c][key]) for c in cats]
        b = [100 * fnum(dmd[c][key]) for c in cats]
        # no invert_yaxis here: the two panels share the y axis, so inverting each would cancel out
        top, bottom = y + h / 2 + 0.01, y - h / 2 - 0.01
        ax.barh(top, a, height=h, color=OWN)
        ax.barh(bottom, b, height=h, color=LIB)
        for yi, v in list(zip(top, a)) + list(zip(bottom, b)):
            ax.text(v + 1, yi, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(y, cats)
        style_axis(ax, xmax=108)
        ax.set_title(title, loc="left")
        ax.set_xlabel("%  (test_public split)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=OWN), plt.Rectangle((0, 0), 1, 1, color=LIB)]
    fig.legend(handles, ["PatchCore WRN-50, aspect ratio kept (own)", "Dinomaly (Anomalib defaults)"],
               loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("MVTec AD 2: the ranking flips on harder data", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "mvtec_ad2_comparison.png", dpi=150)
    plt.close(fig)
    print("  + mvtec_ad2_comparison.png")


def chart_wafer_strategies():
    rows = read_rows(RES / "wafer" / "summary.csv")
    if not rows:
        return note("results/wafer/summary.csv not found")
    last = {}
    for r in rows:
        last[r["tag"]] = r  # keep the latest row per tag
    groups = [  # (label, tag prefix or exact tags)
        ("CNN, cross-entropy", ["ce"]),
        ("CNN, focal loss", ["focal"]),
        ("CNN, class-weighted loss", ["weighted"]),
        ("CNN, weighted + augmentation", ["weighted_aug"]),
        ("ResNet-18, balanced + augmentation", ["resnet_balanced_aug"]),
        ("CNN, balanced sampling + augmentation", ["balanced_aug", "balanced_aug_s1", "balanced_aug_s2"]),
    ]
    labels, vals, errs = [], [], []
    for label, tags in groups:
        v = [100 * fnum(last[t]["macro_f1"]) for t in tags if t in last and fnum(last[t]["macro_f1"]) is not None]
        if not v:
            continue
        labels.append(label + (f"  ({len(v)} seeds)" if len(v) > 1 else ""))
        vals.append(float(np.mean(v)))
        errs.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    if len(vals) < 2:
        return note("not enough wafer runs for wafer_strategies.png")

    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(vals) + 1.5))
    best = int(np.argmax(vals))
    colors = [OWN if i == best else "#9dc8f7" for i in range(len(vals))]
    hbar(ax, labels, vals, colors, err=[e if e > 0 else 0 for e in errs])
    style_axis(ax, xmax=100)
    ax.set_xlabel("test macro-F1, %  (official lot-disjoint test set, 118,595 wafers)")
    ax.set_title("WM-811K: handling a 680:1 class imbalance", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "wafer_strategies.png", dpi=150)
    plt.close(fig)
    print("  + wafer_strategies.png")


def chart_wafer_examples():
    path = Path("data/wm811k/wm811k_64.npz")
    if not path.exists():
        return note(f"{path} not found")
    d = np.load(path)
    X, y, split = d["X_lab"], d["y_lab"], d["split"]
    classes = [str(c) for c in d["classes"]]
    rng = np.random.default_rng(3)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["white", GOOD_DIE, DEFECT_DIE])

    fig, axes = plt.subplots(1, len(classes), figsize=(1.45 * len(classes), 1.9))
    for ax, c in zip(axes, range(len(classes))):
        idx = np.where((y == c) & (split == "test"))[0]
        if len(idx):
            ax.imshow(X[rng.choice(idx)], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(classes[c], fontsize=9, fontweight="normal", color=TEXT)
        ax.axis("off")
    fig.suptitle("One test wafer per class (grey = good die, blue = defective die)", x=0.01, ha="left",
                 fontsize=10, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "wafer_examples.png", dpi=150)
    plt.close(fig)
    print("  + wafer_examples.png")


# ----------------------------------------------------------------------- copies
def copy_first(patterns, dest):
    for pat in patterns:
        hits = sorted(Path().glob(pat))
        if hits:
            shutil.copy(hits[0], OUT / dest)
            print(f"  + {dest}  (from {hits[0]})")
            return
    note(f"{dest}: none of {patterns} found")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"writing figures to {OUT}/")
    chart_mvtec_ad()
    chart_mvtec_ad2()
    chart_wafer_strategies()
    chart_wafer_examples()
    copy_first([f"results/patchcore/examples/{c}/detected_*.png" for c in ("hazelnut", "screw", "carpet", "bottle")],
               "heatmap_example.png")
    copy_first(["results/patchcore_ad2_aug/examples/can/false_alarm_*.png",
                "results/patchcore_ad2_aspect/examples/can/false_alarm_*.png"], "can_failure.png")
    copy_first(["results/wafer/balanced_aug/confusion.png"], "wafer_confusion.png")
    print("done. Open docs/img/ to check the images, then commit the folder.")


if __name__ == "__main__":
    main()
