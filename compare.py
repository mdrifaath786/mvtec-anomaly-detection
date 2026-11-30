"""Collect the MEAN row of every results/**/results.csv into one comparison table.

  python compare.py                 # prints a markdown table, writes results/comparison.md
  python compare.py --per_category  # also a per-category image-AUROC table
"""
import argparse
import csv
from pathlib import Path

METRICS = [("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"), ("au_pro", "AU-PRO"),
           ("best_f1", "Best F1"), ("ms_per_image", "ms/img"), ("fit_seconds", "Fit s/cat")]


def load(root):
    runs = {}
    for f in sorted(Path(root).rglob("results.csv")):
        if "anomalib_runs" in f.parts:
            continue
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        name = str(f.parent.relative_to(root)).replace("\\", "/")
        runs[name] = {r["category"]: r for r in rows}
    return runs


def fmt(v, key):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "-"
    if x != x:  # NaN
        return "-"
    if key in ("image_auroc", "pixel_auroc", "au_pro"):
        return f"{100 * x:.1f}%"
    if key == "best_f1":
        return f"{x:.3f}"
    return f"{x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--per_category", action="store_true")
    args = ap.parse_args()

    runs = load(args.root)
    if not runs:
        raise SystemExit(f"No results.csv found under {args.root}/")

    lines = ["| Run | Categories | " + " | ".join(h for _, h in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for name, rows in runs.items():
        mean = rows.get("MEAN", {})
        n = len([c for c in rows if c != "MEAN"])
        lines.append(f"| {name} | {n} | " + " | ".join(fmt(mean.get(k), k) for k, _ in METRICS) + " |")

    if args.per_category:
        cats = sorted({c for rows in runs.values() for c in rows if c != "MEAN"})
        names = list(runs)
        lines += ["", "**Image AUROC per category**", "",
                  "| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for c in cats:
            lines.append(f"| {c} | " + " | ".join(fmt(runs[n].get(c, {}).get("image_auroc"), "image_auroc")
                                                   for n in names) + " |")

    table = "\n".join(lines)
    print(table)
    out = Path(args.root) / "comparison.md"
    out.write_text(table + "\n", encoding="utf-8")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
