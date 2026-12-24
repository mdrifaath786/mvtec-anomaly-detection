"""Phase 3, step 1: convert WM-811K (LSWMD.pkl) into a compact, fast-loading .npz.

  python prepare_wm811k.py --pkl data/wm811k/LSWMD.pkl --out data/wm811k/wm811k_64.npz

Each wafer map is a 2-D grid: 0 = no die, 1 = good die, 2 = defective die. Maps come in
many sizes, so all are resized to --size x --size with nearest-neighbour sampling (keeps
the 0/1/2 values exact). Output arrays:
  X_lab  (N, S, S) uint8  labelled maps        y_lab (N,) int  class index
  split  (N,)  str        'train' / 'test' (the dataset's own split)
  X_unl  (M, S, S) uint8  random sample of unlabelled maps (for semi-supervised work)
  classes                 class names, index = label
  orig_hw (N, 2)          original map size of each labelled map
  lot    (N,)  str        production lot of each labelled map (for lot-grouped validation)
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]


def load_lswmd(path):
    """LSWMD.pkl was written with pandas 0.x; try progressively more forgiving loaders."""
    import pandas as pd
    try:
        return pd.read_pickle(path)
    except Exception as e:  # noqa: BLE001
        print(f"pd.read_pickle failed ({type(e).__name__}: {e}); trying compatibility loader...")

    import pandas.core.indexes as indexes
    import pandas.core.indexes.base as base
    sys.modules.setdefault("pandas.indexes", indexes)
    sys.modules.setdefault("pandas.indexes.base", base)

    renames = {
        ("pandas.indexes.base", "Index"): pd.Index,
        ("pandas.indexes.numeric", "Int64Index"): pd.Index,
        ("pandas.core.indexes.numeric", "Int64Index"): pd.Index,
        ("pandas.indexes.range", "RangeIndex"): pd.RangeIndex,
    }

    class CompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in renames:
                return renames[(module, name)]
            if module.startswith("pandas.indexes"):
                module = module.replace("pandas.indexes", "pandas.core.indexes", 1)
            return super().find_class(module, name)

    with open(path, "rb") as f:
        return CompatUnpickler(f, encoding="latin1").load()


def scalar_label(v):
    """failureType / trianTestLabel are stored as [] or [['Center']] style arrays."""
    a = np.asarray(v, dtype=object)
    return str(a.ravel()[0]) if a.size else None


def resize_nearest(m, size):
    h, w = m.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return m[rows][:, cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="data/wm811k/LSWMD.pkl")
    ap.add_argument("--out", default="data/wm811k/wm811k_64.npz")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--n_unlabeled", type=int, default=100_000, help="random unlabelled maps to keep")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"loading {args.pkl} (2 GB; needs several GB of RAM, may take a few minutes)...")
    df = load_lswmd(args.pkl)
    print(f"loaded {len(df):,} wafer maps; columns: {list(df.columns)}")

    # the dataset spells the split column 'trianTestLabel' (sic)
    split_col = "trianTestLabel" if "trianTestLabel" in df.columns else "trainTestLabel"
    labels = [scalar_label(v) for v in tqdm(df["failureType"], desc="labels")]
    splits = [scalar_label(v) for v in df[split_col]]
    maps = df["waferMap"].values
    lots_all = df["lotName"].tolist() if "lotName" in df.columns else None
    del df

    lab_idx = [i for i, l in enumerate(labels) if l in CLASSES]
    unl_idx = [i for i, l in enumerate(labels) if l is None]
    other = sorted({l for l in labels if l is not None and l not in CLASSES})
    if other:
        print(f"warning: unexpected labels ignored: {other}")

    cls_to_i = {c: i for i, c in enumerate(CLASSES)}
    X_lab = np.zeros((len(lab_idx), args.size, args.size), np.uint8)
    y_lab = np.zeros(len(lab_idx), np.int64)
    split = np.empty(len(lab_idx), dtype="<U5")
    orig_hw = np.zeros((len(lab_idx), 2), np.int32)
    lot = np.array([str(lots_all[i]) if lots_all is not None else "" for i in lab_idx], dtype=str)
    for j, i in enumerate(tqdm(lab_idx, desc="labelled")):
        m = np.asarray(maps[i], dtype=np.uint8)
        X_lab[j] = resize_nearest(m, args.size)
        orig_hw[j] = m.shape
        y_lab[j] = cls_to_i[labels[i]]
        split[j] = "train" if (splits[i] or "").lower().startswith("train") else "test"

    rng = np.random.default_rng(args.seed)
    pick = rng.choice(unl_idx, size=min(args.n_unlabeled, len(unl_idx)), replace=False)
    X_unl = np.zeros((len(pick), args.size, args.size), np.uint8)
    for j, i in enumerate(tqdm(pick, desc="unlabelled sample")):
        X_unl[j] = resize_nearest(np.asarray(maps[i], dtype=np.uint8), args.size)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X_lab=X_lab, y_lab=y_lab, split=split, X_unl=X_unl,
                        classes=np.array(CLASSES), orig_hw=orig_hw, lot=lot)

    print(f"\nsaved -> {args.out}")
    print(f"labelled: {len(lab_idx):,} | unlabelled total: {len(unl_idx):,} (kept {len(pick):,})")
    print(f"\n{'class':<10} {'train':>8} {'test':>8} {'share':>7}")
    for c, name in enumerate(CLASSES):
        tr = int(((y_lab == c) & (split == "train")).sum())
        te = int(((y_lab == c) & (split == "test")).sum())
        print(f"{name:<10} {tr:>8,} {te:>8,} {100 * (tr + te) / len(y_lab):>6.2f}%")
    tr_lots, te_lots = set(lot[split == "train"]), set(lot[split == "test"])
    print(f"lots: train {len(tr_lots):,}, test {len(te_lots):,}, in both {len(tr_lots & te_lots):,}")
    print(f"map sizes: min {orig_hw.min(0).tolist()}, median {np.median(orig_hw, 0).astype(int).tolist()}, "
          f"max {orig_hw.max(0).tolist()}")


if __name__ == "__main__":
    main()
