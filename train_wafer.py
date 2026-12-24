"""Phase 3, step 2: wafer-map defect pattern classification (WM-811K, 9 classes).

Run prepare_wm811k.py first. Examples:
  python train_wafer.py --tag ce                                   # plain cross-entropy baseline
  python train_wafer.py --loss weighted --tag weighted             # class-weighted loss
  python train_wafer.py --loss focal --tag focal                   # focal loss
  python train_wafer.py --loss weighted --augment --tag weighted_aug
  python train_wafer.py --sampler balanced --augment --tag balanced_aug
  python train_wafer.py --model resnet18 --loss weighted --augment --tag resnet_weighted_aug

The whole dataset is kept on the GPU as uint8 (it is small), so no DataLoader workers are
needed, which avoids the Windows multiprocessing overhead seen in earlier phases.
Model selection uses a stratified 10% validation split of the TRAIN set (macro-F1); the
official test split is evaluated once, with the selected checkpoint.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import (balanced_accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)


# ----------------------------------------------------------------------------- models
def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class WaferCNN(nn.Module):
    """Small VGG-style CNN: 2x64x64 -> 9 classes (~1.2M parameters)."""

    def __init__(self, n_classes, in_ch=2):
        super().__init__()
        self.features = nn.Sequential(_block(in_ch, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, n_classes):
    if name == "cnn":
        return WaferCNN(n_classes)
    if name == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(weights=None, num_classes=n_classes)
        m.conv1 = nn.Conv2d(2, 64, 3, 1, 1, bias=False)   # 64x64 input: keep resolution early
        m.maxpool = nn.Identity()
        return m
    raise ValueError(name)


# ------------------------------------------------------------------------------ data
def to_input(x_uint8):
    """(B,64,64) uint8 with 0=no die, 1=good, 2=defect -> (B,2,64,64): [wafer mask, defect mask]."""
    x = x_uint8.long()
    return torch.stack([(x > 0).float(), (x == 2).float()], dim=1)


def augment(x):
    """Random 90-degree rotation + horizontal flip per sample. Wafer defect patterns keep
    their class under these symmetries (a Scratch rotated is still a Scratch)."""
    k = torch.randint(0, 4, (x.shape[0],), device=x.device)
    out = x.clone()
    for r in range(1, 4):
        sel = k == r
        if sel.any():
            out[sel] = torch.rot90(x[sel], r, dims=(2, 3))
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def lot_split(lots, frac, seed):
    """Hold out whole production lots (about `frac` of the samples) for validation, so
    validation wafers never share a lot with training wafers, like the official test set."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(lots)
    rng.shuffle(uniq)
    sizes = {l: n for l, n in zip(*np.unique(lots, return_counts=True))}
    target, chosen, n = frac * len(lots), set(), 0
    for l in uniq:
        if n >= target:
            break
        chosen.add(l)
        n += sizes[l]
    is_val = np.isin(lots, list(chosen))
    return np.where(~is_val)[0], np.where(is_val)[0]


def stratified_split(y, frac, seed):
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        val.extend(idx[:max(1, int(round(len(idx) * frac)))])
    val = np.array(sorted(val))
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, val


# ------------------------------------------------------------------------------ loss
class FocalLoss(nn.Module):
    """Lin et al. 2017: down-weights easy examples so rare, hard classes drive learning."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


# ------------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict_proba(model, X, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(to_input(X[i:i + bs])).float(), 1).cpu())
    return torch.cat(out).numpy()


def predict(model, X, bs=512):
    return predict_proba(model, X, bs).argmax(1)


def em_prior_adjust(probs, train_prior, iters=200, tol=1e-7):
    """Saerens, Latinne & Decaestecker (2002): estimate the class prior of an UNLABELLED set
    by EM and re-weight the posteriors to it. Corrects 'prior shift' (here: train 68% none,
    test 93% none) without using any test labels."""
    p_tr = np.asarray(train_prior, dtype=np.float64)
    p_te = p_tr.copy()
    for _ in range(iters):
        adj = probs * (p_te / p_tr)
        adj /= adj.sum(1, keepdims=True)
        new = adj.mean(0)
        if np.abs(new - p_te).max() < tol:
            p_te = new
            break
        p_te = new
    adj = probs * (p_te / p_tr)
    return adj / adj.sum(1, keepdims=True), p_te


def prior_adjust(probs, train_prior, target_prior):
    adj = probs * (np.asarray(target_prior) / np.asarray(train_prior))
    return adj / adj.sum(1, keepdims=True)


def metrics(y_true, y_pred, classes):
    none_idx = classes.index("none")
    defect = [i for i in range(len(classes)) if i != none_idx]
    rep = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
                                output_dict=True, zero_division=0)
    true_def, pred_def = y_true != none_idx, y_pred != none_idx
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "defect_macro_f1": float(f1_score(y_true, y_pred, labels=defect, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        # binary view: does the model notice that a wafer is defective at all?
        "defect_detection_recall": float((pred_def & true_def).sum() / max(1, true_def.sum())),
        "defect_detection_precision": float((pred_def & true_def).sum() / max(1, pred_def.sum())),
        "per_class": {c: {k: round(v, 4) for k, v in rep[c].items()} for c in classes},
    }


def plot_confusion(y_true, y_pred, classes, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return cm


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wm811k/wm811k_64.npz")
    ap.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    ap.add_argument("--loss", choices=["ce", "weighted", "focal"], default="ce")
    ap.add_argument("--sampler", choices=["random", "balanced"], default="random",
                    help="balanced: sample each class equally often (oversamples rare classes)")
    ap.add_argument("--augment", action="store_true", help="random 90-degree rotations + flips")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_batch_size", type=int, default=None,
                    help="maps per inference batch (default 512 for cnn, 128 for resnet18). Large "
                         "batches with ResNet-18 at 64x64 overflow an 8 GB GPU and Windows then "
                         "silently spills to system RAM, slowing everything ~100x.")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--val_split", choices=["random", "lot"], default="lot",
                    help="lot: validation = held-out production lots (honest); random: stratified random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/wafer")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.eval_batch_size is None:
        args.eval_batch_size = 128 if args.model == "resnet18" else 512
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = args.tag or f"{args.model}_{args.loss}_{args.sampler}{'_aug' if args.augment else ''}"
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.data)
    classes = [str(c) for c in d["classes"]]
    X, y, split = d["X_lab"], d["y_lab"], d["split"]
    tr_all, te = np.where(split == "train")[0], np.where(split == "test")[0]
    if args.val_split == "lot":
        if "lot" not in d.files:
            raise SystemExit("This .npz has no lot names. Re-run prepare_wm811k.py (updated version).")
        tr_rel, va_rel = lot_split(d["lot"][tr_all], args.val_frac, args.seed)
    else:
        tr_rel, va_rel = stratified_split(y[tr_all], args.val_frac, args.seed)
    tr, va = tr_all[tr_rel], tr_all[va_rel]

    Xtr, ytr = torch.from_numpy(X[tr]).to(dev), torch.from_numpy(y[tr]).to(dev)
    Xva, yva = torch.from_numpy(X[va]).to(dev), y[va]
    Xte, yte = torch.from_numpy(X[te]).to(dev), y[te]
    counts = np.bincount(y[tr], minlength=len(classes))
    print(f"device {dev} | {tag} | {args.val_split} validation | "
          f"train {len(tr):,} / val {len(va):,} / test {len(te):,}")
    print("val counts:   " + ", ".join(f"{c} {n}" for c, n in zip(classes, np.bincount(y[va], minlength=len(classes)))))
    print("train counts: " + ", ".join(f"{c} {n}" for c, n in zip(classes, counts)))

    # inverse-frequency class weights, normalised so the average weight is 1
    w = torch.tensor(len(tr) / (len(classes) * counts.clip(min=1)), dtype=torch.float32, device=dev)
    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss()
    elif args.loss == "weighted":
        criterion = nn.CrossEntropyLoss(weight=w)
    else:
        criterion = FocalLoss(gamma=2.0)

    model = build_model(args.model, len(classes)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(tr) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch)
    sample_w = (1.0 / torch.tensor(counts, dtype=torch.float32, device=dev))[ytr]

    best_f1, best_state, history = -1.0, None, []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.sampler == "balanced":
            order = torch.multinomial(sample_w, steps_per_epoch * args.batch_size, replacement=True)
        else:
            order = torch.randperm(len(tr), device=dev)[:steps_per_epoch * args.batch_size]
        total = 0.0
        for idx in order.view(steps_per_epoch, args.batch_size):
            xb = to_input(Xtr[idx])
            if args.augment:
                xb = augment(xb)
            loss = criterion(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        va_pred = predict(model, Xva, args.eval_batch_size)
        va_f1 = f1_score(yva, va_pred, labels=np.unique(yva), average="macro", zero_division=0)
        history.append({"epoch": epoch, "loss": total / steps_per_epoch, "val_macro_f1": va_f1})
        flag = ""
        if va_f1 > best_f1:
            best_f1, flag = va_f1, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:>2}/{args.epochs} | loss {total / steps_per_epoch:.4f} | val macro-F1 {va_f1:.4f}{flag}")
    train_s = time.perf_counter() - t0

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "classes": classes, "args": vars(args)}, out_dir / "model.pt")
    t0 = time.perf_counter()
    te_prob = predict_proba(model, Xte, args.eval_batch_size)
    ms_per_map = 1000 * (time.perf_counter() - t0) / len(te)
    te_pred = te_prob.argmax(1)

    # The prior the model implicitly learned: class frequencies for plain CE / focal,
    # roughly uniform when the loss or the sampler rebalances classes.
    if args.loss == "weighted" or args.sampler == "balanced":
        train_prior = np.full(len(classes), 1.0 / len(classes))
    else:
        train_prior = counts / counts.sum()
    em_prob, em_prior = em_prior_adjust(te_prob, train_prior)
    true_prior = np.bincount(yte, minlength=len(classes)) / len(yte)
    oracle_pred = prior_adjust(te_prob, train_prior, true_prior).argmax(1)
    m_em = metrics(yte, em_prob.argmax(1), classes)
    m_oracle = metrics(yte, oracle_pred, classes)

    m = metrics(yte, te_pred, classes)
    m.update(tag=tag, params=n_params, best_val_macro_f1=best_f1, train_seconds=round(train_s, 1),
             ms_per_map=round(ms_per_map, 4), args=vars(args), history=history,
             em_adjusted=m_em, oracle_prior_adjusted=m_oracle,
             train_prior=dict(zip(classes, np.round(train_prior, 4).tolist())),
             em_estimated_test_prior=dict(zip(classes, np.round(em_prior, 4).tolist())),
             true_test_prior=dict(zip(classes, np.round(true_prior, 4).tolist())))
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    plot_confusion(yte, te_pred, classes, out_dir / "confusion.png", f"{tag}  (test, row-normalised)")
    plot_confusion(yte, em_prob.argmax(1), classes, out_dir / "confusion_em.png",
                   f"{tag} + EM prior adjustment (test)")

    print(f"\nTEST  macro-F1 {m['macro_f1']:.4f} | defect-only macro-F1 {m['defect_macro_f1']:.4f} | "
          f"accuracy {m['accuracy']:.4f} | balanced acc {m['balanced_accuracy']:.4f}")
    print(f"      defect detection: recall {m['defect_detection_recall']:.4f}, "
          f"precision {m['defect_detection_precision']:.4f}")
    none_i = classes.index("none")
    print(f"      prior of 'none': train {train_prior[none_i]:.3f} | EM-estimated test {em_prior[none_i]:.3f} "
          f"| true test {true_prior[none_i]:.3f}")
    print(f"      macro-F1: raw {m['macro_f1']:.4f} | EM-adjusted {m_em['macro_f1']:.4f} "
          f"| true-prior (upper bound) {m_oracle['macro_f1']:.4f}")
    print(f"\n{'class':<10} {'prec':>6} {'recall':>6} {'F1':>6} {'F1(EM)':>7} {'n':>7}")
    for c in classes:
        pc, pe = m["per_class"][c], m_em["per_class"][c]
        print(f"{c:<10} {pc['precision']:>6.3f} {pc['recall']:>6.3f} {pc['f1-score']:>6.3f} "
              f"{pe['f1-score']:>7.3f} {int(pc['support']):>7}")

    summary = Path(args.out) / "summary.csv"
    row = {"tag": tag, "model": args.model, "loss": args.loss, "sampler": args.sampler,
           "augment": args.augment, "val_split": args.val_split, "val_macro_f1": round(best_f1, 4),
           "macro_f1": round(m["macro_f1"], 4), "macro_f1_em": round(m_em["macro_f1"], 4),
           "macro_f1_true_prior": round(m_oracle["macro_f1"], 4),
           "defect_macro_f1": round(m["defect_macro_f1"], 4), "accuracy": round(m["accuracy"], 4),
           "balanced_accuracy": round(m["balanced_accuracy"], 4),
           "near_full_f1": m["per_class"]["Near-full"]["f1-score"],
           "train_seconds": round(train_s, 1), "params": n_params}
    new = not summary.exists()
    with open(summary, "a", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wri.writeheader()
        wri.writerow(row)
    print(f"\nsaved -> {out_dir} (metrics.json, confusion.png, model.pt); summary row -> {summary}")


if __name__ == "__main__":
    main()
