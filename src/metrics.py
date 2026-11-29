"""Evaluation metrics for anomaly detection.

- image AUROC : can the image score separate good vs defective images?
- pixel AUROC : can the heatmap separate defective vs normal pixels?
- AU-PRO      : per-region overlap, integrated up to 30% FPR. Unlike pixel AUROC
                it weights small and large defects equally (MVTec's main metric).
- best F1     : F1 at the best image-level threshold, i.e. an operating point.
"""
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import precision_recall_curve, roc_auc_score


def image_auroc(labels, scores):
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks, maps):
    return float(roc_auc_score(masks.ravel().astype(np.uint8), maps.ravel()))


def best_f1(labels, scores):
    """Returns (best F1, threshold, precision, recall) at the F1-optimal threshold."""
    p, r, t = precision_recall_curve(labels, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.argmax(f1[:-1])) if len(t) else 0
    return float(f1[i]), float(t[i]), float(p[i]), float(r[i])


def au_pro(masks, maps, num_thresholds=200, fpr_limit=0.3):
    """masks: (N,H,W) bool, maps: (N,H,W) float. Returns normalised AU-PRO in [0,1]."""
    masks = masks.astype(bool)
    labeled = [label(m)[0] for m in masks]
    region_sizes = [np.bincount(l.ravel())[1:] for l in labeled]
    if sum(len(s) for s in region_sizes) == 0:
        return float("nan")

    neg = ~masks
    n_neg = neg.sum()
    thresholds = np.linspace(maps.max(), maps.min(), num_thresholds)

    fprs, pros = [], []
    for t in thresholds:
        pred = maps >= t
        fprs.append((pred & neg).sum() / n_neg)
        overlaps = []
        for i, lab in enumerate(labeled):
            if len(region_sizes[i]) == 0:
                continue
            hit = np.bincount(lab[pred[i]], minlength=len(region_sizes[i]) + 1)[1:]
            overlaps.append(hit / region_sizes[i])
        pros.append(np.concatenate(overlaps).mean())

    fprs, pros = np.asarray(fprs), np.asarray(pros)
    # thresholds descend -> fpr ascends. clip the curve at fpr_limit
    keep = fprs <= fpr_limit
    f, p = fprs[keep], pros[keep]
    if len(f) < len(fprs):  # interpolate the point exactly at fpr_limit
        j = int(np.argmax(~keep))
        p_lim = np.interp(fpr_limit, [fprs[j - 1], fprs[j]], [pros[j - 1], pros[j]]) if j > 0 else pros[0]
        f, p = np.append(f, fpr_limit), np.append(p, p_lim)
    return float(np.trapezoid(p, f) / fpr_limit) if hasattr(np, "trapezoid") \
        else float(np.trapz(p, f) / fpr_limit)


def evaluate(labels, scores, masks, maps, with_pro=True):
    labels, scores = np.asarray(labels), np.asarray(scores)
    f1, thr, prec, rec = best_f1(labels, scores)
    out = {
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks, maps),
        "best_f1": f1, "precision": prec, "recall": rec, "threshold": thr,
    }
    if with_pro:
        out["au_pro"] = au_pro(masks, maps)
    return out
