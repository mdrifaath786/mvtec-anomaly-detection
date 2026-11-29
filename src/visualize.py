"""Save image / ground truth / heatmap / overlay panels for README and failure analysis."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def save_examples(images, masks, maps, labels, defects, scores, threshold, out_dir, to_rgb, n=6):
    """Saves the n highest-scoring defects, plus the worst misses and false alarms."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels, scores = np.asarray(labels), np.asarray(scores)
    lo, hi = np.percentile(maps, 1), np.percentile(maps, 99.9)

    defect_idx = np.where(labels == 1)[0]
    good_idx = np.where(labels == 0)[0]
    picks = {
        "detected": defect_idx[np.argsort(-scores[defect_idx])][:n],
        "missed": [i for i in defect_idx[np.argsort(scores[defect_idx])][:3] if scores[i] < threshold],
        "false_alarm": [i for i in good_idx[np.argsort(-scores[good_idx])][:3] if scores[i] >= threshold],
    }
    for kind, idxs in picks.items():
        for i in idxs:
            rgb = to_rgb(images[i]).permute(1, 2, 0).numpy()
            heat = np.clip((maps[i] - lo) / (hi - lo + 1e-12), 0, 1)
            fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
            ax[0].imshow(rgb); ax[0].set_title(f"{defects[i]}")
            ax[1].imshow(masks[i], cmap="gray"); ax[1].set_title("ground truth")
            ax[2].imshow(heat, cmap="jet", vmin=0, vmax=1); ax[2].set_title(f"score {scores[i]:.2f}")
            ax[3].imshow(rgb); ax[3].imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax[3].set_title(f"overlay ({kind.replace('_', ' ')})")
            for a in ax:
                a.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{kind}_{i:03d}_{defects[i]}.png", dpi=110)
            plt.close(fig)
