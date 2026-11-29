# Industrial Defect Detection with Unsupervised Learning

Detecting and localising manufacturing defects **using only images of good products**, the usual situation on a real production line, where defects are rare and you can't know in advance what they'll look like.

> **Status:** Phase 1 of 4: PatchCore (implemented from scratch) vs an autoencoder baseline on MVTec AD.
> Next: EfficientAD / DINOv2 / zero-shot CLIP on MVTec AD 2 → semiconductor wafer maps (WM-811K) → deployment.

<!-- After running, replace this with your best image from results/patchcore/examples/ -->
<!-- ![example](docs/example.png) -->

## Results (MVTec AD, 15 categories, mean)

| Method | Image AUROC | Pixel AUROC | AU-PRO | Best F1 | ms / image |
|---|---|---|---|---|---|
| Conv. autoencoder (baseline) | _fill in_ | | | | |
| PatchCore, WRN-50, 10% coreset | _fill in_ | | | | |
| PatchCore, 1% coreset | _fill in_ | | | | |

**Few-shot study (PatchCore, image AUROC vs number of good training images)**

| 1 | 5 | 10 | 50 | full |
|---|---|---|---|---|
| | | | | |

_Fill these in from `results/*/results.csv`. Add 2–3 sentences of failure analysis from `per_defect.json` and the `missed_*` / `false_alarm_*` images, e.g. which defect types are hardest and why._

## How it works

**PatchCore** ([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)), see `src/patchcore.py`:
1. Pass good images through an ImageNet-pretrained WideResNet-50 and take mid-level features (layer2 + layer3). These capture local texture and shape without being too ImageNet-specific.
2. Average each feature with its 3×3 neighbours, align resolutions and concatenate → one 1024-d embedding per image patch.
3. Store all patch embeddings from good images in a **memory bank**.
4. Shrink it with **greedy k-center coreset subsampling** (keeps ~10% of patches while still covering the feature space; random projection makes it fast).
5. At test time each patch is scored by its **distance to the nearest normal patch**. Max over patches = image score; upsampled + Gaussian-smoothed scores = defect heatmap.

**Autoencoder baseline**, see `src/autoencoder.py`: learns to reconstruct good images; reconstruction error is the anomaly map. It's included to show *why* the naive approach is weaker: autoencoders generalise well enough to reconstruct many defects too.

**Metrics**, see `src/metrics.py`: image AUROC, pixel AUROC, AU-PRO (MVTec's region-level metric, integrated to 30% FPR), and F1 / precision / recall at the best threshold (a realistic operating point).

## Project structure

```
run.py              train + evaluate, writes results/<method>/results.csv
app.py              Gradio demo (upload image -> verdict + heatmap)
colab_phase1.ipynb  run everything on a free Colab GPU
src/
  data.py           MVTec AD loader
  patchcore.py      PatchCore from scratch
  autoencoder.py    reconstruction baseline
  metrics.py        AUROC, AU-PRO, F1
  visualize.py      detection / miss / false-alarm panels
```

## Running it

**1. Get the dataset.** Download MVTec AD from the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) (free, requires agreeing to the CC BY-NC-SA 4.0 licence; about 5 GB). Extract so you have `data/mvtec_ad/bottle/`, `data/mvtec_ad/cable/`, ...

**2a. Google Colab (recommended, free GPU).** Upload this folder as a zip plus the dataset `.tar.xz` to Google Drive, open `colab_phase1.ipynb` in Colab, set the runtime to T4 GPU and run the cells top to bottom.

**2b. Local machine with an NVIDIA GPU.**
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # install the CUDA build of torch first if needed
python run.py --method patchcore --data_root data/mvtec_ad --categories bottle   # smoke test
python run.py --method patchcore --data_root data/mvtec_ad --save_model
python run.py --method autoencoder --data_root data/mvtec_ad
python app.py --models results/patchcore/models
```
PatchCore runs on CPU too, but coreset selection is slow there. Use `--coreset_ratio 0.01` to speed it up.

**Useful flags:** `--categories screw pill`, `--coreset_ratio 0.01`, `--n_train 10` (few-shot), `--backbone resnet18`, `--no_pro`, `--num_vis 0`.

## Outputs

```
results/patchcore/
  results.csv          per-category metrics + MEAN row
  per_defect.json      image AUROC per defect type (for failure analysis)
  examples/<category>/ detected_*.png, missed_*.png, false_alarm_*.png
  models/<category>.pt memory bank + threshold (with --save_model)
```

## Dataset licence

MVTec AD is © MVTec Software GmbH, licensed CC BY-NC-SA 4.0 (non-commercial). Don't commit the dataset to GitHub; it's in `.gitignore`.
