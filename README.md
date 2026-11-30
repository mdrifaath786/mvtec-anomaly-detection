# Industrial Defect Detection with Unsupervised Learning

Detecting and localising manufacturing defects **using only images of good products**, the usual situation on a real production line, where defects are rare and you can't know in advance what they'll look like.

> **Status:** Phase 1 done (PatchCore from scratch vs autoencoder on MVTec AD).
> Phase 2 in progress: foundation-model backbones (DINOv2), recent methods (EfficientAD, Dinomaly, zero-shot WinCLIP) and the harder MVTec AD 2 benchmark.
> Next: semiconductor wafer maps (WM-811K) → deployment.

<!-- After running, replace this with your best image from results/patchcore/examples/ -->
<!-- ![example](docs/example.png) -->

## Results (MVTec AD, 15 categories, mean)

| Method | Image AUROC | Pixel AUROC | AU-PRO | Best F1 | ms / image* |
|---|---|---|---|---|---|
| Conv. autoencoder (baseline) | 81.0% | 87.1% | 71.3% | 0.890 | 4.6 |
| **PatchCore, WRN-50, 10% coreset** | **98.8%** | **97.9%** | **90.3%** | **0.982** | 18.1 |
| PatchCore, 1% coreset | 98.8% | 97.7% | 89.4% | 0.981 | 10.7 |

\*Inference on an RTX 5050 Laptop GPU, batch size 8, 224×224 input.

**Few-shot study (PatchCore, mean image AUROC vs number of good training images)**

| 1 | 5 | 10 | 50 | full (60–391) |
|---|---|---|---|---|
| 83.8% | 89.2% | 90.3% | 96.8% | 98.8% |

**Key findings**
- PatchCore beats the reconstruction baseline by **+17.8 points** image AUROC. The autoencoder is near chance on `cable` (51.7%) and `screw` (59.7%) because it reconstructs defects too well, though it does well on the regular `grid` texture.
- Shrinking the memory bank from 10% to 1% makes inference **~41% faster** with no loss in image AUROC and only −0.9 AU-PRO.
- With a **single** good image, PatchCore (83.8%) already outperforms the fully trained autoencoder (81.0%); 50 images get within 2 points of the full result.
- Hardest categories: `pill` (94.5%), `screw` (95.9%), `capsule` (97.5%): small objects with subtle defects, and screws appear in random orientations, so the memory bank needs many examples (screw drops to 77% with 50 images). Textures (leather, carpet, tile, wood) stay at ≥98% even with 10 images.

_Caveats: "best F1" uses the threshold that maximises F1 on the test set, so it is an optimistic operating point. Few-shot runs use the first N images, single seed._

## Phase 2: newer methods and a harder benchmark (in progress)

**Question:** do foundation models and post-2023 methods beat a well-implemented PatchCore, and does anything still work on the much harder MVTec AD 2?

| Family | Method | Implementation |
|---|---|---|
| Memory bank + CNN | PatchCore, WideResNet-50 | own (Phase 1) |
| Memory bank + foundation model | PatchCore, **DINOv2** ViT-S/14, cosine distance | own (`--backbone dinov2_vits14`) |
| Knowledge distillation, built for speed | **EfficientAD** | Anomalib, scored with own metrics |
| Foundation-model reconstruction (SOTA 2025) | **Dinomaly** | Anomalib, scored with own metrics |
| Zero-shot vision-language | **WinCLIP** (no training images) | Anomalib, scored with own metrics |

Datasets: MVTec AD (15 categories) and **MVTec AD 2** (2025; 8 harder categories with small defects and lighting changes). On MVTec AD 2 only the `test_public` split has ground truth, so results are local estimates, not official leaderboard scores.

_Results table: generate with `python compare.py --per_category` once runs finish._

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
run.py              train + evaluate (own methods), writes results/<tag>/results.csv
run_anomalib.py     EfficientAD / Dinomaly / WinCLIP via Anomalib, scored with src/metrics.py
compare.py          one comparison table from every results.csv
app.py              Gradio demo (upload image -> verdict + heatmap)
colab_phase1.ipynb  run everything on a free Colab GPU
src/
  data.py           MVTec AD + MVTec AD 2 loaders
  patchcore.py      PatchCore from scratch (CNN or DINOv2 backbone)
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

**Phase 2, own pipeline** (same environment as Phase 1):
```bash
# PatchCore with a DINOv2 backbone (input must be a multiple of 14)
python run.py --backbone dinov2_vits14 --distance cosine --resize 512 --crop 448 --tag patchcore_dinov2s --data_root data/mvtec_ad
# MVTec AD 2 (whole image resized to 448x448, public test split)
python run.py --dataset mvtec_ad2 --data_root data/mvtec_ad2 --coreset_ratio 0.01 --tag patchcore_ad2
python compare.py --per_category
```

**Phase 2, Anomalib models** (separate Python 3.12 environment, because Anomalib doesn't support 3.13 yet):
```bash
py -3.12 -m venv .venv-anomalib
.venv-anomalib\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-anomalib.txt
python run_anomalib.py --model winclip      --data_root data/mvtec_ad        # zero-shot
python run_anomalib.py --model efficient_ad --data_root data/mvtec_ad        # 10k steps/category
python run_anomalib.py --model dinomaly     --data_root data/mvtec_ad        # 5k steps/category
```
Training budgets are shorter than in the papers (EfficientAD: 70k steps) to fit a laptop GPU; this is reported alongside the results.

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
