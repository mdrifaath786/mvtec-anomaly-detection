# Industrial Defect Detection: from product surfaces to semiconductor wafers

Finding manufacturing defects when defective examples are rare: **unsupervised anomaly detection** on product images (MVTec AD, MVTec AD 2) and **imbalanced defect-pattern classification** on 173K real semiconductor wafer maps (WM-811K). Built and benchmarked on a single 8 GB laptop GPU.

![PatchCore heatmap](docs/img/heatmap_example.png)

## Highlights

- **PatchCore implemented from scratch** (memory bank, greedy coreset, nearest-neighbour scoring): **99.1% image AUROC / 94.1% AU-PRO** on MVTec AD, trained on defect-free images only.
- **Benchmarked 7 methods across 5 families**, incl. 2024–25 methods Dinomaly and EfficientAD and zero-shot WinCLIP, all scored with one evaluation pipeline. Ablations showed **input resolution, not the foundation-model backbone, drove most of the localisation gain**.
- **On the harder MVTec AD 2 the ranking flips:** aspect-ratio-preserving PatchCore beat Dinomaly (76.5% vs 71.4% image AUROC). Controlled experiments traced a total failure on reflective cans to **specular highlights and lighting/position shift**.
- **Wafer maps (WM-811K, 680:1 class imbalance in training):** balanced sampling + symmetry augmentation reached **73.8% ± 0.3 macro-F1** on 118,595 wafers from unseen production lots (**+17 points** over cross-entropy). Showed that **validation overstates deployment**: a random split scored 96.8% because wafers from the same lot leak across it, and even lot-held-out validation (91–93%) could not rank the methods.
- **Engineering:** fixed a GPU memory overflow that slowed inference up to 12×, worked around an Anomalib MVTec AD 2 loader bug, resumable long-running benchmarks, and a two-tab Gradio demo.

**Stack:** Python, PyTorch, torchvision, DINOv2, Anomalib, scikit-learn, NumPy, Matplotlib, Gradio

| | |
|---|---|
| ![MVTec AD comparison](docs/img/mvtec_ad_comparison.png) | ![Wafer strategies](docs/img/wafer_strategies.png) |

**Demo:** `python app.py` opens a local web app with two tabs: product defect heatmaps and wafer-pattern classification (see *Running it*).

| Product defect tab | Wafer map tab |
|---|---|
| ![Product demo](docs/img/demo_product.png) | ![Wafer demo](docs/img/demo_wafer.png) |

## Phase 1: PatchCore from scratch vs autoencoder (MVTec AD, 15 categories, mean)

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

## Phase 2: newer methods on MVTec AD

**Question:** do foundation models and post-2023 methods beat a well-implemented PatchCore, and at what cost?

| Method | Family | Implementation | Training images | Image AUROC | Pixel AUROC | AU-PRO | ms / image† | Setup per category |
|---|---|---|---|---|---|---|---|---|
| Conv. autoencoder | reconstruction (pixels) | own | all | 81.0% | 87.1% | 71.3% | 5 | 43 s training |
| WinCLIP | zero-shot vision-language | Anomalib | **none** | 88.1% | 82.4% | 62.0% | ~670‡ | none |
| EfficientAD (10k steps) | student-teacher distillation | Anomalib | all | 93.8% | 94.1% | 83.8% | ~140‡ | ~45 min training |
| PatchCore WRN-50 @224, 1% coreset | memory bank, CNN | own | all | 98.8% | 97.7% | 89.4% | **11** | **20 s** |
| PatchCore WRN-50 @224, 10% coreset | memory bank, CNN | own | all | 98.8% | 97.9% | 90.3% | 18 | 43 s |
| PatchCore DINOv2 ViT-S @448 | memory bank, foundation model | own | all | 98.4% | **98.5%** | 93.9% | 44 | 53 s |
| PatchCore WRN-50 @448 | memory bank, CNN | own | all | 99.1% | 98.0% | 94.1% | 140–300§ | 6 min |
| **Dinomaly (1k steps)** | reconstruction (DINOv2 features) | Anomalib | all | **99.6%** | 98.4% | **95.1%** | ~170‡ | ~19 min training |

†RTX 5050 Laptop GPU (8 GB). ‡Measured through Anomalib's predict loop, including data loading and Windows worker start-up, so not directly comparable with the own-code timings. §Re-measured after fixing a GPU memory overflow; the first run's timings were inflated up to 12×.

Full per-category tables: `results/comparison.md` (generated by `python compare.py --per_category`).

**Key findings**
- **Dinomaly is the most accurate method**: 99.6% image AUROC and 95.1% AU-PRO, with 100% image AUROC on 10 of 15 categories, even with a training budget well below the paper's. It also fixes PatchCore's weakest category, `pill` (99.4% vs 94.5%).
- **But PatchCore is within 0.8 points at a fraction of the cost.** The 1% coreset PatchCore needs no gradient training (~20 s setup vs ~19 min) and runs at ~11 ms/image vs ~170 ms. For a production line that adds products often, that trade-off can matter more than the last point of AUROC.
- **Resolution, not the backbone, drove most of the localisation gain.** Doubling PatchCore's input to 448 px raised AU-PRO from 90.3% to 94.1%. At equal resolution, DINOv2 matches the CNN's accuracy (93.9% vs 94.1% AU-PRO) at roughly 3–7× the speed, but its coarser 14-px patch grid fails on tiny defects (`screw`: 87.0% vs 98.5%).
- **`screw` is the best test of fine detail.** The high-resolution CNN PatchCore is the only method above 98% there, beating Dinomaly (96.8%).
- **Zero-shot works for textures, not for objects.** With *no* training images, WinCLIP reaches 99–100% on carpet, grid, leather and tile, but is at chance on `pill` (50.9%) and weak on `capsule` (66.3%). Overall (88.1%) it beats PatchCore given a single good image (83.8%) and roughly matches PatchCore with 5 images (89.2%).
- **EfficientAD is sensitive to training budget.** With 10k steps (the paper uses 70k) it reached 93.8%, struggling most on `capsule` (77.6%) and `transistor` (83.5%).

_Caveats: single seed per configuration; Anomalib models were trained per category (Dinomaly was designed for one multi-class model) and with shorter schedules than the papers to fit a laptop GPU; Anomalib's score calibration uses the test set, which does not affect AUROC/AU-PRO but does affect its own thresholds._

## Phase 2b: MVTec AD 2, a harder benchmark

![MVTec AD 2 comparison](docs/img/mvtec_ad2_comparison.png)


[MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2) (2025) adds very small defects, high-resolution wide images (e.g. 2232×1024) and test images captured under **changed lighting and object position** (`overexposed`, `underexposed`, `shift_1-3`), while training images are all captured under regular conditions. Three categories were evaluated on the `test_public` split (the only one with ground truth), so these are local estimates, not official leaderboard scores.

| MVTec AD 2 | Image AUROC | Pixel AUROC | AU-PRO |
|---|---|---|---|
| **PatchCore WRN-50, aspect ratio kept (own)** | **76.5%** | **86.9%** | **57.0%** |
| Dinomaly (Anomalib default preprocessing, 1k steps) | 71.4% | 84.3% | 50.4% |

| Category | PatchCore image / AU-PRO | Dinomaly image / AU-PRO |
|---|---|---|
| `can` | 51.9% / **39.1%** | 51.1% / 21.8% |
| `sheet_metal` | **91.2% / 61.8%** | 79.3% / 48.9% |
| `fruit_jelly` | **86.4%** / 70.2% | 83.8% / **80.5%** |

**Diagnosing `can`, a controlled experiment series**

| PatchCore setup on `can` | Image AUROC | Pixel AUROC | AU-PRO | Finding |
|---|---|---|---|---|
| Squash to 448×448 | 50.1% | 74.8% | 26.9% | baseline |
| Keep aspect ratio (448×976) | 51.9% | **81.9%** | 39.1% | resolution matters for localisation (+12 AU-PRO) |
| + shift / brightness augmentation of the memory bank | 52.4% | 79.2% | **39.4%** | simple augmentation does not match the real capture variation |
| + per-pixel calibration on good validation images | 47.6% | 79.2% | 32.4% | validation set covers only regular conditions, so calibration amplifies the shift |

![can failure](docs/img/can_failure.png)
*A good can flagged as defective: the two red blobs are reflections that appear in every image, good or defective, while the real defects are only a few pixels wide.*

A per-condition breakdown (`per_condition.json`) and the heatmaps showed why `can` fails: every image, good or defective, has the same two high-scoring spots (specular reflections on the curved metal), so the image score is set by the reflection, not by the defects, which are only a few pixels wide. Shifted good cans score ~1.4× higher than regular ones regardless of defects.

**Key findings**
- **The ranking flips on the harder benchmark.** Dinomaly was best on MVTec AD (99.6%), but PatchCore with aspect-ratio-preserving input beats it on MVTec AD 2 (76.5% vs 71.4% image AUROC, 57.0% vs 50.4% AU-PRO). Part of this is input handling: Anomalib's default pipeline resizes to a fixed square, which the `can` experiments show costs localisation accuracy on wide images.
- **Dinomaly localises best on translucent, irregular objects** (`fruit_jelly` AU-PRO 80.5% vs 70.2%).
- **Capture-condition shift is the dominant failure mode**, not the defects themselves. Lighting and position changes barely affect flat `sheet_metal` (within ~8 points across conditions) but break curved, reflective `can` for both methods.
- **Benchmark saturation hides real-world difficulty:** the same methods that score 99% on MVTec AD reach 51–91% here.

_Caveats: test_public only; `sheet_metal` has just 4 good test images per condition, so its AUROC is noisy; single seed; Dinomaly trained 1k steps with Anomalib's default preprocessing._

## Phase 3: semiconductor wafer-map defect patterns (WM-811K)

![Wafer examples](docs/img/wafer_examples.png)


WM-811K (available on Kaggle as "WM-811K wafer map") contains 811,457 real wafer maps from production. Each map is a grid of dies marked *no die / good / defective*; 172,950 are labelled with one of 9 failure patterns. This is a supervised problem with two industrial difficulties: **extreme class imbalance** and **shift between production lots**.

| Class | Train | Test | Share |
|---|---|---|---|
| none | 36,730 | 110,701 | 85.2% |
| Edge-Ring | 8,554 | 1,126 | 5.6% |
| Edge-Loc | 2,417 | 2,772 | 3.0% |
| Center | 3,462 | 832 | 2.5% |
| Loc | 1,620 | 1,973 | 2.1% |
| Scratch | 500 | 693 | 0.7% |
| Random | 609 | 257 | 0.5% |
| Donut | 409 | 146 | 0.3% |
| Near-full | **54** | 95 | 0.09% |

Setup: maps resized to 64×64 (nearest neighbour), input = [wafer mask, defect mask]; the official train/test split (lot-disjoint: 5,809 vs 4,953 lots, **0 shared**); model selection on held-out training **lots**; main metric **macro-F1** (every class counts equally; always predicting "none" would score 85% accuracy).

| Model / imbalance strategy | Lot-val macro-F1 | **Test macro-F1** | Scratch F1 | Near-full F1 |
|---|---|---|---|---|
| CNN, cross-entropy | 91.6% | 56.8% | 0.18 | 0.94 |
| CNN, focal loss | 91.8% | 57.3% | 0.31 | 0.92 |
| CNN, class-weighted loss | 90.9% | 68.5% | 0.50 | 0.90 |
| CNN, weighted loss + rotation/flip augmentation | 91.9% | 69.8% | 0.55 | 0.89 |
| **CNN, balanced sampling + augmentation (3 seeds)** | 92–96% | **73.8% ± 0.3** | **0.61** | **0.93** |
| ResNet-18, balanced sampling + augmentation | 93.0% | 71.2% | 0.64 | 0.90 |

![Wafer confusion matrix](docs/img/wafer_confusion.png)

Best model (1.2M-parameter CNN): **96.5% accuracy, 98.6% of good wafers correctly left alone, defect detection precision/recall 0.79/0.78**; per-class F1 from 0.59 (Center) to 0.93 (Near-full, with only 54 training examples).

**Key findings**
- **Balanced sampling + augmentation is the single biggest lever: +17 points macro-F1** over plain cross-entropy (56.8% → 73.8%), and it is also far more stable (±0.3 across seeds vs ~6 points between identical cross-entropy runs). Scratch F1 more than tripled.
- **Validation lies about deployment.** A random validation split scored 96.8% (wafers from the same lot leak into validation); even lot-held-out validation scores 91–93% for *every* method, while test scores range from 57% to 74%. Held-out training lots do not reproduce the shift to new production, so validation alone could not have identified the best method.
- **More capacity does not help under lot shift:** ResNet-18 (11M parameters) scored below the 1.2M-parameter CNN.
- **Prior-shift correction was tested and rejected.** Train is 68% "none", test 93%. EM prior estimation (Saerens et al., 2002) recovers the test prior well from unlabelled predictions (≈95% vs 93% true), but re-weighting toward it *lowered* macro-F1 for every model (it optimises accuracy, not per-class balance) and failed outright on the poorly calibrated focal-loss model (estimated 48% "none").

_Caveats: 64×64 resizing loses detail on the largest maps (up to 212×204); single seed except for the best configuration; WM-811K labels are known to contain some noise._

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
make_figures.py     builds the README figures in docs/img/ from your results
prepare_wm811k.py   WM-811K pickle -> compact 64x64 .npz (with lot names)
train_wafer.py      wafer-map classifier: imbalance strategies, lot validation, EM prior check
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
python app.py                 # two-tab demo: product defects + wafer maps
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

**Phase 3, wafer maps** (same environment as Phase 1). Download `LSWMD.pkl` from Kaggle into `data/wm811k/`:
```bash
python prepare_wm811k.py --pkl data/wm811k/LSWMD.pkl --out data/wm811k/wm811k_64.npz
python train_wafer.py --tag ce
python train_wafer.py --sampler balanced --augment --tag balanced_aug      # best setup
python train_wafer.py --model resnet18 --sampler balanced --augment --batch_size 128 --tag resnet
```
Outputs per run in `results/wafer/<tag>/` (metrics.json, confusion.png, confusion_em.png, model.pt) plus one row in `results/wafer/summary.csv`.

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
