"""PatchCore implemented from scratch.

Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.

Pipeline
  1. Extract mid-level features (layer2 + layer3) from an ImageNet-pretrained CNN.
  2. Aggregate each patch with its 3x3 neighbourhood (local awareness), upsample
     layer3 to layer2 resolution and concatenate -> one embedding per patch.
  3. Collect embeddings from all *normal* training images into a memory bank.
  4. Shrink the bank with greedy (k-center) coreset subsampling.
  5. At test time, each patch's anomaly score = distance to its nearest neighbour
     in the bank. Image score = max patch score. Heatmap = upsampled + smoothed
     patch scores.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm


class DinoV2Extractor(nn.Module):
    """Self-supervised ViT foundation model (Oquab et al., 2023) as the feature backbone.

    Returns patch-token maps from intermediate transformer blocks. Input height/width
    must be multiples of the patch size (14), e.g. 224 -> 16x16 grid, 448 -> 32x32.
    """

    def __init__(self, backbone="dinov2_vits14", blocks=None):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", backbone)
        depth = len(self.model.blocks)
        # two mid/late blocks, analogous to layer2+layer3 of a CNN
        self.blocks = list(blocks) if blocks else [depth // 2 - 1, depth - 1]
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        ps = self.model.patch_size
        if x.shape[-1] % ps or x.shape[-2] % ps:
            raise ValueError(f"DINOv2 input size must be a multiple of {ps}; got {tuple(x.shape[-2:])}. "
                             "Use e.g. --resize 256 --crop 224, or --resize 512 --crop 448.")
        return list(self.model.get_intermediate_layers(x, n=self.blocks, reshape=True))


class FeatureExtractor(nn.Module):
    def __init__(self, backbone="wide_resnet50_2", layers=("layer2", "layer3")):
        super().__init__()
        cnn = getattr(models, backbone)(weights="IMAGENET1K_V1")
        self.layers = list(layers)
        self.body = create_feature_extractor(cnn, return_nodes={l: l for l in self.layers})
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        out = self.body(x)
        return [out[l] for l in self.layers]


def greedy_coreset(features, ratio, proj_dim=128, device="cpu", seed=0, verbose=True):
    """k-center greedy coreset selection.

    Repeatedly picks the point farthest from the already-selected set, so the
    subset covers the feature space. A random projection to `proj_dim` dims
    (Johnson-Lindenstrauss) makes the distance computations cheap.

    features: (N, D) tensor. Returns a LongTensor of selected indices.
    """
    n_total = features.shape[0]
    n_select = max(1, int(n_total * ratio))
    if n_select >= n_total:
        return torch.arange(n_total)

    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=g) / math.sqrt(proj_dim)
    proj = proj.to(device)

    reduced = torch.cat([(chunk.to(device).float() @ proj) for chunk in features.split(16384)])

    start = int(torch.randint(n_total, (1,), generator=g))
    selected = [start]
    min_dist = torch.linalg.norm(reduced - reduced[start], dim=1)

    it = range(n_select - 1)
    if verbose:
        it = tqdm(it, desc="coreset", leave=False)
    for _ in it:
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        dist = torch.linalg.norm(reduced - reduced[idx], dim=1)
        min_dist = torch.minimum(min_dist, dist)

    return torch.tensor(selected, dtype=torch.long)


class PatchCore:
    def __init__(self, backbone="wide_resnet50_2", layers=("layer2", "layer3"),
                 coreset_ratio=0.1, embed_dim=1024, patch_size=3,
                 blur_sigma=4.0, distance="l2", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = dict(backbone=backbone, layers=list(layers), coreset_ratio=coreset_ratio,
                           embed_dim=embed_dim, patch_size=patch_size, blur_sigma=blur_sigma,
                           distance=distance)
        if backbone.startswith("dinov2"):
            self.extractor = DinoV2Extractor(backbone).to(self.device)
        else:
            self.extractor = FeatureExtractor(backbone, layers).to(self.device)
        self.memory_bank = None  # (M, embed_dim)
        self.threshold = None    # image-score decision threshold, set after evaluation

    # ---------------------------------------------------------------- features
    @torch.no_grad()
    def embed(self, images):
        """images: (B, 3, H, W) -> patch embeddings (B, h*w, D) and grid size (h, w)."""
        feats = self.extractor(images.to(self.device))
        k = self.config["patch_size"]
        feats = [F.avg_pool2d(f, kernel_size=k, stride=1, padding=k // 2) for f in feats]

        h, w = feats[0].shape[-2:]
        feats = [feats[0]] + [F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False)
                              for f in feats[1:]]
        emb = torch.cat(feats, dim=1)                        # (B, C, h, w)
        B, C = emb.shape[:2]
        emb = emb.permute(0, 2, 3, 1).reshape(B, h * w, C)   # (B, h*w, C)

        # reduce channel dim to embed_dim by adaptive average pooling (as in the paper)
        D = self.config["embed_dim"]
        if D and D < C:
            emb = F.adaptive_avg_pool1d(emb.reshape(-1, 1, C), D).reshape(B, h * w, D)
        if self.config.get("distance") == "cosine":
            # unit-normalised embeddings: L2 distance then ranks exactly like cosine distance
            emb = F.normalize(emb, dim=-1)
        return emb, (h, w)

    # --------------------------------------------------------------- training
    @staticmethod
    def _augment(images, g, max_shift=0.08, brightness=(0.6, 1.4), contrast=(0.8, 1.2)):
        """Random translation + brightness/contrast change of ImageNet-normalised images.
        Shifts use reflection padding so no black borders appear."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        x = images * std + mean
        B, _, H, W = x.shape
        out = []
        for i in range(B):
            r = torch.rand(4, generator=g)
            dy = int((r[0] * 2 - 1) * max_shift * H)
            dx = int((r[1] * 2 - 1) * max_shift * W)
            xi = F.pad(x[i:i + 1], (abs(dx), abs(dx), abs(dy), abs(dy)), mode="reflect")
            xi = xi[..., abs(dy) - dy: abs(dy) - dy + H, abs(dx) - dx: abs(dx) - dx + W]
            b = brightness[0] + r[2] * (brightness[1] - brightness[0])
            c = contrast[0] + r[3] * (contrast[1] - contrast[0])
            m = xi.mean()
            xi = ((xi - m) * c + m) * b
            out.append(xi.clamp(0, 1))
        return (torch.cat(out) - mean) / std

    @torch.no_grad()
    def fit(self, loader, max_patches_per_image=0, seed=0, augment=0):
        """max_patches_per_image > 0 keeps a random sample of each image's patches before
        the coreset step, so large inputs (e.g. MVTec AD 2 at full aspect ratio) fit in RAM.
        augment = N also adds N randomly shifted / re-lit copies of every training image, so
        position and exposure changes are already 'normal' to the memory bank."""
        g = torch.Generator().manual_seed(seed)
        bank = []
        for batch in tqdm(loader, desc="extracting train features", leave=False):
            variants = [batch["image"].to(self.device)]
            variants += [self._augment(variants[0], g) for _ in range(augment)]
            emb = torch.cat([self.embed(v)[0] for v in variants])
            emb = emb.half().cpu()  # fp16 halves RAM use
            if max_patches_per_image and emb.shape[1] > max_patches_per_image:
                idx = torch.stack([torch.randperm(emb.shape[1], generator=g)[:max_patches_per_image]
                                   for _ in range(emb.shape[0])])
                emb = torch.gather(emb, 1, idx.unsqueeze(-1).expand(-1, -1, emb.shape[-1]))
            bank.append(emb.reshape(-1, emb.shape[-1]))
        bank = torch.cat(bank)

        idx = greedy_coreset(bank, self.config["coreset_ratio"], device=self.device)
        self.memory_bank = bank[idx].float().to(self.device)
        return {"patches_total": len(bank), "patches_kept": len(idx)}

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def nearest_distance(self, queries, max_elems=50_000_000):
        # Size query chunks so the (chunk x bank) distance matrix stays ~200 MB. A fixed
        # 4096-row chunk against a large bank overflowed 8 GB GPUs, and Windows then
        # silently spilled into system RAM, making inference ~10x slower.
        chunk = max(256, int(max_elems // max(1, len(self.memory_bank))))
        out = []
        for q in queries.split(chunk):
            d = torch.cdist(q, self.memory_bank)
            out.append(d.min(dim=1).values)
        return torch.cat(out)

    @torch.no_grad()
    def predict(self, images):
        """Returns image scores (B,) and anomaly maps (B, H, W) at input resolution."""
        if self.memory_bank is None:
            raise RuntimeError("Call fit() or load() first.")
        H, W = images.shape[-2:]
        emb, (h, w) = self.embed(images)
        B, P, D = emb.shape

        patch_scores = self.nearest_distance(emb.reshape(-1, D)).reshape(B, 1, h, w)
        image_scores = patch_scores.reshape(B, -1).max(dim=1).values

        maps = F.interpolate(patch_scores, size=(H, W), mode="bilinear", align_corners=False)
        sigma = self.config["blur_sigma"]
        if sigma > 0:
            ksize = 2 * int(4 * sigma + 0.5) + 1
            maps = gaussian_blur(maps, kernel_size=ksize, sigma=sigma)
        return image_scores.cpu(), maps[:, 0].cpu()

    # ---------------------------------------------------------- persistence
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "memory_bank": self.memory_bank.cpu(),
                    "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path, device=None):
        ckpt = torch.load(path, map_location="cpu")
        model = cls(**ckpt["config"], device=device)
        model.memory_bank = ckpt["memory_bank"].to(model.device)
        model.threshold = ckpt.get("threshold")
        return model
