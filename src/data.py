"""MVTec AD dataset loader.

Expected layout (the official download, unchanged):

    mvtec_ad/
      bottle/
        train/good/*.png
        test/good/*.png
        test/<defect_type>/*.png
        ground_truth/<defect_type>/*_mask.png
      cable/
      ...
"""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}

# MVTec AD 2 (2025): harder, high-resolution, non-square images, very small defects.
AD2_CATEGORIES = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResizeKeepAspect:
    """Resize the short side to `short`, keep the aspect ratio, and round both sides to a
    multiple of `multiple` (8 for CNNs, 14 for DINOv2 patches). Used for MVTec AD 2, whose
    images are wide (e.g. 2232x1024): squashing them into a square shrinks small defects."""

    def __init__(self, short, multiple=8, interpolation=T.InterpolationMode.BILINEAR):
        self.short, self.multiple, self.interpolation = short, multiple, interpolation

    def __call__(self, img):
        w, h = img.size
        scale = self.short / min(w, h)
        m = self.multiple
        new_h = max(m, int(round(h * scale / m)) * m)
        new_w = max(m, int(round(w * scale / m)) * m)
        return T.functional.resize(img, [new_h, new_w], interpolation=self.interpolation)


def _geometry(resize, crop, interpolation=T.InterpolationMode.BILINEAR, multiple=8):
    """crop > 0 : resize short side then centre-crop (MVTec AD default).
    crop == 0 : squash to a resize x resize square, keeping the whole image.
    crop == -1: keep the aspect ratio; short side = resize (MVTec AD 2)."""
    if crop == -1:
        return [ResizeKeepAspect(resize, multiple, interpolation)]
    if crop:
        return [T.Resize(resize, interpolation=interpolation), T.CenterCrop(crop)]
    return [T.Resize((resize, resize), interpolation=interpolation)]


def image_transform(resize=256, crop=224, normalize=True, multiple=8):
    steps = _geometry(resize, crop, multiple=multiple) + [T.ToTensor()]
    if normalize:
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


def denormalize(x):
    """Undo ImageNet normalisation for plotting. x: (3, H, W) tensor."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


class MVTecDataset(Dataset):
    def __init__(self, root, category, split="train", resize=256, crop=224, normalize=True, multiple=8):
        self.cat_dir = Path(root) / category
        split_dir = self.cat_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Not found: {split_dir} (check --data_root)")

        self.img_tf = image_transform(resize, crop, normalize, multiple)
        self.mask_tf = T.Compose(_geometry(resize, crop, T.InterpolationMode.NEAREST, multiple)
                                 + [T.ToTensor()])

        # each sample: (image_path, label, mask_path_or_None, defect_type)
        self.samples = []
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img_path in sorted(defect_dir.glob("*.png")):
                if defect == "good":
                    self.samples.append((img_path, 0, None, defect))
                else:
                    self.samples.append((img_path, 1, self.mask_path(img_path, defect), defect))

    def mask_path(self, img_path, defect):
        return self.cat_dir / "ground_truth" / defect / f"{img_path.stem}_mask.png"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_path, label, mask_path, defect = self.samples[i]
        image = self.img_tf(Image.open(img_path).convert("RGB"))
        if mask_path is None or not mask_path.exists():
            mask = torch.zeros(1, image.shape[1], image.shape[2])
        else:
            mask = (self.mask_tf(Image.open(mask_path).convert("L")) > 0.5).float()
        return {"image": image, "label": label, "mask": mask,
                "defect": defect, "path": str(img_path)}


class MVTecAD2Dataset(MVTecDataset):
    """MVTec AD 2 loader. Local evaluation uses 'test_public' (the only test split with
    ground truth; test_private / test_private_mixed are scored on MVTec's server).

    Expected layout (official download):
        <root>/<category>/train/good/*.png
        <root>/<category>/test_public/good/*.png
        <root>/<category>/test_public/bad/*.png
        <root>/<category>/test_public/ground_truth/bad/*_mask.png
    """

    SPLITS = {"train": "train", "test": "test_public"}

    def __init__(self, root, category, split="train", resize=384, crop=0, normalize=True, multiple=8):
        super().__init__(root, category, self.SPLITS.get(split, split), resize, crop, normalize, multiple)
        # 'ground_truth' sits inside test_public and is not an image class
        self.samples = [s for s in self.samples if s[3] != "ground_truth"]
        missing = [s[0].name for s in self.samples if s[2] is not None and not s[2].exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} masks not found for {category}, e.g. {missing[:3]}. "
                                    "Check the folder layout described in MVTecAD2Dataset.")

    def mask_path(self, img_path, defect):
        gt = img_path.parent.parent / "ground_truth" / defect
        for name in (f"{img_path.stem}_mask.png", f"{img_path.stem}.png"):
            if (gt / name).exists():
                return gt / name
        hits = sorted(gt.glob(f"{img_path.stem}*")) if gt.exists() else []
        return hits[0] if hits else gt / f"{img_path.stem}_mask.png"
