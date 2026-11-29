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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(resize=256, crop=224, normalize=True):
    steps = [T.Resize(resize), T.CenterCrop(crop), T.ToTensor()]
    if normalize:
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


def denormalize(x):
    """Undo ImageNet normalisation for plotting. x: (3, H, W) tensor."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


class MVTecDataset(Dataset):
    def __init__(self, root, category, split="train", resize=256, crop=224, normalize=True):
        self.cat_dir = Path(root) / category
        split_dir = self.cat_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Not found: {split_dir} (check --data_root)")

        self.img_tf = image_transform(resize, crop, normalize)
        self.mask_tf = T.Compose([
            T.Resize(resize, interpolation=T.InterpolationMode.NEAREST),
            T.CenterCrop(crop),
            T.ToTensor(),
        ])

        # each sample: (image_path, label, mask_path_or_None, defect_type)
        self.samples = []
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img_path in sorted(defect_dir.glob("*.png")):
                if defect == "good":
                    self.samples.append((img_path, 0, None, defect))
                else:
                    mask_path = self.cat_dir / "ground_truth" / defect / f"{img_path.stem}_mask.png"
                    self.samples.append((img_path, 1, mask_path, defect))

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
