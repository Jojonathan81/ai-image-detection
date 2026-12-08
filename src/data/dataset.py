"""Dataset loader & preprocessing untuk GenImage, CIFAKE, dan Real-World Test Set.

Mengikuti spesifikasi proposal:
- Preprocessing default: crop (bukan resize) agar jejak piksel halus tidak terhapus.
- Mode 'resize' juga didukung untuk Eksperimen E5 (crop vs resize).
- Normalisasi disesuaikan dengan backbone (CLIP untuk UnivFD, ImageNet untuk CNN/NPR).
"""

import csv
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.augmentations import FixedJPEGDegradation, RandomJPEGAndBlur

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pad_if_smaller(img: Image.Image, target_size: int = 224) -> Image.Image:
    """Pad gambar dengan reflect/edge jika lebih kecil dari target_size sebelum crop."""
    w, h = img.size
    pad_w = max(0, target_size - w)
    pad_h = max(0, target_size - h)
    if pad_w == 0 and pad_h == 0:
        return img
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    return ImageOps.expand(img, border=(left, top, right, bottom), fill=0)

class PadIfSmaller:
    def __init__(self, target_size: int = 224):
        self.target_size = target_size

    def __call__(self, img):
        return pad_if_smaller(img, self.target_size)

def build_transforms(
    model_name: str,
    is_train: bool = True,
    preprocess_mode: str = "crop",
    img_size: int = 224,
    use_jpeg_blur_aug: bool = False,
    eval_jpeg_quality: Optional[int] = None,
):
    """Bangun pipeline torchvision.transforms sesuai model dan skenario eksperimen."""
    from torchvision import transforms

    mean, std = (CLIP_MEAN, CLIP_STD) if model_name == "univfd" else (IMAGENET_MEAN, IMAGENET_STD)
    ops = []

    if is_train and use_jpeg_blur_aug:
        ops.append(RandomJPEGAndBlur())
    if not is_train and eval_jpeg_quality is not None:
        ops.append(FixedJPEGDegradation(eval_jpeg_quality))

    if preprocess_mode == "crop":
        ops.append(PadIfSmaller(img_size))
        ops.append(transforms.RandomCrop(img_size) if is_train else transforms.CenterCrop(img_size))
    elif preprocess_mode == "resize":
        ops.append(transforms.Resize((img_size, img_size)))
    else:
        raise ValueError(f"preprocess_mode tidak dikenal: {preprocess_mode} (pilih 'crop' atau 'resize')")

    if is_train:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


def load_genimage_records(data_root: str | Path, split: str) -> list[dict]:
    """Baca daftar sampel dari data/genimage/metadata.csv untuk split tertentu."""
    root = Path(data_root)
    meta_path = root / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv tidak ditemukan di {meta_path}")

    records = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                records.append(
                    {
                        "path": root / row["rel_path"],
                        "rel_path": row["rel_path"],
                        "label": 1 if row["label"].lower() in ("fake", "ai", "1") else 0,
                        "generator": row["generator"],
                        "condition": "original",
                    }
                )
    return records


def load_real_world_records(data_root: str | Path, condition: Optional[str] = None) -> list[dict]:
    """Baca daftar sampel dari data/real_world_testset/{original,whatsapp,instagram}/{real,ai}."""
    root = Path(data_root)
    conditions = [condition] if condition else ["original", "whatsapp", "instagram"]
    valid_ext = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    records = []

    for cond in conditions:
        for cls_name, label in [("real", 0), ("ai", 1)]:
            folder = root / cond / cls_name
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in valid_ext:
                    records.append(
                        {
                            "path": p,
                            "rel_path": str(p.relative_to(root)),
                            "label": label,
                            "generator": "Real_HP" if label == 0 else "New_AI_Generator",
                            "condition": cond,
                        }
                    )
    return records


class ImageRecordDataset:
    """PyTorch-compatible Dataset berbasis list record (mendukung metadata untuk error analysis)."""

    def __init__(self, records: list[dict], transform: Optional[Callable] = None):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        for offset in range(5):
            rec = self.records[(idx + offset) % len(self.records)]
            try:
                img = Image.open(rec["path"]).convert("RGB")
                break
            except (UnidentifiedImageError, OSError):
                continue
        else:
            raise UnidentifiedImageError(f"Gagal membuka gambar mulai dari index {idx}")

        if self.transform is not None:
            img = self.transform(img)
        return {
            "image": img,
            "label": rec["label"],
            "rel_path": rec["rel_path"],
            "generator": rec["generator"],
            "condition": rec["condition"],
        }
