"""Augmentasi & degradasi gambar untuk Eksperimen E3 (kompresi JPEG sintetis) dan E4 (augmentasi training)."""

import io
import random
from PIL import Image, ImageFilter


def apply_jpeg_compression(img: Image.Image, quality: int) -> Image.Image:
    """Kompres ulang gambar ke format JPEG dengan kualitas tertentu (1-100)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def apply_gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    """Terapkan Gaussian blur dengan radius/sigma tertentu."""
    if radius <= 0:
        return img
    return img.filter(ImageFilter.GaussianBlur(radius=float(radius)))


class RandomJPEGAndBlur:
    """Augmentasi training untuk Eksperimen E4 (kompresi JPEG + Gaussian blur acak)."""

    def __init__(
        self,
        p_jpeg: float = 0.5,
        jpeg_quality_range: tuple[int, int] = (30, 95),
        p_blur: float = 0.5,
        blur_sigma_range: tuple[float, float] = (0.1, 2.0),
    ):
        self.p_jpeg = p_jpeg
        self.jpeg_quality_range = jpeg_quality_range
        self.p_blur = p_blur
        self.blur_sigma_range = blur_sigma_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p_blur:
            sigma = random.uniform(*self.blur_sigma_range)
            img = apply_gaussian_blur(img, sigma)
        if random.random() < self.p_jpeg:
            q = random.randint(*self.jpeg_quality_range)
            img = apply_jpeg_compression(img, q)
        return img


class FixedJPEGDegradation:
    """Degradasi JPEG deterministik untuk evaluasi Eksperimen E3 (mis. Q=90, 70, 50, 30)."""

    def __init__(self, quality: int):
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        return apply_jpeg_compression(img, self.quality)
