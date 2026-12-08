"""Baseline Klasik: Fitur buatan tangan (statistik warna + spektrum frekuensi 2D FFT) + SVM.

Peran di proposal (RQ1): Membuktikan bahwa deteksi gambar buatan AI membutuhkan Deep Learning.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from PIL import Image
from scipy.stats import kurtosis, skew
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.dataset import pad_if_smaller


def extract_color_features(img: Image.Image) -> np.ndarray:
    """Ekstrak statistik warna RGB & HSV (mean, std, skewness, kurtosis) + histogram warna."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0

    feats = []
    for arr in (rgb, hsv):
        for c in range(3):
            ch = arr[:, :, c].ravel()
            feats.extend(
                [
                    float(np.mean(ch)),
                    float(np.std(ch)),
                    float(skew(ch)) if np.std(ch) > 1e-8 else 0.0,
                    float(kurtosis(ch)) if np.std(ch) > 1e-8 else 0.0,
                ]
            )
            hist, _ = np.histogram(ch, bins=8, range=(0.0, 1.0), density=True)
            feats.extend(hist.tolist())
    return np.asarray(feats, dtype=np.float32)


def extract_fft_radial_profile(img: Image.Image, num_bins: int = 32) -> np.ndarray:
    """Ekstrak profil radial spektrum magnitudo 2D FFT (jejak frekuensi tinggi)."""
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))

    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max = np.sqrt(cx**2 + cy**2) + 1e-8
    r_norm = r / r_max

    bins = np.linspace(0.0, 1.0, num_bins + 1)
    profile = []
    for i in range(num_bins):
        mask = (r_norm >= bins[i]) & (r_norm < bins[i + 1])
        profile.append(float(mag[mask].mean()) if np.any(mask) else 0.0)
    return np.asarray(profile, dtype=np.float32)


def extract_handcrafted_features(
    img: Image.Image,
    preprocess_mode: str = "crop",
    img_size: int = 224,
    fft_bins: int = 32,
) -> np.ndarray:
    """Gabungkan fitur warna dan spektrum frekuensi 2D FFT menjadi satu vektor fitur."""
    img = img.convert("RGB")
    if preprocess_mode == "crop":
        img = pad_if_smaller(img, img_size)
        w, h = img.size
        left = (w - img_size) // 2
        top = (h - img_size) // 2
        img = img.crop((left, top, left + img_size, top + img_size))
    elif preprocess_mode == "resize":
        img = img.resize((img_size, img_size), Image.BICUBIC)
    else:
        raise ValueError(f"preprocess_mode tidak dikenal: {preprocess_mode}")

    color_feat = extract_color_features(img)
    fft_feat = extract_fft_radial_profile(img, num_bins=fft_bins)
    return np.concatenate([color_feat, fft_feat], axis=0)


class BaselineSVMDetector:
    """Wrapper StandardScaler + RBF-SVM untuk klasifikasi gambar asli (0) vs buatan AI (1)."""

    def __init__(self, C: float = 1.0, kernel: str = "rbf", random_state: int = 42):
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", SVC(C=C, kernel=kernel, probability=True, random_state=random_state)),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineSVMDetector":
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Kembalikan probabilitas kelas AI/fake (kelas 1)."""
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str | Path) -> "BaselineSVMDetector":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj
