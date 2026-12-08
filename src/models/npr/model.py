"""Metode B: NPR (Tan et al., CVPR 2024) — Neighboring Pixel Relationships + CNN Classifier.

Ide utama paper:
- Lapisan upsampling pada GAN dan diffusion meninggalkan ketergantungan lokal antar piksel
  dalam blok 2x2.
- Transformasi NPR menghitung selisih setiap piksel terhadap piksel referensi bloknya:
      NPR(x) = x - Upsample_nearest(Downsample_nearest(x, factor=2), factor=2)
- Representasi NPR dimasukkan ke classifier CNN ringan berbasis ResNet-50 terpotong
  (stem + layer1 + layer2 + global avg pool + linear), sesuai arsitektur resmi paper NPR.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def compute_npr(x: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    """Hitung representasi Neighboring Pixel Relationships (NPR) pada batch gambar (B, C, H, W)."""
    h, w = x.shape[-2], x.shape[-1]
    down = F.interpolate(x, scale_factor=scale, mode="nearest")
    up = F.interpolate(down, size=(h, w), mode="nearest")
    return x - up


class NPRDetector(nn.Module):
    """Detektor NPR: transformasi artefak piksel lokal + truncated ResNet-50 classifier."""

    def __init__(self, pretrained_backbone: bool = True, truncated: bool = True):
        super().__init__()
        self.truncated = truncated
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained_backbone else None
        base = models.resnet50(weights=weights)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2

        if truncated:
            # Sesuai paper NPR (CVPR 2024): hanya sampai layer2 agar fokus pada artefak lokal
            self.layer3 = None
            self.layer4 = None
            out_channels = 512
        else:
            self.layer3 = base.layer3
            self.layer4 = base.layer4
            out_channels = 2048

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        npr = compute_npr(x)
        h = self.conv1(npr * (2.0 / 3.0))
        h = self.bn1(h)
        h = self.relu(h)
        h = self.maxpool(h)

        h = self.layer1(h)
        h = self.layer2(h)
        if not self.truncated:
            h = self.layer3(h)
            h = self.layer4(h)

        h = self.avgpool(h)
        h = torch.flatten(h, 1)
        return self.fc(h).squeeze(-1)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Layer target untuk visualisasi Grad-CAM di aplikasi web."""
        return self.layer2[-1] if self.truncated else self.layer4[-1]
