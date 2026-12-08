"""Baseline CNN: ResNet-50 pretrained ImageNet yang di-fine-tune untuk klasifikasi biner.

Peran di proposal: Paradigma detektor CNN standar yang dikritik oleh paper UnivFD.
"""

import torch
import torch.nn as nn
from torchvision import models


class BaselineResNet50(nn.Module):
    """ResNet-50 dengan head klasifikasi biner (1 logit untuk BCEWithLogitsLoss)."""

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        unfreeze_layer4_only: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif unfreeze_layer4_only:
            for name, p in self.backbone.named_parameters():
                p.requires_grad = name.startswith("layer4") or name.startswith("fc")

        in_features = self.backbone.fc.in_features
        if dropout > 0:
            self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
        else:
            self.backbone.fc = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Layer target untuk visualisasi Grad-CAM di aplikasi web."""
        return self.backbone.layer4[-1]
