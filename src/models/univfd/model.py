"""Metode A: UnivFD (Ojha et al., CVPR 2023) — Frozen CLIP-ViT + Linear Probe.

Ide utama paper:
- Membekukan (freeze) visual encoder CLIP-ViT pretrained agar model tidak overfit
  pada artefak spesifik generator training.
- Hanya melatih lapisan linear (linear probe) di atas fitur semantik CLIP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnivFDDetector(nn.Module):
    """Frozen CLIP-ViT visual encoder + trainable linear classifier (1 logit)."""

    def __init__(
        self,
        clip_model_name: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        hf_model_id: str = "openai/clip-vit-large-patch14",
        backend: str = "auto",
        normalize_features: bool = False,
    ):
        super().__init__()
        self.backend_used = None
        self.normalize_features = normalize_features

        if backend in ("auto", "open_clip"):
            try:
                import open_clip

                clip_model, _, _ = open_clip.create_model_and_transforms(
                    clip_model_name, pretrained=clip_pretrained
                )
                self.visual = clip_model.visual
                self.embed_dim = self.visual.output_dim
                self.backend_used = "open_clip"
            except ImportError:
                if backend == "open_clip":
                    raise

        if self.backend_used is None and backend in ("auto", "transformers"):
            from transformers import CLIPVisionModel

            self.visual = CLIPVisionModel.from_pretrained(hf_model_id)
            self.embed_dim = self.visual.config.hidden_size
            self.backend_used = "transformers"

        if self.backend_used is None:
            raise ImportError(
                "UnivFD membutuhkan 'open_clip_torch' atau 'transformers'. "
                "Install salah satunya: pip install open_clip_torch"
            )

        # Bekukan seluruh parameter encoder CLIP
        for p in self.visual.parameters():
            p.requires_grad = False
        self.visual.eval()

        # Hanya linear probe yang dilatih
        self.fc = nn.Linear(self.embed_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        # Pastikan encoder CLIP selalu dalam mode eval (dropout/norm dibekukan)
        self.visual.eval()
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.backend_used == "open_clip":
                feats = self.visual(x)
            else:
                out = self.visual(pixel_values=x)
                feats = out.pooler_output
            if self.normalize_features:
                feats = F.normalize(feats, dim=-1)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.fc(feats).squeeze(-1)
