"""Utilitas visualisasi area berpengaruh: Grad-CAM (NPR/ResNet-50) & Saliency Map (UnivFD).

Menggunakan PyTorch + PIL + Matplotlib (tanpa dependensi OpenCV).
"""

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter


def overlay_heatmap(base_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Gabungkan heatmap [0, 1] (H, W) di atas gambar RGB (PIL)."""
    h_norm = np.clip(heatmap, 0.0, 1.0)
    colored = (cm.jet(h_norm)[:, :, :3] * 255).astype(np.uint8)
    heat_img = Image.fromarray(colored).resize(base_img.size, Image.BILINEAR)
    return Image.blend(base_img.convert("RGB"), heat_img, alpha=alpha)


def compute_gradcam_cnn(model: torch.nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """Hitung Grad-CAM pada target layer CNN (NPR atau ResNet-50)."""
    activations = []
    gradients = []
    target_layer = model.get_gradcam_target_layer()

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logit = model(input_tensor)
        logit.sum().backward()

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def compute_saliency_univfd(model: torch.nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """Hitung peta area berpengaruh untuk UnivFD (CLIP-ViT) berbasis gradien input terhalus."""
    x = input_tensor.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)

    # Panggil forward tanpa torch.no_grad agar gradien mengalir ke input untuk visualisasi
    if model.backend_used == "open_clip":
        feats = model.visual(x)
    else:
        feats = model.visual(pixel_values=x).pooler_output
    if getattr(model, "normalize_features", False):
        feats = F.normalize(feats, dim=-1)
    logit = model.fc(feats).squeeze(-1)
    logit.sum().backward()

    grad = x.grad.detach().abs().max(dim=1)[0].squeeze(0).cpu().numpy()
    # Haluskan peta gradien agar area berpengaruh mudah dibaca user
    g_min, g_max = grad.min(), grad.max()
    if g_max - g_min > 1e-8:
        grad = (grad - g_min) / (g_max - g_min)
    else:
        grad = np.zeros_like(grad)

    pil_map = Image.fromarray((grad * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6))
    arr = np.asarray(pil_map, dtype=np.float32)
    a_min, a_max = arr.min(), arr.max()
    if a_max - a_min > 1e-8:
        arr = (arr - a_min) / (a_max - a_min)
    return arr
