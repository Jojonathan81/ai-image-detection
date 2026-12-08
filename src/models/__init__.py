"""Factory untuk membangun model Deep Learning (ResNet-50, UnivFD, NPR)."""


def build_dl_model(model_name: str, **kwargs):
    name = model_name.lower()
    if name == "resnet50":
        from src.models.baseline_resnet.model import BaselineResNet50

        return BaselineResNet50(**kwargs)
    if name == "univfd":
        from src.models.univfd.model import UnivFDDetector

        return UnivFDDetector(**kwargs)
    if name == "npr":
        from src.models.npr.model import NPRDetector

        return NPRDetector(**kwargs)
    raise ValueError(f"Model tidak dikenal: {model_name}. Pilih: 'resnet50', 'univfd', 'npr'.")
