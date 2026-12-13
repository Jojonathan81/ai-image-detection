"""Aplikasi Web Deteksi Gambar Buatan AI (Streamlit).

Menjalankan model terbaik hasil eksperimen dengan preprocessing identik saat training,
menampilkan skor probabilitas, kategori keyakinan (Rendah/Sedang/Tinggi),
visualisasi area berpengaruh (Grad-CAM / Saliency), serta peringatan ketidakpastian kompresi.

Cara menjalankan dari folder AI_Detection_Image/:
    streamlit run app/streamlit_app.py
"""

import sys
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.explainability import compute_gradcam_cnn, compute_saliency_univfd, overlay_heatmap
from src.data.dataset import build_transforms, pad_if_smaller
from src.models import build_dl_model

import csv

FINAL_CSV = ROOT_DIR / "final_metrics_summary.csv"
with open(FINAL_CSV, newline="") as f:
    METRICS = {r["run_name"]: r for r in csv.DictReader(f)}

MARGIN = 0.10  # lebar zona ragu-ragu di sekitar threshold (pilihan desain UI, bukan hasil kalibrasi)


def make_cfg(run: str, model_type: str, normalize: bool = False) -> dict:
    m = METRICS[run]
    thr = float(m["val_opt_thr"])  # threshold dari VALIDATION set
    return {
        "model_type": model_type,
        "checkpoint": ROOT_DIR / "experiments" / "checkpoints" / f"{run}_best.pt",
        "normalize_features": normalize,
        "opt_thr": thr,
        "low_thr": max(0.0, thr - MARGIN),
        "high_thr": min(1.0, thr + MARGIN),
        "summary": (f"AUC GenImage: {float(m['gen_auc']):.4f} | "
                    f"AUC WhatsApp: {float(m['rw_wa_auc']):.4f} | "
                    f"Threshold (validation): {thr:.2f}"),
    }

MODEL_CATALOG = {
    "UnivFD v2 Calibrated (Rekomendasi — 6.000 Data + L2-Norm + Penalti FP)": make_cfg("univfd_v2_calibrated", "univfd", True),
    "UnivFD + Augmentasi (E4 — 2.000 Data GenImage)": make_cfg("e4_univfd_aug", "univfd"),
    "UnivFD Default (E1 — Tanpa Augmentasi)": make_cfg("e1_univfd_default", "univfd"),
    "NPR + Augmentasi (E4 — Ringan 5.6 MB, Grad-CAM CNN)": make_cfg("e4_npr_aug", "npr"),
}

@st.cache_resource(show_spinner="Memuat model ke memori...")
def load_model_cached(model_type: str, ckpt_path_str: str, normalize_features: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"normalize_features": normalize_features} if model_type == "univfd" else {}
    model = build_dl_model(model_type, **kwargs).to(device)
    ckpt = torch.load(ckpt_path_str, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device


def five_crop_pil(img: Image.Image, img_size: int = 224) -> list[Image.Image]:
    """Ambil 5 crop (tengah + 4 sudut) agar prediksi lebih stabil pada foto asli."""
    padded = pad_if_smaller(img.convert("RGB"), img_size)
    w, h = padded.size
    cx, cy = (w - img_size) // 2, (h - img_size) // 2
    boxes = [
        (cx, cy, cx + img_size, cy + img_size),
        (0, 0, img_size, img_size),
        (w - img_size, 0, w, img_size),
        (0, h - img_size, img_size, h),
        (w - img_size, h - img_size, w, h),
    ]
    return [padded.crop(b) for b in boxes]


def center_crop_for_display(img: Image.Image, img_size: int = 224) -> Image.Image:
    padded = pad_if_smaller(img.convert("RGB"), img_size)
    w, h = padded.size
    left = (w - img_size) // 2
    top = (h - img_size) // 2
    return padded.crop((left, top, left + img_size, top + img_size))


def classify_confidence(prob: float, low_thr: float, high_thr: float) -> tuple[str, str, str]:
    """Kembalikan (kategori, warna_badge, penjelasan) tanpa memberi vonis mutlak."""
    if prob < low_thr:
        return (
            "Rendah (Cenderung Foto Asli)",
            "success",
            "Model mendeteksi indikasi rendah bahwa gambar ini buatan AI.",
        )
    if prob < high_thr:
        return (
            "Sedang (Perlu Verifikasi Manual)",
            "warning",
            "Skor berada di zona ragu-ragu. Periksa sumber gambar sebelum menyebarkannya.",
        )
    return (
        "Tinggi (Terindikasi Kuat Buatan AI)",
        "error",
        "Model mendeteksi indikasi kuat bahwa gambar ini dihasilkan oleh AI.",
    )


def main() -> None:
    st.set_page_config(page_title="Detektor Gambar Buatan AI", page_icon="🔍", layout="wide")
    st.title("Detektor Gambar Buatan AI (UnivFD & NPR)")
    st.caption(
        "Final Project COMP6826001 Deep Learning — Evaluasi Robustness terhadap Kompresi Media Sosial & Generator Baru"
    )

    with st.sidebar:
        st.header("Pengaturan Model")
        selected_label = st.selectbox("Pilih Model", list(MODEL_CATALOG.keys()))
        cfg = MODEL_CATALOG[selected_label]
        st.info(cfg["summary"])

        st.subheader("Ambang Keputusan (Terkalibrasi)")
        st.markdown(
            f"- **Rendah (Cenderung Asli):** `< {cfg['low_thr']:.2f}`\n"
            f"- **Sedang (Ragu-ragu):** `{cfg['low_thr']:.2f} – < {cfg['high_thr']:.2f}`\n"
            f"- **Tinggi (Indikasi AI):** `>= {cfg['high_thr']:.2f}`\n"
            f"- *Threshold seimbang:* `{cfg['opt_thr']:.2f}`"
        )
        use_five_crop = st.checkbox("Gunakan 5-Crop TTA (stabilkan skor pada foto asli)", value=True)
        show_heatmap = st.checkbox("Tampilkan peta area berpengaruh (Grad-CAM / Saliency)", value=True)

        st.divider()
        st.warning(
            "**Peringatan Etika & Kompresi:** Hasil deteksi ini adalah **perkiraan**, bukan vonis mutlak. "
            "Kompresi berulang dari WhatsApp/Instagram, filter, atau generator AI sangat baru dapat menurunkan akurasi. "
            "Jangan menuduh pembuat foto hanya berdasarkan skor aplikasi ini."
        )

    ckpt_path: Path = cfg["checkpoint"]
    if not ckpt_path.exists():
        st.error(
            f"Checkpoint model belum ditemukan di `{ckpt_path}`.\n\n"
            "Silakan unduh file checkpoint hasil training dari Google Drive (`experiments/checkpoints/`) "
            "dan letakkan di folder tersebut, lalu muat ulang halaman ini."
        )
        return

    uploaded = st.file_uploader(
        "Unggah gambar yang ingin diperiksa (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is None:
        st.info("Unggah satu gambar untuk melihat skor probabilitas buatan AI dan peta area berpengaruh.")
        return

    raw_img = Image.open(uploaded).convert("RGB")
    cropped_disp = center_crop_for_display(raw_img, img_size=224)

    model, device = load_model_cached(cfg["model_type"], str(ckpt_path), cfg.get("normalize_features", False))
    tf = build_transforms(cfg["model_type"], is_train=False, preprocess_mode="crop", img_size=224)
    input_tensor = tf(raw_img).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        if use_five_crop:
            crops = five_crop_pil(raw_img, img_size=224)
            batch = torch.stack([tf(c) for c in crops], dim=0).to(device)
            probs = torch.sigmoid(model(batch))
            prob_ai = float(probs.mean().item())
        else:
            logit = model(input_tensor)
            prob_ai = float(torch.sigmoid(logit).item())
    inf_ms = (time.perf_counter() - t0) * 1000.0

    cat_label, status_kind, explanation = classify_confidence(prob_ai, cfg["low_thr"], cfg["high_thr"])

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("Gambar yang Dianalisis (Center Crop 224×224)")
        st.image(cropped_disp, use_container_width=True)
        st.caption(f"Resolusi asli: {raw_img.size[0]}×{raw_img.size[1]} px | Preprocessing: CenterCrop 224×224 (identik dengan training)")

    with col_right:
        st.subheader("Hasil Perkiraan Deteksi")
        st.metric(label="Skor Probabilitas Buatan AI", value=f"{prob_ai * 100:.1f}%")
        st.progress(min(max(prob_ai, 0.0), 1.0))

        if status_kind == "success":
            st.success(f"**Kategori Keyakinan:** {cat_label}\n\n{explanation}")
        elif status_kind == "warning":
            st.warning(f"**Kategori Keyakinan:** {cat_label}\n\n{explanation}")
        else:
            st.error(f"**Kategori Keyakinan:** {cat_label}\n\n{explanation}")

        st.caption(f"Waktu inferensi: {inf_ms:.1f} ms ({device.type.upper()})")

        if show_heatmap:
            with st.spinner("Menghitung peta area berpengaruh..."):
                if cfg["model_type"] == "univfd":
                    hmap = compute_saliency_univfd(model, input_tensor)
                    vis_title = "Peta Saliency Area Berpengaruh (UnivFD)"
                else:
                    hmap = compute_gradcam_cnn(model, input_tensor)
                    vis_title = "Peta Grad-CAM Area Berpengaruh (CNN/NPR)"
                overlay = overlay_heatmap(cropped_disp, hmap, alpha=0.45)
            st.markdown(f"**{vis_title}**")
            st.image(overlay, use_container_width=True)
            st.caption("Area berwarna merah/kuning menunjukkan bagian gambar yang paling memengaruhi skor prediksi.")

    st.info(
        "**Catatan:** Detektor ini hanya menganalisis gambar diam secara keseluruhan (bukan lokalisasi area editan atau video). "
        "Jika gambar berasal dari grup WhatsApp/Instagram yang telah diteruskan berkali-kali, gunakan hasil ini sebagai referensi awal saja."
    )


if __name__ == "__main__":
    main()
