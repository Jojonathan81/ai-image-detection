# Deteksi Gambar Buatan AI — Evaluasi Robustness (UnivFD vs NPR)

Final Project **COMP6826001 Deep Learning** — BINUS University (2026/2027, Semester Ganjil).

**Judul Lengkap:** *Evaluasi Robustness Detektor Gambar Buatan AI terhadap Kompresi Media Sosial dan Generator Baru: Studi Perbandingan Pendekatan Fitur Semantik (UnivFD) dan Artefak Piksel (NPR).*

**Tim:**
- **Muhammad Faiqi Harumantaka (2802445753):** Pipeline data, training, eksperimen, aplikasi web.
- **Evan Jonathan Tjahjadi (2802446030):** Pengumpulan test set media sosial, user testing, error analysis, AI usage log, laporan.

---

## Sumber Dataset & Aset di Luar Repositori

File dataset mentah (`data/genimage/`, `data/cifake/`) dan bobot model (`.pt`/`.joblib` di `experiments/checkpoints/`) **tidak di-commit ke Git** karena ukurannya besar (lihat `.gitignore`). Seluruh sumber eksternal dapat diakses melalui tautan berikut:

### 1. Dataset
| Dataset | Sumber Eksternal | Lisensi | Peran dalam Project |
|---|---|---|---|
| **Tiny-GenImage** *(Mirror GenImage)* | [Hugging Face — TheKernel01/Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) *(Repo resmi: [GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage))* | `CC-BY-NC-SA-4.0` *(foto asli mengikuti ImageNet)* | Dataset training utama (E1–E5) & evaluasi lintas 7 generator |
| **Defactify Image Dataset** | [Hugging Face — Rajarshi-Roy-research/Defactify_Image_Dataset](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset) | Publik / Riset | Sumber gambar PNG resolusi tinggi (`SDXL`, `SD 3`, `MS COCO` split `test`) untuk kompresi WhatsApp & Instagram, serta tambahan data beragam (`train_v2`, khusus split `train`/`validation`) |
| **CIFAKE** *(Cadangan)* | [Kaggle — birdy654/cifake](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) / [Hugging Face — dragonintelligence/CIFAKE-image-dataset](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset) | `MIT` *(wajib mengutip CIFAR-10)* | Dataset cadangan & eksperimen awal |

### 2. Checkpoint Model, Notebook, & Video Demo (Eksternal)
- **Model Checkpoints (`.pt` / `.joblib`):** `[TODO: masukkan link Google Drive folder experiments/checkpoints/]`
- **Video Demo (< 5 menit):** `[TODO: masukkan link YouTube / Google Drive MP4]`
- **Backbone Pretrained CLIP (diunduh otomatis oleh `open_clip`):** [OpenCLIP — mlfoundations/open_clip](https://github.com/mlfoundations/open_clip) (`ViT-L-14`, tag `openai`)

### 3. Paper Fondasi & Literatur Terkait
- **UnivFD (CVPR 2023):** [Paper (arXiv:2302.10174)](https://arxiv.org/abs/2302.10174) | [Kode Resmi — WisconsinAIVision/UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect)
- **NPR (CVPR 2024):** [Kode Resmi — chuangchuangtan/NPR-DeepfakeDetection](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)
- **GenImage (NeurIPS 2023):** [Paper (arXiv:2306.08571)](https://arxiv.org/abs/2306.08571)
- **AIGIBench (NeurIPS 2025):** [Paper (arXiv:2505.12335)](https://arxiv.org/abs/2505.12335)
- **RRDataset (ICCV 2025):** C. Li et al., *Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated Image Detection in Challenging Scenarios*, ICCV 2025.

---

## Struktur Folder

```text
.
├── data/
│   ├── genimage/                 # Subset dataset GenImage (tidak di-commit ke Git)
│   ├── cifake/                   # Dataset cadangan CIFAKE (tidak di-commit ke Git)
│   └── real_world_testset/       # Test set kondisi nyata (original, WhatsApp, Instagram)
│       ├── original/{real,ai}/
│       ├── whatsapp/{real,ai}/
│       ├── instagram/{real,ai}/
│       └── metadata.csv          # Pencatatan sumber, generator, & kondisi kompresi
├── src/
│   ├── data/                     # Download, preprocessing (crop vs resize), augmentasi JPEG/blur
│   ├── models/
│   │   ├── baseline_svm/         # Baseline klasik (fitur warna/frekuensi + SVM)
│   │   ├── baseline_resnet/      # Baseline CNN (ResNet-50)
│   │   ├── univfd/               # Metode A: UnivFD (Frozen CLIP-ViT + linear probe)
│   │   └── npr/                  # Metode B: NPR (Neighboring Pixel Relationships)
│   └── evaluation/               # Metrik, analisis hasil, grafik, kalibrasi threshold, error analysis
├── notebooks/
│   └── colab_experiments.ipynb   # Notebook Google Colab (E1–E5 + UnivFD v2)
├── experiments/
│   ├── configs/                  # Konfigurasi hyperparameter & random seed
│   ├── results/                  # Output metrik (JSON) & prediksi per gambar (CSV)
│   └── checkpoints/              # Bobot model hasil training (tidak di-commit ke Git)
├── app/
│   ├── streamlit_app.py          # Aplikasi web deteksi (Streamlit)
│   └── explainability.py         # Visualisasi Grad-CAM (NPR/CNN) & Saliency (UnivFD)
└── docs/
    ├── ai_usage_log.md           # Log penggunaan AI selama project
    ├── user_testing/             # Formulir persetujuan & catatan sesi user testing
    └── report/                   # Draft technical report (.md & .docx) + grafik/figures
```

---

## Cara Menjalankan (Quick Start)

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Unduh Dataset
```bash
# Unduh CIFAKE (~50 MB) dan subset seimbang GenImage (3.950 gambar)
python src/data/download_datasets.py --cifake --genimage

# (Opsional) Bangun dataset train_v2 (6.000 train + 1.000 val) untuk UnivFD v2 Calibrated
python src/data/build_train_v2.py --genimage-dir data/genimage --out-dir data/train_v2
```

### 3. Training & Evaluasi Eksperimen
```bash
# Baseline Klasik (CPU)
python -m src.models.baseline_svm.train_svm --data-dir data/genimage --run-name baseline_svm_default

# Model Deep Learning (disarankan dengan GPU / Google Colab via notebooks/colab_experiments.ipynb)
python -m src.train --model resnet50 --run-name e1_resnet50_default --epochs 10 --lr 1e-4 --seed 42
python -m src.train --model univfd   --run-name e1_univfd_default   --epochs 10 --lr 1e-3 --seed 42
python -m src.train --model npr      --run-name e1_npr_default      --epochs 10 --lr 2e-4 --seed 42
```

### 4. Analisis Hasil & Grafik Laporan
```bash
python src/evaluation/analyze_results.py
python src/evaluation/error_analysis.py
```

### 5. Menjalankan Aplikasi Web Streamlit
Pastikan checkpoint terbaik (mis. `univfd_v2_calibrated_best.pt`) sudah berada di `experiments/checkpoints/`, lalu jalankan:
```bash
streamlit run app/streamlit_app.py
```

---

## Aturan Reproducibility & Etika
1. Semua eksperimen menggunakan `random seed=42` dan split `train/val/test` yang sama.
2. Generator uji dipisahkan dari generator training untuk mencegah *data leakage*.
3. Semua model dilatih ulang oleh tim (tidak memakai bobot detektor *pretrained* dari repositori paper secara langsung untuk inferensi saja).
4. Test set kondisi nyata tidak memuat wajah atau data pribadi orang lain tanpa izin.
5. Semua angka metrik dan feedback user testing berasal dari hasil eksperimen dan sesi nyata.
