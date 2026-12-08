# Deteksi Gambar Buatan AI — Evaluasi Robustness (UnivFD vs NPR)

Final Project **COMP6826001 Deep Learning** — BINUS University (2026/2027, Semester Ganjil).

**Tim:**
- **Muhammad Faiqi Harumantaka (2802445753):** Pipeline data, training, eksperimen, aplikasi web.
- **Evan Jonathan Tjahjadi (2802446030):** Pengumpulan test set media sosial, user testing, error analysis, AI usage log, laporan.

## Struktur Folder

```text
.
├── data/
│   ├── genimage/                 # Subset dataset GenImage (tidak di-commit ke Git)
│   ├── cifake/                   # Dataset cadangan CIFAKE (tidak di-commit ke Git)
│   └── real_world_testset/       # Test set buatan tim (original, WhatsApp, Instagram)
│       ├── original/{real,ai}/
│       ├── whatsapp/{real,ai}/
│       ├── instagram/{real,ai}/
│       └── metadata.csv          # Pencatatan sumber, generator, & kondisi kompresi
├── src/
│   ├── data/                     # Preprocessing (crop vs resize, augmentasi JPEG/blur)
│   ├── models/
│   │   ├── baseline_svm/         # Baseline klasik (fitur warna/frekuensi + SVM)
│   │   ├── baseline_resnet/      # Baseline CNN (ResNet-50)
│   │   ├── univfd/               # Metode A: UnivFD (CLIP-ViT + linear probe)
│   │   └── npr/                  # Metode B: NPR (Neighboring Pixel Relationships)
│   └── evaluation/               # Metrik, confusion matrix, delta robustness, error analysis
├── notebooks/                    # Notebook eksperimen (Colab / Kaggle)
├── experiments/
│   ├── configs/                  # Konfigurasi hyperparameter & random seed
│   ├── results/                  # Output metrik & prediksi per gambar (CSV/JSON)
│   └── checkpoints/              # Bobot model hasil training (tidak di-commit ke Git)
├── app/                          # Aplikasi web (Streamlit / FastAPI + Grad-CAM)
└── docs/
    ├── ai_usage_log.md           # Log penggunaan AI selama project
    ├── user_testing/             # Formulir persetujuan & catatan sesi user testing
    └── report/                   # Draft technical report & grafik/gambar
```

## Aturan Reproducibility & Etika
1. Semua eksperimen menggunakan `random seed` dan split `train/val/test` yang sama.
2. Generator uji dipisahkan dari generator training untuk mencegah *data leakage*.
3. Semua model dilatih ulang oleh tim (tidak memakai bobot pretrained dari repo paper secara langsung untuk inferensi saja).
4. Test set kondisi nyata tidak boleh memuat wajah atau data pribadi orang lain tanpa izin tertulis.
5. Semua angka metrik dan feedback user testing harus berasal dari hasil eksperimen dan sesi nyata.
