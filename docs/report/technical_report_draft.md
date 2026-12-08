# Evaluasi Robustness Detektor Gambar Buatan AI terhadap Kompresi Media Sosial dan Generator Baru: Studi Perbandingan Pendekatan Fitur Semantik (UnivFD) dan Artefak Piksel (NPR)

**Mata Kuliah:** COMP6826001 — Deep Learning  
**Program Studi:** Computer Science, School of Computer Science, BINUS University  
**Semester / Tahun Akademik:** Ganjil 2026/2027 *(sesuaikan dengan tahun akademik LMS jika perlu)*  
**Tim Penulis:**
- **Muhammad Faiqi Harumantaka** (2802445753)
- **Evan Jonathan Tjahjadi** (2802446030)

**Deliverables:**
- Repository Kode: `[TODO: masukkan URL GitHub repository tim]`
- Video Demo (< 5 menit): `[TODO: masukkan URL YouTube / link MP4]`

---

## Abstract

Detektor gambar buatan AI (*AI-generated image detectors*) sering melaporkan akurasi tinggi pada *benchmark* ideal, tetapi performanya menurun tajam ketika menghadapi gambar yang dikompresi ulang oleh platform media sosial maupun gambar dari generator yang tidak terlihat saat *training*. Penelitian ini membandingkan secara empiris empat pendekatan deteksi gambar buatan AI yang dilatih ulang dari awal/fine-tune oleh tim pada protokol eksperimen terkontrol: **Baseline Klasik** (statistik warna + spektrum frekuensi 2D FFT + RBF-SVM), **Baseline CNN** (ResNet-50), **Metode A — UnivFD** (*frozen* CLIP ViT-L/14 + *linear probe* berbasis fitur semantik), dan **Metode B — NPR** (*Neighboring Pixel Relationships* + *truncated* ResNet-50 berbasis artefak piksel lokal).

Eksperimen dilakukan pada subset seimbang **GenImage** (2.000 *train* `Real` vs `SD15`, 500 *validation*, dan 1.450 *test* lintas 7 generator) serta *test set* kondisi nyata yang melewati kompresi **WhatsApp** (penurunan ukuran file ~84–85%) dan **Instagram** pada generator modern (**SDXL** dan **SD 3**). Hasil menunjukkan bahwa pada *GenImage* bersih, **NPR** mencapai AUC-ROC tertinggi (`0.9348`), diikuti **UnivFD** (`0.8664`), jauh melampaui **ResNet-50** (`0.7389`) dan **Baseline SVM** (`0.7029`). Namun, ketika diuji pada kompresi JPEG berat (`Q=30`) dan generator modern + WhatsApp, **NPR** tanpa augmentasi mengalami kolaps tajam ($\Delta\text{AUC} = -0.3090$ pada JPEG Q30; AUC WhatsApp `0.5142`), sedangkan **UnivFD** tetap paling tangguh (`0.8116` tanpa augmentasi; `0.8428` dengan augmentasi JPEG+Blur). Pengujian *preprocessing* juga mengonfirmasi bahwa *crop* jauh lebih unggul dibandingkan *resize* (selisih AUC hingga `-0.1888`). Sebagai iterasi perbaikan *deployment* untuk menekan *false positive* pada foto asli, model **`univfd_v2_calibrated`** dilatih pada 6.000 data lebih beragam dengan L2-normalisasi fitur CLIP dan penalti *false positive* (`pos_weight=0.7`), meningkatkan AUC WhatsApp menjadi **`0.8948`** ($\Delta = -0.0004$) dengan *Balanced Accuracy* `81.0%` (`Acc Real 88%`, `Acc AI 74%` pada *threshold* `0.45`) dan diimplementasikan ke dalam aplikasi web Streamlit lengkap dengan visualisasi area berpengaruh serta peringatan ketidakpastian kompresi.

---

## 1. Introduction

### 1.1 Latar Belakang
Perkembangan pesat model generatif berbasis *diffusion* dan *generative adversarial networks* (GAN) memungkinkan siapa saja menghasilkan gambar fotorealistis dalam hitungan detik. Di Indonesia, penyebaran gambar paling masif terjadi melalui aplikasi pesan instan dan media sosial seperti **WhatsApp** dan **Instagram**. Setiap kali sebuah gambar dikirim atau diunggah ulang, platform-platform tersebut menerapkan kompresi *lossy* dan *re-encoding* untuk menghemat *bandwidth*.

Meskipun banyak detektor gambar buatan AI melaporkan akurasi tinggi pada dataset *benchmark* bersih, studi terbaru tahun 2025 (AIGIBench dan RRDataset) menunjukkan bahwa kinerja detektor sering merosot tajam pada dua kondisi nyata: (1) gambar yang mengalami degradasi kompresi media sosial, dan (2) gambar yang berasal dari generator AI lebih baru dibandingkan data *training*. Membedakan gambar AI modern dari foto asli tidak dapat dilakukan dengan aturan manual atau fitur sederhana karena jejak generatif sangat halus dan tersebar di level piksel maupun semantik.

### 1.2 Rumusan Masalah (*Problem Statement*)
Belum jelas apakah detektor gambar buatan AI berbasis paper terkini tetap andal pada kondisi nyata pengguna Indonesia—yaitu gambar yang dikompresi ulang oleh media sosial (WhatsApp dan Instagram) serta gambar dari generator yang lebih baru dibandingkan data *training*.

### 1.3 Pertanyaan Penelitian (*Research Questions*)
1. **RQ1:** Seberapa besar keunggulan model Deep Learning dibanding baseline klasik untuk membedakan gambar asli dan buatan AI?
2. **RQ2:** Pendekatan mana yang lebih tahan terhadap kompresi berulang media sosial: fitur semantik dari *encoder pretrained* yang dibekukan (**UnivFD**) atau representasi artefak piksel lokal (**NPR**)?
3. **RQ3:** Pendekatan mana yang lebih baik menggeneralisasi ke generator yang tidak dilihat saat *training*?
4. **RQ4:** Apakah augmentasi kompresi JPEG dan *blur* saat *training* mengurangi penurunan performa pada gambar media sosial?

### 1.4 Tujuan dan Ruang Lingkup
Tujuan project ini adalah: (1) mengimplementasikan dan melatih ulang dua metode *peer-reviewed* (**UnivFD** dan **NPR**) beserta baseline klasik (SVM) dan baseline CNN (ResNet-50); (2) menjawab RQ1–RQ4 melalui eksperimen terstruktur; (3) membangun *test set* kondisi nyata melalui WhatsApp dan Instagram; (4) menganalisis kelayakan *deployment* (akurasi, *robustness*, waktu inferensi, ukuran model, dan risiko salah tuduh); serta (5) membangun aplikasi web deteksi berbasis Streamlit dengan penjelasan visual.

**Ruang lingkup:** Project ini berfokus pada **gambar diam** (bukan video atau *deepfake* wajah) untuk klasifikasi seluruh gambar (asli vs buatan AI), bukan lokalisasi area yang diedit sebagian. Kontribusi utama berada pada reproduksi, perbandingan terkontrol, kalibrasi *threshold*, dan pengujian kondisi nyata.

---

## 2. Related Work

Dua paper *peer-reviewed* menjadi fondasi utama karena mewakili dua paradigma deteksi yang saling bertolak belakang:
- **UnivFD (Ojha et al., CVPR 2023) [1]:** Mengkritik detektor CNN standar yang cenderung *overfit* pada artefak spesifik generator *training*, sehingga kelas "asli" berubah menjadi kelas penampung untuk segala sesuatu yang tidak dikenali. UnivFD membekukan (*freeze*) *visual encoder* **CLIP-ViT** *pretrained* dan hanya melatih *linear probe* (atau *nearest neighbor*) di atas fitur semantik tersebut.
- **NPR (Tan et al., CVPR 2024) [2]:** Menunjukkan bahwa lapisan *upsampling* pada GAN dan *diffusion* meninggalkan ketergantungan lokal antar piksel dalam blok $2 \times 2$. Transformasi *Neighboring Pixel Relationships* (NPR) menangkap selisih lokal tersebut sebelum dimasukkan ke classifier CNN ringan berbasis ResNet-50 terpotong.

Motivasi pengujian lintas generator dan degradasi media sosial berlandaskan literatur berikut:
- **GenImage (Zhu et al., NeurIPS 2023) [3]:** Benchmark skala besar (>1 juta pasangan gambar asli ImageNet dan gambar AI dari 8 generator) untuk mengevaluasi generalisasi lintas generator dan degradasi gambar.
- **AIGIBench (Li et al., NeurIPS 2025) [4]:** Menunjukkan bahwa banyak detektor gagal pada model *text-to-image* baru serta sensitif terhadap *preprocessing* (seperti *resize* vs *crop*) dan degradasi media sosial.
- **RRDataset (Li et al., ICCV 2025) [5]:** Mengevaluasi 17 detektor dan 10 *vision-language models* pada gambar yang dibagikan berulang kali lewat media sosial.
- **CIFAKE (Bird & Lotfi, 2023) [6]:** Dataset 120.000 gambar (CIFAR-10 [7] + Stable Diffusion v1.4) resolusi $32 \times 32$ yang disiapkan sebagai dataset cadangan.

---

## 3. Methodology

### 3.1 Dataset, Sumber, dan Lisensi
| Dataset | Sumber & Lisensi | Jumlah & Komposisi | Peran dalam Project |
|---|---|---|---|
| **GenImage (Subset)** | Mirror Hugging Face `TheKernel01/Tiny-GenImage` (lisensi `CC-BY-NC-SA-4.0`; foto asli mengikuti ImageNet) | **3.950 gambar PNG:** Train 2.000 (`1.000 Real` + `1.000 SD15`), Val 500 (`250 Real` + `250 SD15`), Test 1.450 dari split terpisah (`400 Real` + 150 per generator: `SD15`, `Wukong`, `GLIDE`, `Midjourney`, `VQDM`, `ADM`, `BigGAN`) | Training utama (E1–E5) dan evaluasi lintas generator (bebas *data leakage*) |
| **Test Set Kondisi Nyata (WA & IG)** | Sumber `Rajarshi-Roy-research/Defactify_Image_Dataset` (split `test`), diproses ulang oleh tim lewat WhatsApp & Instagram | **300 gambar:** 50 `Real` (MS COCO, $\ge 600$ px) + 50 `AI` ($1024 \times 1024$: 25 `SDXL` + 25 `SD 3`) dalam 3 kondisi (`original`, `whatsapp`, `instagram`) | Uji *robustness* kompresi media sosial (RQ2) & generator lebih baru (RQ3) |
| **Train v2 (Iterasi Deployment)** | Gabungan `GenImage train` + `Defactify` (hanya split `train` & `validation`) | **6.000 Train** (`1.000 ImageNet Real + 2.000 MS COCO Real` vs `1.000 SD15 + 2.000 AI multi-generator`) + **1.000 Val** | Perbaikan *false positive* khusus model produksi Streamlit (`univfd_v2_calibrated`) |
| **CIFAKE (Cadangan)** | `dragonintelligence/CIFAKE-image-dataset` (lisensi MIT; mengutip CIFAR-10 [7]) | 100.000 train + 20.000 test ($32 \times 32$, Parquet) | Dataset cadangan sesuai proposal |

**Verifikasi Kompresi Media Sosial:** Sebelum evaluasi, tim memverifikasi hash MD5 dan ukuran file pada *test set* kondisi nyata. Seluruh gambar (`0/50` identik MD5) benar-benar diproses ulang:
- **WhatsApp (mode standar):** Mengonversi PNG $\rightarrow$ JPEG dengan penurunan ukuran file sangat besar: `Real` dari rata-rata `257.6 KB` $\rightarrow$ **`40.4 KB` (-84%)** dan `AI` dari `768.5 KB` $\rightarrow$ **`118.1 KB` (-85%)**.
- **Instagram:** Melakukan *re-encoding* PNG dengan penurunan ukuran ringan: `Real` `257.6 KB` $\rightarrow$ `253.0 KB` (-1.8%) dan `AI` `768.5 KB` $\rightarrow$ `744.8 KB` (-3.1%).

*(Catatan: Tim juga sempat menguji sampel dataset Kaggle beresolusi $256 \times 256$ (~9 KB), namun pemeriksaan MD5 menemukan 50/50 file melewati WA/IG secara *pass-through* tanpa kompresi ulang, sehingga diganti dengan gambar PNG resolusi tinggi agar pengujian RQ2 valid secara eksperimental).*

### 3.2 Preprocessing dan Augmentasi
- **Crop vs Resize:** Secara *default*, seluruh gambar di-*pad* (jika lebih kecil dari 224 px) lalu di-*crop* (`RandomCrop(224)` saat *train*, `CenterCrop(224)` saat *val/test*) alih-alih di-*resize*, guna menjaga jejak piksel frekuensi tinggi. Mode *resize* (`Resize((224, 224))`) diuji terpisah pada **Eksperimen E5**.
- **Normalisasi:** Statistik CLIP (`mean=(0.4815, 0.4578, 0.4082)`, `std=(0.2686, 0.2613, 0.2758)`) untuk UnivFD; statistik ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`) untuk ResNet-50 dan NPR.
- **Augmentasi E4:** Kompresi JPEG acak ($p=0.5$, kualitas $Q \in [30, 95]$) dan *Gaussian blur* acak ($p=0.5$, $\sigma \in [0.1, 2.0]$).

### 3.3 Arsitektur Model dan Setup Training
Keempat model dilatih ulang oleh tim (tidak memakai bobot detektor *pretrained* dari repositori paper secara langsung):
1. **Baseline Klasik (`baseline_svm`):** Ekstraksi 104 fitur buatan tangan (statistik warna RGB & HSV + histogram 8-bin + profil radial magnitudo 2D FFT 32-bin) $\rightarrow$ `StandardScaler` $\rightarrow$ `SVC(kernel='rbf', C=1.0, probability=True)`.
2. **Baseline CNN (`resnet50`):** ResNet-50 [9] *pretrained* ImageNet (`IMAGENET1K_V2`), seluruh jaringan di-*fine-tune* dengan *head* `nn.Linear(2048, 1)` (`lr=1e-4`, 10 *epoch*).
3. **Metode A — UnivFD (`univfd`):** Encoder visual CLIP ViT-L/14 [8] (`open_clip`, bobot `openai`) dibekukan sepenuhnya (`requires_grad=False`, 303,966,208 parameter *frozen*) + *linear probe* `nn.Linear(768, 1)` (hanya **769 parameter dilatih**, `lr=1e-3`, 10 *epoch*).
4. **Metode B — NPR (`npr`):** Transformasi piksel lokal $\text{NPR}(x) = x - \text{Upsample}_{\text{nearest}}(\text{Downsample}_{\text{nearest}}(x, 0.5))$ dikalikan $2/3$, dimasukkan ke *truncated* ResNet-50 (stem + `layer1` + `layer2` + `AdaptiveAvgPool2d` + `nn.Linear(512, 1)`, `lr=2e-4`, 10 *epoch*).

Seluruh model DL menggunakan `BCEWithLogitsLoss`, optimizer `AdamW` (`weight_decay=1e-4`), `CosineAnnealingLR`, `batch_size=32`, dan `seed=42` pada GPU **NVIDIA T4** (Google Colab). Model terbaik dipilih berdasarkan `val_auc` tertinggi.

### 3.4 Metrik Evaluasi
Untuk menghindari bias metrik gabungan, evaluasi mencatat: **Accuracy terpisah** (`Acc Real` dan `Acc AI`), **Precision, Recall, F1**, **AUC-ROC**, **Average Precision (AP)**, **Confusion Matrix**, **Penurunan Performa ($\Delta$ AUC)** dari kondisi orisinal ke terkompresi, serta metrik kelayakan *deployment* (**waktu inferensi ms/gambar** dan **ukuran checkpoint MB**).

---

## 4. Implementation & Results

### 4.1 Eksperimen E1 & E2: Perbandingan Model dan Generalisasi Lintas Generator (RQ1 & RQ3)

Tabel berikut merangkum performa seluruh model pada *test split* **GenImage** (1.450 gambar; dilatih hanya pada `Real` vs `SD15`):

| Model / Run | Acc Overall | Acc Real | Acc AI | F1 | AUC Overall | SD15 (*In-domain*) | Wukong | GLIDE | Midjourney | VQDM | ADM | BigGAN (*GAN*) | Inferensi (ms/img) | Ukuran (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_svm_default` | 58.97% | 78.0% | 51.7% | 0.6460 | `0.7029` | 0.9191 | 0.8679 | 0.7803 | 0.7295 | 0.7279 | 0.6219 | 0.2739 | 31.11 | 0.91 |
| `e1_resnet50_default` | 64.14% | 78.5% | 58.7% | 0.7032 | `0.7389` | 0.9896 | 0.9815 | 0.7943 | 0.8348 | 0.6435 | 0.6527 | 0.2762 | 11.89 | 90.00 |
| `e1_univfd_default` | **79.31%** | 64.3% | **85.1%** | **0.8562** | `0.8664` | 0.9136 | 0.9700 | 0.8300 | 0.9344 | 0.8039 | 0.7504 | **0.8625** | 49.96 | 1159.67 |
| `e1_npr_default` | 59.66% | **99.5%** | 44.5% | 0.6149 | **`0.9348`** | **0.9966** | **0.9924** | **0.9913** | **0.9705** | **0.9496** | **0.9193** | 0.7240 | **10.60** | **5.60** |

![Perbandingan AUC Lintas Generator](figures/fig1_cross_generator_auc.png)

**Analisis RQ1 & RQ3 (GenImage):**
- **Keunggulan DL (RQ1):** Baik **NPR** (`0.9348`) maupun **UnivFD** (`0.8664`) mengungguli **Baseline SVM** (`0.7029`) secara telak. Baseline SVM dan ResNet-50 standar sama-sama gagal menggeneralisasi ke arsitektur berbeda seperti **BigGAN** (AUC `0.2739` dan `0.2762`), mengonfirmasi kritik paper UnivFD bahwa detektor CNN standar terlalu terpaku pada artefak generator *training* (`SD15`).
- **Peran Threshold:** Meskipun `e1_npr_default` memiliki AUC tertinggi (`0.9348`), akurasinya pada *threshold* default `0.5` hanya `59.66%` (`Acc Real 99.5%` vs `Acc AI 44.5%`), menunjukkan distribusi skor probabilitas yang miring ke bawah dan perlunya kalibrasi *threshold*.

---

### 4.2 Eksperimen E3 & E4: Robustness Kompresi JPEG Sintetis dan Media Sosial (RQ2 & RQ4)

#### A. Kompresi JPEG Sintetis (GenImage Test, AUC-ROC & $\Delta$ terhadap Original)
| Model / Run | Original | JPEG Q=90 ($\Delta$) | JPEG Q=70 ($\Delta$) | JPEG Q=50 ($\Delta$) | JPEG Q=30 ($\Delta$) |
|---|---:|---:|---:|---:|---:|
| `e1_npr_default` (No Aug) | **0.9348** | 0.7512 (-0.1836) | 0.7272 (-0.2076) | 0.6777 (-0.2571) | 0.6258 (**-0.3090**) |
| `e1_resnet50_default` (No Aug) | 0.7389 | 0.6851 (-0.0538) | 0.6471 (-0.0918) | 0.5906 (-0.1483) | 0.5303 (-0.2086) |
| `e1_univfd_default` (No Aug) | 0.8664 | 0.7277 (-0.1387) | 0.6800 (-0.1864) | 0.6619 (-0.2045) | **0.6475** (-0.2189) |
| `e4_npr_aug` (+Aug) | 0.7694 | 0.7092 (-0.0602) | 0.7090 (-0.0604) | 0.6648 (-0.1046) | 0.6018 (-0.1676) |
| `e4_resnet50_aug` (+Aug) | 0.6292 | 0.6339 (+0.0047) | 0.6340 (+0.0048) | 0.6197 (-0.0095) | 0.5938 (**-0.0354**) |
| `e4_univfd_aug` (+Aug) | 0.6433 | 0.6096 (-0.0337) | 0.5872 (-0.0561) | 0.5791 (-0.0642) | 0.5754 (-0.0679) |

![Robustness terhadap Kompresi JPEG Sintetis](figures/fig2_jpeg_robustness.png)

#### B. Test Set Kondisi Nyata (`SDXL` + `SD 3`: Original vs WhatsApp vs Instagram)
| Model / Run | Original AUC | WhatsApp AUC ($\Delta$) | Instagram AUC ($\Delta$) | WhatsApp Bal. Acc (Thr Optimal) |
|---|---:|---:|---:|---|
| `e1_npr_default` (No Aug) | 0.5242 | 0.5142 (-0.0100) | 0.5242 (0.0000) | 51.0% (thr `0.05`, kolaps) |
| `e1_resnet50_default` (No Aug) | 0.4832 | 0.4792 (-0.0040) | 0.4832 (0.0000) | — (di bawah acak) |
| `e1_univfd_default` (No Aug) | 0.8188 | 0.8116 (-0.0072) | 0.8188 (0.0000) | 73.0% (thr `0.72`: Real 74%, AI 72%) |
| `e4_npr_aug` (+Aug) | 0.7012 | 0.6936 (-0.0076) | 0.7012 (0.0000) | 67.0% (thr `0.13`: Real 52%, AI 82%) |
| `e4_resnet50_aug` (+Aug) | 0.5664 | 0.5620 (-0.0044) | 0.5664 (0.0000) | — |
| `e4_univfd_aug` (+Aug) | **0.8532** | **0.8428** (-0.0104) | **0.8532** (0.0000) | **79.0%** (thr `0.78`: Real 82%, AI 76%) |

![Evaluasi Test Set Kondisi Nyata WA vs IG](figures/fig3_realworld_wa_ig.png)

**Analisis RQ2 & RQ4:**
- **UnivFD jauh lebih tangguh daripada NPR pada kondisi nyata (RQ2):** Pada generator modern (`SDXL` & `SD 3`) + kompresi WhatsApp, **UnivFD** mencapai AUC `0.8116` (tanpa aug) dan `0.8428` (+aug), sedangkan **NPR** tanpa augmentasi anjlok ke `0.5142` (hampir tebakan acak). Hal ini membuktikan bahwa fitur semantik global CLIP lebih tahan terhadap hilangnya artefak piksel halus akibat kompresi *lossy* dan perubahan arsitektur generator.
- **Efek Augmentasi JPEG+Blur (RQ4):** Augmentasi menimbulkan *trade-off*: menurunkan AUC pada gambar GenImage bersih (`NPR: 0.9348 -> 0.7694`), **tetapi** memangkas drastis penurunan performa ($\Delta$) saat gambar terkompresi dan **meningkatkan AUC seluruh model secara nyata pada test set WhatsApp + generator baru** (`NPR: +0.1794`, `UnivFD: +0.0312`, `ResNet-50: +0.0828`).

---

### 4.3 Eksperimen E5: Pengaruh Preprocessing Crop vs Resize
| Model | Preprocessing `Crop` (Default) | Preprocessing `Resize` (E5) | Selisih ($\Delta$ AUC) |
|---|---:|---:|---:|
| **NPR (E1 vs E5)** | **0.9348** | 0.8291 | **-0.1057** |
| **UnivFD (E1 vs E5)** | **0.8664** | 0.6776 | **-0.1888** |

Hasil ini mengonfirmasi hipotesis proposal: *resize* merusak frekuensi spasial dan pola piksel halus sehingga menurunkan performa deteksi secara tajam pada kedua pendekatan.

---

### 4.4 Kalibrasi Threshold & Iterasi Perbaikan Model Deployment (`univfd_v2_calibrated`)

Pada *error analysis* awal terhadap `e4_univfd_aug` di WhatsApp, penggunaan *threshold* default `0.50` menghasilkan **44/50 False Positive** (`Acc Real = 12%`) karena rata-rata probabilitas foto asli bergeser naik ke `0.676`. Kalibrasi *threshold* ke **`0.78`** langsung menekan *False Positive* dari 44 menjadi **9** (`Acc Real = 82%`, `Acc AI = 76%`, *Balanced Acc* `79.0%`).

![Trade-off Threshold](figures/fig4_threshold_tradeoff.png)
![Confusion Matrix Sebelum vs Sesudah Kalibrasi](figures/fig5_confusion_matrices.png)

Namun, saat pengujian langsung di prototipe Streamlit menggunakan foto asli modern, beberapa foto asli masih mendapat skor $\ge 0.80$ akibat *domain shift* (kelas *Real* pada GenImage 100% berasal dari ImageNet lama). Oleh karena itu, tim melakukan iterasi perbaikan **`univfd_v2_calibrated`** dengan: (1) memperluas data training menjadi **6.000 gambar beragam** (menambahkan 2.000 foto asli MS COCO dan 2.000 gambar AI multi-generator dari split `train` Defactify, bebas *data leakage*), (2) **L2-normalisasi fitur CLIP**, dan (3) **penalti False Positive (`pos_weight=0.7`)**.

| Metrik Evaluasi | `e4_univfd_aug` (2.000 data) | **`univfd_v2_calibrated` (6.000 data)** | Peningkatan |
|---|---:|---:|---:|
| **GenImage Test AUC** | 0.6433 | **0.7761** | +0.1328 |
| **Real-World Original AUC** | 0.8532 | **0.8952** | +0.0420 |
| **Real-World WhatsApp AUC** | 0.8428 | **0.8948** ($\Delta = -0.0004$) | +0.0520 |
| **Balanced Acc WhatsApp (Thr Optimal)** | 79.0% (`thr=0.78`) | **81.0%** (`thr=0.45`) | +2.0% |
| **Acc Foto Asli WhatsApp** | 82% (9 FP) | **88%** (6 FP) | FP turun 33% |
| **Foto Asli dengan Skor $\ge 0.80$** | Ada | **0 / 50 (0%)** | Teratasi |

---

### 4.5 Implementasi Aplikasi Web & Hasil User Testing
Aplikasi web dibangun menggunakan **Python, PyTorch, dan Streamlit** (`app/streamlit_app.py`) dengan alur: (1) unggah gambar, (2) *preprocessing* `CenterCrop(224)` + opsi **5-Crop TTA** untuk menstabilkan prediksi pada foto asli, (3) inferensi menggunakan model terpilih (`univfd_v2_calibrated` sebagai default dengan kategori **Rendah** `< 0.42`, **Sedang** `0.42–0.47`, **Tinggi** $\ge 0.48$), (4) visualisasi area berpengaruh (*Saliency Heatmap* untuk UnivFD / *Grad-CAM* untuk NPR), dan (5) peringatan ketidakpastian kompresi.

**Hasil User Testing (5–10 Peserta Target User):**
> `[TODO: Isi bagian ini setelah sesi User Testing nyata selesai. Jangan membuat data palsu! Cantumkan: jumlah peserta (mahasiswa & pengurus media kampus), ringkasan skor rata-rata kemudahan pakai (1–5), kejelasan skor & heatmap (1–5), pengaruh ke keputusan membagikan gambar, serta kutipan feedback asli peserta.]`

---

## 5. Discussion & Limitations

### 5.1 Error Analysis (Pola Kegagalan)
1. **Kolapsnya NPR tanpa augmentasi di bawah kompresi JPEG:** Pada `e1_npr_default`, rata-rata `prob_fake` gambar AI anjlok dari `0.4419` (GenImage original) menjadi `0.0222` (JPEG Q90) dan `0.0014` (WhatsApp). Kompresi JPEG menghapus korelasi piksel $2 \times 2$ sehingga seluruh 50/50 gambar AI WhatsApp lolos sebagai *Real* (`FN = 50`).
2. **Generator yang lebih baru lebih sulit dideteksi (`SD 3` vs `SDXL`):** Pada `e4_univfd_aug` (threshold `0.78`), akurasi deteksi **SDXL** mencapai **84%**, sedangkan **SD 3** (arsitektur *diffusion* lebih baru) turun ke **64%**.
3. **Sisa Kesalahan pada Foto Uji Nyata (`Test image`):**
   > `[TODO: Tambahkan 2–3 contoh nyata dari folder 'Test image' yang sempat meleset saat kamu uji di Streamlit — misalnya jelaskan karakteristik visual gambar tersebut seperti pencahayaan/bokeh/kompresi/objek, skor yang keluar, dan mengapa model keliru.]`

### 5.2 Trade-off Kelayakan Deployment
- **UnivFD (`univfd_v2_calibrated`):** Paling tangguh di generator baru dan WhatsApp (AUC `0.8948`), namun ukuran *checkpoint* besar (`1.16 GB` termasuk *backbone* CLIP ViT-L/14) dengan waktu inferensi ~50 ms/gambar di GPU T4. *(Catatan teknis: karena encoder CLIP dibekukan, bobot terlatih sebenarnya hanya lapisan linear ~10 KB).*
- **NPR (`e4_npr_aug`):** Sangat ringan (`5.6 MB`) dan cepat (`10.6 ms/gambar`) serta mendukung Grad-CAM CNN langsung, tetapi kalah jauh dalam generalisasi ke generator modern (`AUC 0.6936` di WhatsApp).

### 5.3 Keterbatasan dan Etika (*Responsible AI*)
- **Keterbatasan:** (1) Generator AI terus berevolusi sehingga detektor memerlukan pembaruan data berkala; (2) *test set* media sosial berukuran kecil (100 sumber $\times$ 3 kondisi = 300 gambar) sehingga temuannya bersifat indikatif; (3) sistem hanya menangani gambar diam utuh, bukan video atau *inpainting* sebagian.
- **Etika & Mitigasi Risiko:** Salah menuduh foto asli sebagai buatan AI (*false positive*) berisiko merugikan pemilik foto. Oleh karena itu, aplikasi secara eksplisit menampilkan **skor probabilitas + kategori keyakinan (Rendah/Sedang/Tinggi) + peringatan kompresi**, bukan vonis biner mutlak. Selain itu, model detektor secara teoritis dapat dimanfaatkan pelaku untuk menguji gambar palsu agar lolos deteksi (*adversarial evasion*); risiko ini menuntut deteksi otomatis selalu didampingi verifikasi sumber manusia. Seluruh dataset yang digunakan mematuhi lisensi masing-masing dan tidak memuat data pribadi tanpa izin.

---

## 6. Conclusion & Future Work

Penelitian ini berhasil menjawab keempat pertanyaan penelitian secara empiris: (1) model Deep Learning berbasis fitur semantik (**UnivFD**) dan artefak piksel (**NPR**) mengungguli baseline klasik SVM secara jelas pada *GenImage*; (2) **UnivFD** terbukti jauh lebih tahan terhadap kompresi JPEG/WhatsApp dan generator modern (`SDXL`, `SD 3`) dibandingkan **NPR** yang sangat sensitif terhadap kompresi *lossy*; (3) augmentasi JPEG+Blur menurunkan performa pada data bersih namun secara konsisten memperkuat *robustness* pada kompresi media sosial dan generator baru; serta (4) *preprocessing crop* jauh lebih unggul dibanding *resize*. Iterasi **`univfd_v2_calibrated`** dengan 6.000 data beragam, L2-normalisasi, dan penalti *false positive* menghasilkan AUC WhatsApp **`0.8948`** dan *Balanced Accuracy* **`81.0%`**, dan berhasil diimplementasikan ke dalam aplikasi web Streamlit.

**Future Work:** (1) menggabungkan fitur semantik (UnivFD) dan artefak frekuensi/piksel (NPR) dalam arsitektur *ensemble* terkalibrasi; (2) menguji kompresi berulang (*multi-hop forwarding* di WhatsApp) dan generator video/inpainting; serta (3) mengekspor hanya bobot *linear head* (~10 KB) untuk *deployment* ringan di server publik.

---

## 7. References

1. U. Ojha, Y. Li, and Y. J. Lee, "Towards Universal Fake Image Detectors that Generalize Across Generative Models," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2023, pp. 24480–24489. arXiv:2302.10174.
2. C. Tan, H. Liu, Y. Zhao, S. Wei, G. Gu, P. Liu, and Y. Wei, "Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 28130–28139.
3. M. Zhu et al., "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023. arXiv:2306.08571.
4. Z. Li, J. Yan, Z. He, K. Zeng, W. Jiang, L. Xiong, and Z. Fu, "Is Artificial Intelligence Generated Image Detection a Solved Problem?," in *NeurIPS Datasets and Benchmarks Track*, 2025. arXiv:2505.12335.
5. C. Li et al., "Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated Image Detection in Challenging Scenarios," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2025, pp. 20379–20389.
6. J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images," *IEEE Access*, vol. 12, pp. 15642–15650, 2024.
7. A. Krizhevsky and G. Hinton, "Learning Multiple Layers of Features from Tiny Images," Technical Report, Univ. of Toronto, 2009.
8. A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," in *Proc. Int. Conf. Machine Learning (ICML)*, 2021, pp. 8748–8763.
9. K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.
10. R. Roy et al., "Defactify Image Dataset: A Comprehensive Benchmark for Human vs. AI-Generated Image Detection," Hugging Face Dataset (`Rajarshi-Roy-research/Defactify_Image_Dataset`), 2025.

---

## Appendix

### A. Team Contribution Statement
- **Muhammad Faiqi Harumantaka (2802445753):** Perancangan *pipeline* data, implementasi & pelatihan ulang model (Baseline SVM, ResNet-50, UnivFD, NPR, dan iterasi v2), eksekusi eksperimen E1–E5 di Google Colab, serta pengembangan aplikasi web Streamlit.
- **Evan Jonathan Tjahjadi (2802446030):** Pengumpulan & verifikasi *test set* kondisi nyata (WhatsApp & Instagram), pelaksanaan *User Testing* (5–10 peserta), *error analysis* & kalibrasi *threshold* dari hasil eksperimen, pencatatan *AI Usage Log*, serta penyusunan *Technical Report*.
- **Koordinasi:** `[TODO: sebutkan alat koordinasi tim, mis. GitHub repository, Google Drive, dan diskusi mingguan.]`

### B. Screenshots Aplikasi Web Streamlit
> `[TODO: Lampirkan 2–3 screenshot nyata aplikasi Streamlit: (1) tampilan upload & hasil foto asli, (2) tampilan hasil gambar AI + heatmap, (3) tampilan sidebar model & peringatan kompresi.]`

### C. Ringkasan AI Usage Log
> `[TODO: Salin ringkasan tabel dari docs/ai_usage_log.md sesuai penggunaan nyata tim.]`
