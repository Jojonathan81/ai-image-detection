# Evaluasi Robustness Detektor Gambar Buatan AI terhadap Kompresi Media Sosial dan Generator Baru: Studi Perbandingan Pendekatan Fitur Semantik (UnivFD) dan Artefak Piksel (NPR)

**Mata Kuliah:** COMP6826001 — Deep Learning  
**Program Studi:** Computer Science, School of Computer Science, BINUS University  
**Tahun Akademik:** 2026/2027 — Semester Ganjil  
**Tim Penulis:**
- **Muhammad Faiqi Harumantaka** (2802445753)
- **Evan Jonathan Tjahjadi** (2802446030)

**Repository Kode:** `[TODO: masukkan URL GitHub repository tim]`

---

## Abstract

Detektor gambar buatan AI sering melaporkan performa tinggi pada *benchmark* bersih, tetapi keandalannya pada gambar terkompresi media sosial dan generator baru masih perlu diuji secara terkontrol. Penelitian ini membandingkan empat pendekatan deteksi gambar buatan AI yang dilatih ulang oleh tim pada protokol eksperimen seragam: **Baseline Klasik** (statistik warna + 2D FFT + RBF-SVM), **Baseline CNN** (ResNet-50), **Metode A — UnivFD** (*frozen* CLIP ViT-L/14 + *linear probe* berbasis fitur semantik), dan **Metode B — NPR** (*Neighboring Pixel Relationships* + *truncated* ResNet-50 berbasis artefak piksel lokal).

Evaluasi dilakukan pada subset seimbang **GenImage** (2.000 *train* `Real` vs `SD15`, 500 *validation*, dan 1.450 *test* lintas 7 generator) serta *test set* kondisi nyata dari **Defactify** (`SDXL` & `SD 3` vs `MS COCO`, 100 gambar sumber) yang dikirim ulang melalui **WhatsApp** dan **Instagram**, dengan *threshold* keputusan dipilih pada *validation set* dan dilengkapi *95% bootstrap confidence interval*. Pada *GenImage* bersih, **NPR** (`AUC 0.9347`, *Balanced Acc* `78.74%`) dan **UnivFD** (`AUC 0.8664`, *Balanced Acc* `78.69%`) mengungguli **ResNet-50** (`0.7318`) dan **Baseline SVM** (`0.7200`). Pada generator modern (`SDXL`/`SD 3` orisinal), **UnivFD** mempertahankan AUC `0.8188` (95% CI `[0.7317, 0.8940]`), sedangkan **NPR** tanpa augmentasi turun ke `0.5308` (`[0.4116, 0.6439]`), menunjukkan bahwa kegagalan NPR pada data nyata disebabkan oleh **generator baru (RQ3)**, bukan kompresi media sosial. Pada uji kompresi (RQ2), pemeriksaan tingkat piksel membuktikan *re-encoding* Instagram tidak mengubah piksel (`MAE = 0.0`, $\Delta = 0.0000$), sedangkan kompresi WhatsApp (`MAE = 0.20–0.29`, ukuran turun ~84–85%) hanya mengubah AUC seluruh model sebesar `-0.0036` hingga `-0.0104` (di dalam lebar *bootstrap CI*). Bukti dampak kompresi *lossy* terlihat pada JPEG sintetis (`Q30`), di mana selisih absolut UnivFD (`0.6475`) vs NPR (`0.6294`) tipis. Augmentasi JPEG+Blur (RQ4) tidak secara konsisten memperbaiki AUC absolut pada JPEG `Q30`—hanya ResNet-50 yang membaik (`0.5260 -> 0.5938`)—meski meningkatkan AUC pada `SDXL`/`SD 3`. Iterasi perbaikan **`univfd_v2_calibrated`** mencapai AUC WhatsApp `0.8948` (`[0.8279, 0.9529]`, *Balanced Acc* `76.0%` pada *val threshold* `0.40`), dengan catatan kritis bahwa kenaikan tersebut mengandung efek *in-domain* terhadap sumber Defactify. Prototipe aplikasi web berbasis Streamlit telah dibangun lengkap dengan visualisasi area berpengaruh dan peringatan ketidakpastian kompresi.

---

## 1. Introduction

### 1.1 Latar Belakang dan Masalah Dunia Nyata
Kemajuan pesat model generatif modern—khususnya *diffusion models* dan *Generative Adversarial Networks* (GAN)—memungkinkan pembuatan gambar sintetis yang sulit dibedakan dari foto asli oleh mata manusia. Di Indonesia, distribusi gambar di ruang digital paling banyak terjadi melalui aplikasi pesan instan dan media sosial seperti **WhatsApp** dan **Instagram**, yang secara otomatis mengompresi ulang dan menyandikan ulang (*re-encode*) gambar setiap kali dibagikan.

Meskipun berbagai detektor gambar buatan AI melaporkan akurasi tinggi pada *benchmark* laboratorium yang bersih, studi terbaru tahun 2025 seperti **AIGIBench** [4] dan **RRDataset** [5] menunjukkan bahwa performa detektor sering merosot tajam pada dua kondisi nyata: (1) gambar yang telah mengalami degradasi akibat kompresi media sosial, dan (2) gambar yang dihasilkan oleh generator baru yang tidak pernah dilihat saat *training*. Membedakan gambar buatan AI dari foto asli tidak dapat diselesaikan dengan aturan manual atau fitur sederhana karena jejak generatif bersifat halus dan tersebar pada level piksel maupun semantik. Klaim bahwa masalah ini memerlukan Deep Learning dibuktikan secara empiris dalam studi ini dengan membandingkan model Deep Learning terhadap baseline pembelajaran mesin klasik.

### 1.2 Target User, Stakeholder, dan Skenario Pemakaian
**Target user dan stakeholder utama:**
- **Pengguna media sosial umum** yang ingin memeriksa indikasi keaslian sebuah gambar sebelum meneruskan atau membagikannya kembali.
- **Pengelola media kampus atau organisasi mahasiswa** yang memverifikasi foto kegiatan dan materi visual berita sebelum dipublikasikan.

**Skenario pemakaian:** Pengguna menerima gambar mencurigakan melalui grup WhatsApp, mengunggah gambar tersebut ke aplikasi web deteksi, lalu menerima skor probabilitas indikasi buatan AI, kategori keyakinan (rendah, sedang, tinggi), serta peta visual area yang paling memengaruhi prediksi. Aplikasi dirancang untuk **tidak memberikan vonis biner mutlak**, karena salah menuduh foto asli sebagai gambar palsu (*false positive*) juga berdampak merugikan bagi pemilik foto.

### 1.3 Rumusan Masalah dan Pertanyaan Penelitian
**Problem statement:** Belum jelas apakah detektor gambar buatan AI berbasis paper penelitian terkini tetap andal pada kondisi nyata pengguna Indonesia—yaitu gambar yang dikompresi ulang oleh media sosial (WhatsApp dan Instagram) serta gambar dari generator yang lebih baru dibandingkan data *training*.

**Research Questions (RQ):**
1. **RQ1:** Seberapa besar keunggulan model Deep Learning dibanding baseline klasik untuk membedakan gambar asli dan buatan AI?
2. **RQ2:** Pendekatan mana yang lebih tahan terhadap kompresi media sosial dan kompresi JPEG: fitur semantik dari *encoder pretrained* yang dibekukan (**UnivFD**) atau representasi artefak piksel lokal (**NPR**)?
3. **RQ3:** Pendekatan mana yang lebih baik menggeneralisasi ke generator yang tidak dilihat saat *training*?
4. **RQ4:** Apakah augmentasi kompresi JPEG dan *blur* saat *training* mengurangi penurunan performa pada gambar terkompresi dan media sosial?

### 1.4 Tujuan dan Ruang Lingkup
**Tujuan project ini adalah:**
1. Mengimplementasikan dan melatih ulang dua metode dari paper *peer-reviewed* (**UnivFD** [1] dan **NPR** [2]) bersama baseline klasik (SVM) dan baseline CNN standar (ResNet-50).
2. Menjalankan eksperimen terstruktur (E1–E5) untuk menjawab RQ1–RQ4 secara objektif.
3. Membangun *test set* kondisi nyata yang melewati kompresi WhatsApp dan Instagram.
4. Menganalisis kelayakan *deployment* dari sisi performa, *robustness*, waktu inferensi, ukuran model, dan risiko salah tuduh.
5. Membangun prototipe aplikasi web yang menjalankan model terbaik disertai penjelasan visual untuk mengevaluasi kelayakan pemakaian di kondisi nyata.

**Ruang lingkup:** Project ini hanya mencakup **gambar diam** (bukan video atau *deepfake* wajah) untuk klasifikasi keseluruhan gambar (asli vs buatan AI), bukan lokalisasi area yang diedit sebagian (*inpainting*). Project tidak mengusulkan arsitektur baru; kontribusi berada pada reproduksi terkontrol, perbandingan metode, pengujian kondisi nyata, dan evaluasi *deployment*.

---

## 2. Dataset and Data Preparation

### 2.1 Sumber Dataset dan Lisensi
| Dataset | Sumber & Akses | Lisensi | Peran dalam Project |
|---|---|---|---|
| **GenImage (Subset)** | Mirror komunitas Hugging Face `TheKernel01/Tiny-GenImage` [12] (dari benchmark GenImage [3]) | `CC-BY-NC-SA-4.0`; gambar asli mengikuti ketentuan ImageNet | Data training, validation, dan uji lintas generator utama (E1–E5) |
| **Test Set Kondisi Nyata (WA & IG)** | Gambar sumber dari `Rajarshi-Roy-research/Defactify_Image_Dataset` [10] (khusus split `test`), dikirim ulang oleh tim lewat WhatsApp & Instagram | Publik / Riset (Defactify 4.0 / MS COCO) | Uji *robustness* kompresi media sosial (RQ2) dan generator modern `SDXL` & `SD 3` (RQ3) |
| **Train v2 (Iterasi Deployment)** | Gabungan `GenImage train` + `Defactify` (hanya split `train` & `validation`) | Mengikuti Tiny-GenImage & Defactify | Uji iterasi perbaikan *false positive* khusus model aplikasi (`univfd_v2_calibrated`) |
| **CIFAKE (Cadangan)** | `dragonintelligence/CIFAKE-image-dataset` (dari Bird & Lotfi [6]) | `MIT` (wajib mengutip CIFAR-10 [7] dan paper CIFAKE [6]) | Dataset cadangan ($32 \times 32$, 120.000 gambar) sesuai mitigasi risiko proposal |

**Alasan penggunaan dataset publik pada Test Set Kondisi Nyata (perubahan dari proposal awal):** Pada proposal awal, kelas *Real* pada *test set* kondisi nyata direncanakan menggunakan foto kamera HP milik tim. Dalam pelaksanaannya, tim memilih menggunakan gambar sumber dari split `test` **Defactify Image Dataset** [10] (foto asli MS COCO dan gambar AI `SDXL`/`SD 3` resolusi tinggi) lalu mengirimkan seluruh gambar tersebut sendiri melalui WhatsApp dan Instagram. Keputusan ini diambil untuk memastikan keseragaman konten semantik antara kelas *Real* dan *AI* (keduanya berbasis *caption* MS COCO), menghindari risiko privasi wajah orang lain, serta menyediakan dokumentasi metadata sumber yang jelas. Keterbatasan dari keputusan ini—yakni perbedaan karakteristik foto MS COCO dengan foto kamera HP pengguna Indonesia—dibahas secara terbuka pada Bagian 2.4 dan Bab 7.

### 2.2 Karakteristik, Distribusi Data, dan Pembagian Split
1. **Subset GenImage (`data/genimage/`, total 3.950 gambar PNG):**
   - **Train (2.000 gambar, seimbang 50:50):** 1.000 `Real` (ImageNet) dan 1.000 `SD15` (Stable Diffusion v1.5). *(Catatan: pada mirror `Tiny-GenImage` [12], generator Stable Diffusion yang tersedia adalah `SD15`, bukan `SD14` sebagaimana contoh di proposal).*
   - **Validation (500 gambar, seimbang 50:50):** 250 `Real` dan 250 `SD15` dari split terpisah.
   - **Test Lintas Generator (1.450 gambar, tidak seimbang 27.6% Real : 72.4% AI):** diambil dari split `validation` `Tiny-GenImage` agar **bebas *data leakage***, terdiri atas 400 `Real` serta masing-masing 150 gambar dari 7 generator: `SD15` (*in-domain*) dan 6 *unseen generators* (`Wukong`, `GLIDE`, `Midjourney`, `VQDM`, `ADM`, `BigGAN`). Karena rasio kelas *test* tidak seimbang (400 vs 1.050), evaluasi wajib melaporkan **Balanced Accuracy** dan akurasi per kelas di samping *Acc Overall*.
2. **Test Set Kondisi Nyata (`data/real_world_testset/`, total 300 gambar):**
   - Terdiri atas **100 gambar sumber** (seimbang 50 `Real` MS COCO resolusi $\ge 600$ px + 50 `AI` resolusi $1024 \times 1024$: 25 `SDXL` dan 25 `SD 3`), masing-masing disimpan dalam 3 kondisi: `original`, `whatsapp`, dan `instagram`.
3. **Dataset Train v2 (`train_v2`, total 6.000 train + 1.000 val):**
   - **Train:** 1.000 ImageNet `Real` + 2.000 MS COCO `Real` (3.000 `Real`) dan 1.000 `SD15` + 2.000 `AI` multi-generator (400 per generator: `SD2.1`, `SDXL`, `SD3`, `DALL-E 3`, `Midjourney v6`) dari split `train` Defactify.
   - **Validation:** 500 dari `GenImage val` + 500 dari split `validation` Defactify.

### 2.3 Kualitas Data, Preprocessing, dan Augmentasi
- **Verifikasi kualitas kompresi media sosial:** Sebelum eksperimen, tim menguji sampel dataset Kaggle awal beresolusi $256 \times 256$ (~9–10 KB, JPEG) dan menemukan lewat pengecekan hash MD5 bahwa 50/50 file melewati WhatsApp dan Instagram secara *pass-through* tanpa kompresi ulang. Karena itu, sampel tersebut diganti dengan 100 gambar **PNG resolusi tinggi** dari Defactify. Setelah dikirim ulang melalui WhatsApp (mode standar) dan Instagram, verifikasi MD5 menunjukkan **0/50 file identik** dengan *original*:
  - **WhatsApp:** mengonversi PNG $\rightarrow$ JPEG dengan penurunan ukuran file ~84–85% (`Real`: `257.6 KB` $\rightarrow$ `40.4 KB`; `AI`: `768.5 KB` $\rightarrow$ `118.1 KB`). Pemeriksaan tingkat piksel (`instagram_pixel_check.json`) mengonfirmasi **0/50 piksel identik** dengan *mean absolute error* (MAE) piksel sebesar **`0.2905`** (Real) dan **`0.2035`** (AI) pada skala 0–255.
  - **Instagram:** menyimpan ulang file PNG dengan penurunan ukuran ~1.8–3.1% (`Real`: `257.6 KB` $\rightarrow$ `253.0 KB`; `AI`: `768.5 KB` $\rightarrow$ `744.8 KB`). Namun, pemeriksaan tingkat piksel membuktikan **50/50 Real dan 50/50 AI memiliki `MAE = 0.0`** (piksel 100% identik); perubahan ukuran dan hash MD5 hanya berasal dari *re-encoding* kontainer/metadata PNG tanpa kompresi *lossy*.
- **Penanganan file korup:** Saat penyalinan dataset di lingkungan Google Drive/Colab, ditemukan gambar yang gagal dibaca (`PIL.UnidentifiedImageError`). Pipeline data dilengkapi validasi file dan mekanisme *fallback* aman pada `ImageRecordDataset` agar *training* tidak terhenti.
- **Preprocessing default (Crop vs Resize):** Gambar di-*pad* bila lebih kecil dari 224 px lalu dipotong (`RandomCrop(224)` saat *training*, `CenterCrop(224)` saat *validation/test*). *Resize* (`Resize((224, 224))`) dihindari secara default karena berisiko merusak jejak frekuensi tinggi dan artefak lokal [4], namun tetap diuji sebagai variabel pada Eksperimen E5.
- **Normalisasi:** Statistik CLIP (`mean=(0.4815, 0.4578, 0.4082)`, `std=(0.2686, 0.2613, 0.2758)`) untuk UnivFD; statistik ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`) untuk ResNet-50 dan NPR.
- **Augmentasi E4:** *Gaussian blur* acak ($p=0.5$, $\sigma \in [0.1, 2.0]$) diikuti kompresi JPEG acak ($p=0.5$, kualitas $Q \in [30, 95]$) yang hanya diterapkan pada split *training*.

### 2.4 Potential Bias dan Keterbatasan Data
1. **Domain bias foto asli:** Gambar asli pada GenImage berasal dari ImageNet (foto lama dengan resolusi dan estetika berbeda dari foto kamera HP modern pengguna Indonesia).
2. **Potensi efek *in-domain* pada `univfd_v2_calibrated`:** Meskipun split `train` dan `test` Defactify dipisahkan, keduanya berasal dari sumber dataset dan generator yang sama (`MS COCO`, `SDXL`, `SD 3`). Oleh karena itu, performa `univfd_v2_calibrated` pada *test set* Defactify mencerminkan performa *in-domain* dan bukan bukti murni generalisasi *zero-shot*.
3. **Ukuran sampel test set nyata yang kecil:** 100 gambar sumber (50 `Real`, 50 `AI`) menyebabkan variasi statistik yang cukup lebar; selisih AUC kecil perlu dianalisis bersama interval kepercayaan *bootstrap* 95%.
4. **Keterbatasan ukuran subset training:** Subset 2.000 gambar (E1–E5) disesuaikan dengan keterbatasan komputasi GPU Colab T4 dan jauh lebih kecil dibanding skala penuh GenImage (>1 juta pasangan).

---

## 3. Deep Learning Fundamentals and Model

### 3.1 Dasar Teori: CNN dan Vision Transformer (ViT)
- **Convolutional Neural Networks (CNN) dan ResNet:** CNN memproses gambar melalui operasi konvolusi lokal dengan bobot bersama (*weight sharing*), yang memberikan *inductive bias* kuat berupa lokalitas spasial dan *translation equivariance*. Pada arsitektur dalam, masalah degradasi gradien diatasi oleh **Residual Network (ResNet)** melalui koneksi pintas (*skip/residual connections*) $y = \mathcal{F}(x, \{W_i\}) + x$ sehingga jaringan belajar fungsi residual secara stabil [9]. Sifat konvolusi lokal membuat CNN sangat peka terhadap pola tekstur dan artefak piksel berfrekuensi tinggi.
- **Vision Transformer (ViT):** ViT mengadaptasi arsitektur Transformer ke domain citra dengan memecah gambar menjadi urutan *patch* 2D berukuran tetap (misalnya $14 \times 14$ atau $16 \times 16$ piksel), memproyeksikan setiap *patch* secara linear ke ruang *embedding*, menambahkan *positional embedding*, lalu memprosesnya melalui blok *Multi-Head Self-Attention* (MHSA) [11]. Berbeda dari CNN, ViT tidak memiliki bias lokalitas bawaan sehingga lebih kuat menangkap relasi semantik global antar bagian gambar ketika dilatih pada data skala masif [11].

### 3.2 Pretraining Objective dan Dataset CLIP
**CLIP (*Contrastive Language-Image Pretraining*)** [8] melatih pasangan *image encoder* (dalam studi ini **ViT-L/14**) dan *text encoder* secara bersama pada dataset **WIT (*WebImageText*)** berisi sekitar **400 juta pasangan gambar–teks** yang dikumpulkan dari internet publik [8].

*Pretraining objective* CLIP menggunakan **contrastive loss** (*symmetric cross-entropy*) di atas matriks *cosine similarity* pasangan *embedding* gambar dan teks dalam satu *mini-batch* berukuran $N$: model memaksimalkan kemiripan untuk $N$ pasangan gambar–teks yang benar dan meminimalkan kemiripan untuk $N^2 - N$ pasangan yang salah [8]. Hasilnya adalah ruang fitur semantik yang sangat kaya, terstruktur, dan mampu menggeneralisasi lintas domain secara *zero-shot*.

### 3.3 Strategi Transfer Learning dan Keterbatasan Model Pretrained
Studi ini membandingkan dua strategi *transfer learning* yang kontras:
- **Full Fine-Tuning (Baseline ResNet-50):** Seluruh parameter *backbone* ResNet-50 *pretrained* ImageNet diperbarui untuk tugas klasifikasi biner. Strategi ini memiliki kapasitas adaptasi tinggi pada data *training*, tetapi rentan mengalami *overfitting* terhadap artefak spesifik satu generator (*SD15*) [1].
- **Frozen Feature Extraction + Linear Probe (UnivFD):** Seluruh 303,97 juta parameter *encoder* CLIP ViT-L/14 dibekukan (`requires_grad=False`, mode `eval`), dan hanya 1 lapisan linear (`769` parameter) yang dilatih [1]. Strategi ini menjaga ruang fitur semantik CLIP tetap utuh agar batas keputusan tidak terdorong hanya ke artefak satu generator.

**Keterbatasan model pretrained:** (1) *Backbone* seperti CLIP dan ResNet-50 ImageNet dilatih untuk pengenalan objek/semantik, bukan untuk forensik media, sehingga jejak *low-level* dapat terabaikan oleh lapisan dalam; (2) bias distribusi data *pretraining* (ImageNet/WIT) dapat memengaruhi skor pada foto lokal atau gaya fotografi modern; serta (3) ukuran *backbone* ViT-L/14 sangat besar (~1,16 GB) sehingga kurang efisien pada perangkat berdaya rendah.

### 3.4 Pendekatan Deteksi Gambar AI dan Alasan Pemilihan Model
Empat model dipilih untuk merepresentasikan spektrum dari fitur manual hingga dua paradigma penelitian mutakhir:
1. **Baseline Klasik (Warna + 2D FFT + RBF-SVM):** Mengekstrak 104 fitur buatan tangan (statistik warna RGB & HSV, histogram 8-bin, serta profil radial spektrum magnitudo 2D FFT 32-bin) diikuti `StandardScaler` dan `SVC(kernel='rbf')`. Dipilih sebagai pembanding untuk menjawab **RQ1**.
2. **Baseline CNN (ResNet-50 [9]):** Paradigma detektor standar yang di-*fine-tune* untuk klasifikasi biner; menjadi pembanding langsung yang dikritik oleh paper UnivFD [1].
3. **Metode A — UnivFD (Ojha et al., CVPR 2023 [1]):** Pendekatan **fitur semantik** berbasis CLIP ViT-L/14 beku + *linear probe*. Dipilih karena dirancang khusus untuk generalisasi lintas generator (RQ3) dan secara teoritis lebih tahan terhadap degradasi tingkat piksel (RQ2).
4. **Metode B — NPR (Tan et al., CVPR 2024 [2]):** Pendekatan **artefak piksel lokal**. Lapisan *upsampling* pada GAN dan *diffusion* meninggalkan ketergantungan antar piksel tetangga dalam blok $2 \times 2$ yang diekstrak melalui transformasi:
   $$\text{NPR}(x) = x - \text{Upsample}_{\text{nearest}}\big(\text{Downsample}_{\text{nearest}}(x, 0.5)\big)$$
   Representasi $\frac{2}{3}\text{NPR}(x)$ kemudian diklasifikasikan oleh *truncated* ResNet-50 (hanya sampai `layer2`, 512 kanal) agar fokus pada pola lokal dengan ukuran model sangat ringan (~5,6 MB) [2].

### 3.5 Loss Function, Optimizer, dan Strategi Training
Seluruh model Deep Learning dilatih dari awal pada *head*/classifier-nya (tidak memakai bobot detektor *pretrained* dari repositori paper) dengan:
- **Loss function:** `BCEWithLogitsLoss` (stabil secara numerik untuk klasifikasi biner). Pada iterasi `univfd_v2_calibrated`, diterapkan `pos_weight=0.7` untuk memberikan penalti lebih besar pada *false positive* (foto asli yang salah dituduh AI) serta L2-normalisasi fitur CLIP (`F.normalize(feats, dim=-1)`).
- **Optimizer & Scheduler:** `AdamW` dengan `CosineAnnealingLR` selama 10 *epoch* (12 *epoch* untuk `v2`), `batch_size=32`, dan *checkpoint* terbaik dipilih berdasarkan `val_auc` tertinggi.

---

## 4. System Design and Implementation

### 4.1 Diagram Arsitektur Sistem
![Arsitektur Sistem dan Alur Aplikasi Web Deteksi Gambar Buatan AI](figures/fig0_system_architecture.png)

### 4.2 Alur Aplikasi Web dan Integrasi Model
Aplikasi web dibangun di `app/streamlit_app.py` dengan alur eksekusi sebagai berikut:
1. **Input:** Pengguna mengunggah satu gambar diam (`.jpg`, `.jpeg`, `.png`, atau `.webp`) dan dapat memilih model pada *sidebar* (`univfd_v2_calibrated`, `e4_univfd_aug`, `e1_univfd_default`, atau `e4_npr_aug`).
2. **Preprocessing identik training:** Gambar diproses menggunakan fungsi `build_transforms` yang sama persis dengan saat *training* (`CenterCrop(224)` + normalisasi sesuai *backbone*). Pengguna juga dapat mengaktifkan **5-Crop TTA** (rata-rata probabilitas dari tengah dan 4 sudut gambar) untuk menstabilkan prediksi pada foto asli.
3. **Inferensi & kategori keyakinan:** Model dimuat sekali melalui `@st.cache_resource` dan menghasilkan probabilitas `sigmoid(logit)`. Hasil ditampilkan sebagai skor persentase dan **3 kategori keyakinan (Rendah, Sedang, Tinggi)** berdasarkan *threshold* terkalibrasi tanpa celah batas (*contiguous intervals*).
4. **Penjelasan visual (`app/explainability.py`):** Untuk model CNN/NPR digunakan **Grad-CAM** pada layer konvolusi target (`layer2[-1]` pada NPR); untuk UnivFD digunakan peta *input-gradient saliency* yang dihaluskan dengan *Gaussian blur* dan dioverlay di atas gambar *crop* $224 \times 224$.
5. **Peringatan etika & kompresi:** Aplikasi selalu menampilkan peringatan bahwa hasil adalah perkiraan, bukan vonis mutlak, khususnya untuk gambar yang telah terkompresi ulang oleh WhatsApp atau Instagram.

### 4.3 Framework, Dependensi, dan Environment Hardware/Software
- **Bahasa & Framework:** Python 3.10–3.14, PyTorch & Torchvision, `open_clip_torch`, `scikit-learn`, `scipy`, `Pillow`, `datasets` / `huggingface_hub`, `matplotlib`, dan `Streamlit`.
- **Environment Training:** Google Colab dengan GPU **NVIDIA T4** (15 GB VRAM) untuk seluruh model Deep Learning; CPU lokal Windows untuk Baseline SVM, analisis hasil (`src/evaluation/`), dan pengujian aplikasi.

---

## 5. Experimental Methodology

### 5.1 Research Questions dan Baseline
Eksperimen dirancang untuk menjawab RQ1–RQ4 dengan **Baseline Klasik (SVM)** dan **Baseline CNN (ResNet-50)** sebagai titik pembanding terhadap **UnivFD** dan **NPR** pada split data dan `random seed` yang identik.

### 5.2 Skenario Eksperimen
| Kode | Variabel yang Diubah | Konfigurasi Utama | Pertanyaan yang Dijawab |
|---|---|---|---|
| **Baseline** | Baseline klasik (SVM) & Baseline CNN (ResNet-50) | `crop`, tanpa augmentasi, `seed=42` | RQ1 |
| **E1** | Perbandingan metode: ResNet-50 vs UnivFD vs NPR | `crop`, tanpa augmentasi, `seed=42` | RQ1, RQ3 |
| **E2** | Generator uji: `SD15` (*in-domain*) vs 6 generator lain di GenImage vs `SDXL`/`SD 3` | Evaluasi per generator terpisah | RQ3 |
| **E3** | Kondisi gambar uji: *original* vs JPEG sintetis (`Q=90, 70, 50, 30`) vs WhatsApp vs Instagram | Evaluasi *checkpoint* terlatih pada tiap degradasi | RQ2 |
| **E4** | Augmentasi *training*: tanpa vs dengan augmentasi JPEG + Gaussian blur | `--use-jpeg-blur-aug` pada ketiga model DL | RQ4 |
| **E5** | *Preprocessing*: `crop` vs `resize` | `--preprocess-mode resize` pada UnivFD & NPR | Analisis tambahan |
| **Iterasi v2** | Perluasan data (`train_v2`, 6.000 gambar) + L2-norm + `pos_weight=0.7` | Khusus perbaikan *false positive* model aplikasi | Evaluasi *deployment* |

### 5.3 Hyperparameter dan Prosedur Reproducibility
| Model | Loss | Optimizer | Learning Rate | Weight Decay | Batch Size | Epoch | Seed |
|---|---|---|---:|---:|---:|---:|---:|
| Baseline SVM | Hinge (RBF, `C=1.0`) | SMO (`scikit-learn`) | — | — | — | — | 42 |
| ResNet-50 | `BCEWithLogitsLoss` | `AdamW` + Cosine | `1e-4` | `1e-4` | 32 | 10 | 42 |
| UnivFD (E1/E4/E5) | `BCEWithLogitsLoss` | `AdamW` + Cosine | `1e-3` | `1e-4` | 32 | 10 | 42 |
| NPR (E1/E4/E5) | `BCEWithLogitsLoss` | `AdamW` + Cosine | `2e-4` | `1e-4` | 32 | 10 | 42 |
| UnivFD v2 Calibrated | `BCEWithLogitsLoss(pos_weight=0.7)` | `AdamW` + Cosine | `5e-4` | `1e-2` | 32 | 12 | 42 |

Seluruh eksperimen mencatat konfigurasi, riwayat *loss* dan metrik per *epoch*, serta mengekspor prediksi per gambar ke file CSV (`experiments/results/<run_name>/`). Penentuan *threshold* keputusan dilakukan pada **validation set** sebelum diterapkan ke *test set* (jika *threshold* disetel langsung pada *test set*, nilainya dilaporkan secara eksplisit sebagai *upper bound*).

### 5.4 Metrik Evaluasi
- **Kinerja klasifikasi:** *Accuracy* terpisah (`Acc Real` dan `Acc AI`), *Balanced Accuracy* (wajib karena *test set* GenImage tidak seimbang), *Precision*, *Recall*, *F1-score*, *AUC-ROC*, *Average Precision (AP)*, dan *Confusion Matrix*.
- **Ketahanan (*Robustness*) & Kepastian Statistik:** Penurunan performa ($\Delta$ AUC) relatif terhadap kondisi *original*, performa absolut pada setiap tingkat kompresi, serta **interval kepercayaan *bootstrap* 95%** untuk AUC pada *test set* kondisi nyata (100 gambar).
- **Kelayakan *deployment*:** Waktu *training*, jumlah parameter (total & *trainable*), waktu inferensi per gambar (ms/img), dan ukuran *checkpoint* (MB).

---

## 6. Results

Seluruh angka pada Bab 6 bersumber langsung dari tabel evaluasi final (`final_metrics_summary.csv`, `final_metrics_summary.json`, dan `instagram_pixel_check.json`). Seluruh *threshold* klasifikasi (`val_opt_thr`) dipilih pada **validation set** sebelum diterapkan ke *test set*.

### 6.1 Kurva Training vs Validation
![Kurva Training Loss dan Validation AUC-ROC per Epoch](figures/fig_training_curves.png)

Kurva *training* menunjukkan konvergensi stabil pada seluruh model Deep Learning selama 10 *epoch* (12 *epoch* untuk `univfd_v2_calibrated`). Model berbasis *backbone* ringan (`NPR`, 1,45 juta parameter) dan `ResNet-50` (23,51 juta parameter) cepat mencapai *validation AUC* tinggi pada domain `SD15`, sementara `UnivFD` hanya melatih 769 parameter *linear probe* di atas 303,97 juta parameter CLIP ViT-L/14 beku.

### 6.2 Hasil Eksperimen E1 & E2 (Perbandingan Model & Lintas Generator — GenImage)

| Run Name | Val Thr | Acc Overall | Balanced Acc | Acc Real | Acc AI | F1 | AUC Overall | Params (Trainable / Total) | Train Time (s) | Inf. (ms/img) | Ckpt (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `baseline_svm_default` | 0.50 | 0.5669 | 0.6429 | 0.8125 | 0.4733 | — | 0.7200 | — (104 fitur + SVM) | 0.72 | 35.14 | 0.91 |
| `e1_resnet50_default` | 0.51 | 0.6545 | 0.6794 | 0.7350 | 0.6238 | 0.7234 | 0.7318 | 23.51M / 23.51M | 341.01 | 10.18 | 90.00 |
| `e1_univfd_default` | 0.75 | **0.7283** | 0.7869 | 0.9175 | **0.6562** | **0.7777** | 0.8664 | 769 / 303.97M | 769.12 | 30.44 | 1159.67 |
| `e1_npr_default` | 0.11 | 0.7000 | **0.7874** | **0.9825** | 0.5924 | 0.7409 | **0.9347** | 1.45M / 1.45M | 284.98 | **10.03** | **5.60** |
| `e4_resnet50_aug` | 0.47 | 0.5814 | 0.5895 | 0.6075 | 0.5714 | 0.6641 | 0.6292 | 23.51M / 23.51M | 458.77 | 11.55 | 90.00 |
| `e4_univfd_aug` | 0.64 | 0.5807 | 0.5550 | 0.4975 | 0.6124 | 0.6790 | 0.6433 | 769 / 303.97M | 1260.73 | 50.30 | 1159.67 |
| `e4_npr_aug` | 0.61 | 0.6069 | 0.6992 | 0.9050 | 0.4933 | 0.6451 | 0.7439 | 1.45M / 1.45M | 349.06 | 10.89 | 5.60 |
| `e5_npr_resize` | 0.27 | 0.6566 | 0.7296 | 0.8925 | 0.5667 | 0.7050 | 0.8294 | 1.45M / 1.45M | 640.54 | 13.07 | 5.60 |
| `e5_univfd_resize` | 0.71 | 0.6138 | 0.6528 | 0.7400 | 0.5657 | 0.6796 | 0.6776 | 769 / 303.97M | 1312.59 | 51.44 | 1159.67 |
| `univfd_v2_calibrated` | 0.40 | 0.6986 | 0.6936 | 0.6825 | 0.7048 | 0.7720 | 0.7761 | 769 / 303.97M | 4176.76 | 49.89 | 1159.67 |

**Performa AUC-ROC per Generator pada GenImage Test (E2):**

| Run Name | SD15 (*In-domain*) | Wukong | GLIDE | Midjourney | VQDM | ADM | BigGAN (*GAN*) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e1_resnet50_default` | 0.9883 | 0.9768 | 0.7811 | 0.8336 | 0.6246 | 0.6413 | 0.2772 |
| `e1_univfd_default` | 0.9136 | 0.9700 | 0.8300 | 0.9344 | 0.8039 | 0.7504 | **0.8625** |
| `e1_npr_default` | **0.9967** | **0.9925** | **0.9921** | **0.9711** | **0.9487** | **0.9178** | 0.7236 |
| `e4_resnet50_aug` | 0.9583 | 0.9574 | 0.5161 | 0.8245 | 0.5236 | 0.5309 | 0.0938 |
| `e4_univfd_aug` | 0.6648 | 0.8050 | 0.5642 | 0.8515 | 0.5762 | 0.5136 | 0.5277 |
| `e4_npr_aug` | 0.9710 | 0.9630 | 0.7490 | 0.9345 | 0.7733 | 0.6090 | 0.2072 |
| `univfd_v2_calibrated` | 0.7952 | 0.8891 | 0.7442 | 0.9210 | 0.6568 | 0.6183 | 0.8079 |

![Generalisasi Lintas Generator GenImage](figures/fig1_cross_generator_auc.png)

### 6.3 Hasil Eksperimen E3 & E4 (Kompresi JPEG Sintetis & Media Sosial + Augmentasi)

**A. Kompresi JPEG Sintetis pada GenImage Test (AUC-ROC Absolut & $\Delta$ terhadap Original):**

| Run Name | Original | JPEG Q=90 ($\Delta$) | JPEG Q=70 ($\Delta$) | JPEG Q=50 ($\Delta$) | JPEG Q=30 ($\Delta$) |
|---|---:|---:|---:|---:|---:|
| `e1_resnet50_default` | 0.7318 | 0.6790 (-0.0528) | 0.6445 (-0.0873) | 0.5878 (-0.1440) | 0.5260 (-0.2058) |
| `e1_univfd_default` | 0.8664 | 0.7277 (-0.1387) | 0.6800 (-0.1864) | 0.6618 (-0.2046) | **0.6475** (-0.2189) |
| `e1_npr_default` | **0.9347** | **0.7636** (-0.1711) | **0.7332** (-0.2015) | **0.6812** (-0.2535) | 0.6294 (-0.3053) |
| `e4_resnet50_aug` | 0.6292 | 0.6340 (+0.0048) | 0.6341 (+0.0049) | 0.6198 (-0.0094) | 0.5938 (-0.0354) |
| `e4_univfd_aug` | 0.6433 | 0.6096 (-0.0337) | 0.5872 (-0.0561) | 0.5791 (-0.0642) | 0.5754 (-0.0679) |
| `e4_npr_aug` | 0.7439 | 0.6843 (-0.0596) | 0.6887 (-0.0552) | 0.6514 (-0.0925) | 0.5904 (-0.1535) |
| `univfd_v2_calibrated` | 0.7761 | 0.7434 (-0.0327) | 0.7186 (-0.0575) | 0.6911 (-0.0850) | **0.6756** (-0.1005) |

![Robustness terhadap Kompresi JPEG Sintetis](figures/fig2_jpeg_robustness.png)

**B. Test Set Kondisi Nyata (`SDXL` & `SD 3` vs `MS COCO`, 100 gambar/kondisi, 95% Bootstrap CI):**

| Run Name | Original AUC (95% CI) | WhatsApp AUC (95% CI) | $\Delta$ WA | WA Bal. Acc @ Val Thr (Real / AI) | Instagram AUC ($\Delta$ IG) |
|---|---|---|---|---|---|
| `e1_resnet50_default` | 0.4728 `[0.3586, 0.5854]` | 0.4692 `[0.3522, 0.5884]` | -0.0036 | 0.51 (0.66 / 0.36) | 0.4728 (0.0000) |
| `e1_univfd_default` | 0.8188 `[0.7317, 0.8940]` | 0.8116 `[0.7232, 0.8913]` | -0.0072 | **0.72** (0.80 / 0.64) | 0.8188 (0.0000) |
| `e1_npr_default` | 0.5308 `[0.4116, 0.6439]` | 0.5250 `[0.4132, 0.6381]` | -0.0058 | 0.50 (1.00 / 0.00) | 0.5308 (0.0000) |
| `e4_resnet50_aug` | 0.5668 `[0.4512, 0.6833]` | 0.5620 `[0.4454, 0.6739]` | -0.0048 | 0.60 (0.40 / 0.80) | 0.5668 (0.0000) |
| `e4_univfd_aug` | **0.8532** `[0.7755, 0.9196]` | **0.8428** `[0.7628, 0.9138]` | -0.0104 | 0.62 (0.28 / 0.96) | 0.8532 (0.0000) |
| `e4_npr_aug` | 0.7068 `[0.6024, 0.8045]` | 0.7012 `[0.5981, 0.7973]` | -0.0056 | 0.58 (0.88 / 0.28) | 0.7068 (0.0000) |
| `e5_npr_resize` | 0.7368 `[0.6280, 0.8270]` | 0.6994 `[0.5940, 0.7962]` | -0.0374 | 0.51 (1.00 / 0.02) | 0.7368 (0.0000) |
| `e5_univfd_resize` | 0.9332 `[0.8823, 0.9706]` | 0.9356 `[0.8842, 0.9731]` | +0.0024 | 0.83 (0.72 / 0.94) | 0.9332 (0.0000) |
| `univfd_v2_calibrated`* | 0.8952 `[0.8288, 0.9513]` | 0.8948 `[0.8279, 0.9529]` | -0.0004 | 0.76 (0.54 / 0.98) | 0.8952 (0.0000) |

*\*Catatan: `univfd_v2_calibrated` menggunakan tambahan split `train` Defactify, sehingga hasil pada test set Defactify mengandung efek in-domain (dibahas pada Bagian 7.2).*

![Test Set Kondisi Nyata Original vs WhatsApp](figures/fig3_realworld_wa_ig.png)

### 6.4 Hasil Eksperimen E5 (Crop vs Resize) dan Iterasi `univfd_v2_calibrated`
- **E5 (Crop vs Resize pada GenImage):** Pada *benchmark* GenImage, `crop` jauh lebih unggul daripada `resize` untuk kedua metode: **NPR** (`0.9347` vs `0.8294`, selisih `-0.1053`) dan **UnivFD** (`0.8664` vs `0.6776`, selisih `-0.1888`). Sebaliknya, pada *test set* Defactify, `e5_univfd_resize` justru mencapai AUC `0.9332` (`WA 0.9356`), yang dianalisis lebih lanjut pada Bagian 7.1.
- **Iterasi `univfd_v2_calibrated`:** Dibandingkan `e4_univfd_aug` pada *threshold validation set*, `univfd_v2_calibrated` meningkatkan GenImage AUC (`0.6433 -> 0.7761`), GenImage *Balanced Acc* (`0.5550 -> 0.6936`), JPEG Q30 AUC (`0.5754 -> 0.6756`), serta *Balanced Acc* WhatsApp (`0.62 -> 0.76`).

---

## 7. Analysis and Discussion

### 7.1 Analisis Perilaku Model dan Jawaban RQ1–RQ4
1. **RQ1 (Model DL vs Baseline Klasik):** Pada *GenImage*, **UnivFD** (`AUC 0.8664`, *Balanced Acc* `78.69%`) dan **NPR** (`AUC 0.9347`, *Balanced Acc* `78.74%`) mengungguli **Baseline SVM** (`AUC 0.7200`, *Balanced Acc* `64.29%`) secara jelas. Sebaliknya, **ResNet-50 standar** (`AUC 0.7318`, *Balanced Acc* `67.94%`) hanya unggul tipis dari SVM karena *overfit* pada generator *training* (`SD15: 0.9883`) dan gagal pada arsitektur berbeda (`BigGAN: 0.2772`), mengonfirmasi temuan paper UnivFD [1].
2. **RQ2 (Ketahanan terhadap Kompresi Media Sosial dan JPEG):**
   - **Instagram:** Pengecekan piksel (`instagram_pixel_check.json`) membuktikan `MAE = 0.0` pada 100/100 gambar—artinya unggah/unduh PNG yang dilakukan tidak memicu kompresi *lossy*, sehingga $\Delta = 0.0000$ tidak dapat dipakai sebagai bukti ketahanan terhadap kompresi Instagram.
   - **WhatsApp:** Meskipun WhatsApp benar-benar menerapkan kompresi *lossy* JPEG (`MAE = 0.20–0.29`, ukuran turun 84–85%), perubahan AUC di seluruh model mode *crop* sangat kecil (`-0.0036` sampai `-0.0104`), jauh lebih kecil daripada lebar *95% bootstrap CI* (~0.15–0.23). Dengan demikian, **pada test set nyata ini tidak terbukti bahwa UnivFD jauh lebih tahan terhadap kompresi WhatsApp dibandingkan NPR**.
   - **JPEG Sintetis (`Q90`–`Q30`):** Bukti nyata degradasi kompresi *lossy* muncul pada JPEG sintetis. Secara relatif ($\Delta$), **NPR** mengalami penurunan paling tajam (`0.9347 -> 0.6294`, $\Delta = -0.3053$) karena kuantisasi blok $8 \times 8$ JPEG merusak korelasi piksel lokal $2 \times 2$. Namun secara **absolut pada Q30**, keunggulan `e1_univfd_default` (`0.6475`) atas `e1_npr_default` (`0.6294`) tipis (`+0.0181`).
3. **RQ3 (Generalisasi ke Generator Baru):**
   - Pada *unseen generators* di GenImage, **NPR** unggul pada seluruh keluarga *diffusion* (`0.9178–0.9925`), sedangkan **UnivFD** unggul pada arsitektur GAN (`BigGAN: 0.8625` vs NPR `0.7236`).
   - Pada **generator modern (`SDXL` & `SD 3` orisinal, sebelum kompresi WA)**, **UnivFD** (`0.8188`, 95% CI `[0.7317, 0.8940]`) jauh mengungguli **NPR** (`0.5308`, `[0.4116, 0.6439]`) dan **ResNet-50** (`0.4728`, `[0.3586, 0.5854]`). Temuan kunci ini menegaskan bahwa **kegagalan NPR pada data nyata disebabkan oleh pergeseran ke generator baru (RQ3), bukan oleh kompresi WhatsApp (RQ2)**.
4. **RQ4 (Efek Augmentasi JPEG & Blur):**
   - **Secara absolut pada JPEG `Q30`, augmentasi tidak secara konsisten memperkuat *robustness*.** Baik `e4_univfd_aug` (`0.5754` vs `0.6475`) maupun `e4_npr_aug` (`0.5904` vs `0.6294`) bernilai **lebih rendah** daripada versi tanpa augmentasi. Hanya **`e4_resnet50_aug`** yang membaik secara absolut (`0.5260 -> 0.5938`). Mengecilnya nilai $\Delta$ pada UnivFD+aug dan NPR+aug terutama disebabkan turunnya titik awal AUC pada GenImage bersih (`0.8664 -> 0.6433` dan `0.9347 -> 0.7439`).
   - Sebaliknya, pada generator modern `SDXL`/`SD 3`, augmentasi meningkatkan AUC seluruh model (`NPR: 0.5308 -> 0.7068`; `UnivFD: 0.8188 -> 0.8532`; `ResNet-50: 0.4728 -> 0.5668`), tetapi pada `val_opt_thr`, *Balanced Accuracy* `e4_univfd_aug` (`0.62`) justru lebih rendah daripada `e1_univfd_default` (`0.72`) karena pergeseran kalibrasi skor (*Acc Real* turun ke `28%`).
5. **Efek Preprocessing Crop vs Resize (E5):** Pada GenImage, *crop* jauh lebih unggul daripada *resize* karena menjaga resolusi piksel asli. Namun pada Defactify, `e5_univfd_resize` mencapai AUC tinggi (`0.9332`, *Balanced Acc* `0.83`). Fenomena ini mengindikasikan bahwa pada gambar beresolusi besar ($1024 \times 1024$ vs MS COCO $\ge 600$ px), *resize* membuat CLIP melihat keseluruhan konteks objek sekaligus berpotensi menangkap sinyal *shortcut* dari perbedaan rasio/skala resolusi antara MS COCO dan SDXL/SD3—sebuah risiko bias yang perlu diwaspadai.

### 7.2 Analisis Kritis `univfd_v2_calibrated` dan Kalibrasi Threshold
- **Efek *in-domain* pada `univfd_v2_calibrated`:** Meskipun `univfd_v2_calibrated` menaikkan AUC WhatsApp menjadi `0.8948` (`[0.8279, 0.9529]`) dan AUC JPEG Q30 tertinggi (`0.6756`), model ini dilatih menggunakan tambahan split `train` Defactify (`MS COCO`, `SDXL`, `SD 3`) setelah tim mengamati tingginya *false positive* pada *test set* Defactify. Oleh karena itu, kenaikan AUC pada *test set* Defactify sangat mungkin dipengaruhi efek **in-domain** dan tidak boleh diklaim sebagai bukti murni generalisasi *zero-shot*. Evaluasi ideal untuk `v2` di masa depan adalah pengujian pada sumber foto yang benar-benar terpisah (misalnya foto kamera HP asli milik pengguna).
- **Perbedaan Threshold Validation Set vs Upper Bound Test Set:** Ketika *threshold* ditetapkan secara benar di *validation set* (`0.40`), `univfd_v2_calibrated` memperoleh *Balanced Accuracy* WhatsApp `76.0%` (`Acc Real 54%`, `Acc AI 98%`). Sebagai pembanding, jika *threshold* disetel langsung pada *test set* WhatsApp (`0.45`), *Balanced Accuracy* mencapai `81.0%` (`Acc Real 88%`, `Acc AI 74%`); angka `81.0%` tersebut dicatat secara eksplisit hanya sebagai ***upper bound*** dan bukan estimasi generalisasi bebas bias.

### 7.3 Error Analysis
> `[TODO — Dikerjakan bersama Faiqi & Evan: Sisipkan 2–3 contoh gambar salah prediksi (FP & FN) dari hasil evaluasi Faiqi / folder 'Test image' lalu jelaskan pola kegagalannya (mis. objek polos/bokeh, pencahayaan, atau perbedaan SDXL vs SD 3).]`

### 7.4 Trade-off Komputasi, Keterbatasan, dan Etika (Responsible AI)
- **Trade-off Deployment:** `NPR` sangat ringan (**5,60 MB**, 1,45 juta parameter, inferensi **10,03–10,89 ms/gambar**) dan mendukung Grad-CAM CNN langsung, tetapi generalisasinya ke generator modern rendah (`AUC 0.5308–0.7068`). Sebaliknya, `UnivFD` jauh lebih baik pada generator modern (`AUC 0.8188–0.8952`), namun ukuran *checkpoint* mencapai **1.159,67 MB** (303,97 juta parameter CLIP ViT-L/14) dengan waktu inferensi **30,44–50,30 ms/gambar** di GPU. *(Secara teknis, karena encoder CLIP dibekukan, bobot terlatih UnivFD sebenarnya hanya 769 parameter atau ~10 KB).*
- **Etika & Mitigasi Risiko:** Risiko *false positive* (menuduh foto asli sebagai AI) dimitigasi dengan menampilkan skor probabilitas, kategori keyakinan berjenjang (*Rendah / Sedang / Tinggi* tanpa celah batas), dan peringatan kompresi—bukan vonis biner mutlak. Risiko *adversarial evasion* (penggunaan detektor untuk meloloskan gambar palsu) menegaskan bahwa detektor otomatis hanya berfungsi sebagai alat bantu verifikasi awal.

---

## 8. Real-World Evaluation

### 8.1 Target User dan Skenario Evaluasi Praktis
Aplikasi web ditujukan bagi pengguna media sosial umum dan pengelola media kampus yang menerima gambar mencurigakan melalui WhatsApp atau Instagram. Evaluasi praktis dilakukan secara langsung pada prototipe aplikasi Streamlit (`app/streamlit_app.py`) dengan mensimulasikan alur kerja pengguna: mengunggah gambar asli maupun gambar buatan AI (baik orisinal maupun setelah dikirim lewat WhatsApp/Instagram), mengamati skor probabilitas, kategori keyakinan (Rendah/Sedang/Tinggi), peta visualisasi area berpengaruh (*Saliency* / *Grad-CAM*), serta waktu respons sistem.

### 8.2 Observasi Kegunaan dan Keterbatasan Praktis
> `[TODO: Isi observasi nyata dari pengujian langsung prototipe Streamlit oleh tim (termasuk contoh hasil dari folder 'Test image', responsivitas aplikasi, kejelasan peta visualisasi, serta kasus gambar asli/AI yang masih sulit dipisahkan).]`

- **Keterbatasan evaluasi:** Pengujian formal dengan responden eksternal (*user testing*) belum dilakukan dalam cakupan pengerjaan ini karena keterbatasan waktu, sehingga umpan balik dari pengguna di luar tim dicatat sebagai rencana pengembangan lanjutan (*future work*).

### 8.3 Pertimbangan Deployment
- **Kebutuhan sumber daya:** Menjalankan `UnivFD` (`1.159,67 MB`, inferensi `30–50 ms/img` di GPU T4) memerlukan memori RAM minimal 4–8 GB sehingga tidak cocok untuk *tier* gratis 1 GB RAM seperti Streamlit Community Cloud, melainkan lebih layak di **Hugging Face Spaces (16 GB RAM)** atau server dengan GPU. Untuk efisiensi penyimpanan repositori, *linear head* UnivFD (769 parameter, ~10 KB) dapat dipisahkan dari bobot CLIP *pretrained*.
- **Kalibrasi batas kategori di aplikasi:** Batas tampilan kategori keyakinan di `app/streamlit_app.py` telah disamakan tanpa celah (`< 0.42`, `0.42 – < 0.48`, `>= 0.48` untuk `v2`) dan dilengkapi opsi **5-Crop TTA** untuk menstabilkan skor pada foto asli.

---

## 9. Conclusion

Penelitian ini mengevaluasi ketahanan detektor gambar buatan AI melalui eksperimen terkontrol terhadap empat model (**Baseline SVM**, **ResNet-50**, **UnivFD**, dan **NPR**) pada *GenImage*, kompresi JPEG sintetis, serta *test set* kondisi nyata (WhatsApp dan Instagram) dengan *threshold* terkalibrasi di *validation set* dan *95% bootstrap CI*:

1. **RQ1:** Model Deep Learning khusus deteksi (**NPR** `AUC 0.9347`, **UnivFD** `0.8664`, *Balanced Acc* `~78.7%`) mengungguli baseline klasik SVM (`AUC 0.7200`, *Balanced Acc* `64.29%`) secara jelas pada *GenImage*.
2. **RQ2:** Pada *test set* nyata, *re-encoding* Instagram terbukti tidak mengubah piksel (`MAE = 0.0`), sedangkan kompresi WhatsApp (`MAE = 0.20–0.29`) hanya mengubah AUC semua model mode *crop* sebesar `-0.0036` hingga `-0.0104` (di dalam lebar *bootstrap CI*). Bukti dampak kompresi *lossy* terlihat pada JPEG sintetis (`Q30`), di mana NPR turun paling tajam secara relatif (`-0.3053`), namun secara absolut di Q30 selisih UnivFD (`0.6475`) vs NPR (`0.6294`) tipis.
3. **RQ3:** Pada generator modern (`SDXL` & `SD 3` orisinal), **UnivFD** (`AUC 0.8188`) menggeneralisasi jauh lebih baik dibandingkan **NPR** (`0.5308`) dan **ResNet-50** (`0.4728`). Kegagalan NPR pada data nyata disebabkan oleh pergeseran generator baru, bukan kompresi WhatsApp.
4. **RQ4:** Augmentasi JPEG+Blur tidak secara konsisten memperbaiki performa absolut pada JPEG `Q30` (hanya ResNet-50 yang membaik dari `0.5260` ke `0.5938`; UnivFD+aug dan NPR+aug justru turun secara absolut meski $\Delta$ mengecil), walaupun augmentasi menaikkan AUC pada generator modern `SDXL`/`SD 3`.
5. **Pendekatan terbaik & kelayakan dunia nyata:** Untuk skenario pengguna media sosial yang berhadapan dengan generator baru, **UnivFD** merupakan pilihan yang lebih andal dibandingkan NPR dan ResNet-50, dengan *trade-off* ukuran *backbone* besar (`1,16 GB`). Iterasi `univfd_v2_calibrated` mencapai AUC WhatsApp `0.8948` (*Balanced Acc* `76.0%` pada *val threshold*), namun masih memerlukan pengujian pada foto kamera HP independen untuk memverifikasi generalisasi di luar domain Defactify.

**Future Work:** (1) menguji model pada kumpulan foto kamera HP asli pengguna Indonesia dan *multi-hop forwarding* WhatsApp; (2) meneliti *ensemble* fitur semantik (UnivFD) dan fitur lokal (NPR) dengan kalibrasi probabilitas pasca-training (*temperature scaling*); (3) mengekspor *linear head* UnivFD (~10 KB) untuk *deployment* ringan; serta (4) melaksanakan *formal user testing* dengan target pengguna nyata.

---

## 10. AI Usage Declaration

Seluruh penggunaan asisten AI selama pengerjaan project dicatat secara transparan pada tabel berikut (disinkronkan dengan `docs/ai_usage_log.md`):

| No | Tool AI | Tujuan / Aktivitas | Bagian Project | Cara Output Diverifikasi | Kesalahan AI yang Ditemukan & Diperbaiki |
|---|---|---|---|---|---|
| 1 | `[TODO: mis. Antigravity / ChatGPT / dll.]` | Penyusunan struktur kode, pipeline dataset, dan draf awal laporan | `src/`, `app/`, `docs/report/` | Eksekusi langsung kode di lokal & Colab, pengecekan `metrics.json`/CSV, serta review silang oleh anggota tim | Pada draf awal laporan, AI sempat menyetel *threshold* langsung di *test set* WhatsApp dan mengatribusikan jatuhnya NPR pada SDXL/SD3 ke kompresi WhatsApp padahal disebabkan generator baru; seluruh klaim diperbaiki saat review metodologi. |
| 2 | `[TODO: tambahkan baris lain sesuai penggunaan AI nyata tim]` | | | | |

---

## References

1. U. Ojha, Y. Li, and Y. J. Lee, "Towards Universal Fake Image Detectors that Generalize Across Generative Models," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2023, pp. 24480–24489. arXiv:2302.10174.
2. C. Tan, H. Liu, Y. Zhao, S. Wei, G. Gu, P. Liu, and Y. Wei, "Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 28130–28139.
3. M. Zhu et al., "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023. arXiv:2306.08571.
4. Z. Li, J. Yan, Z. He, K. Zeng, W. Jiang, L. Xiong, and Z. Fu, "Is Artificial Intelligence Generated Image Detection a Solved Problem?," in *NeurIPS Datasets and Benchmarks Track*, 2025. arXiv:2505.12335.
5. C. Li et al., "Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated Image Detection in Challenging Scenarios," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2025, pp. 20379–20389.
6. J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images," *IEEE Access*, vol. 12, pp. 15642–15650, 2024.
7. A. Krizhevsky and G. Hinton, "Learning Multiple Layers of Features from Tiny Images," Technical Report, Univ. of Toronto, 2009.
8. A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," in *Proc. Int. Conf. Machine Learning (ICML)*, 2021, pp. 8748–8763.
9. K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.
10. R. Roy et al., "A Comprehensive Dataset for Human vs. AI Generated Image Detection," arXiv:2601.00553, 2026 (Defactify 4.0 Workshop at AAAI 2025; Hugging Face Dataset: `Rajarshi-Roy-research/Defactify_Image_Dataset`).
11. A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021.
12. TheKernel01, "Tiny-GenImage Dataset (Community Mirror of GenImage)," Hugging Face Dataset (`TheKernel01/Tiny-GenImage`), License: CC-BY-NC-SA-4.0.

---

## Appendix

### A. Team Contribution Statement
> `[TODO — Dikerjakan bersama: Sesuaikan dengan pekerjaan nyata yang benar-benar dikerjakan masing-masing anggota hingga submit.]`

- **Muhammad Faiqi Harumantaka (2802445753):** Review metodologi, perbaikan bug evaluasi, kalibrasi *threshold* di *validation set*, perhitungan *bootstrap CI* & kurva *training*, serta penyediaan tabel angka final.
- **Evan Jonathan Tjahjadi (2802446030):** Penyusunan *test set* media sosial (WhatsApp & Instagram), pengujian prototipe aplikasi & *error analysis*, verifikasi referensi & *AI Usage Declaration*, serta penyusunan *Technical Report*.

### B. Screenshots Aplikasi Web Streamlit
> `[TODO: Lampirkan screenshot nyata aplikasi Streamlit (halaman utama, hasil foto asli, hasil gambar AI + heatmap, dan sidebar peringatan kompresi).]`
