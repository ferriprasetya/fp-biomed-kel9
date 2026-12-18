# 11. Architecture Decision Records (ADR) & Glossary — Revisi Pasca-Demo

Dokumen ini mencatat keputusan arsitektur dan metodologi yang dikunci pada **18 Desember 2026** (hasil sesi `/grill-with-docs`) untuk menjawab 5 feedback dosen pasca-demo final progress, beserta glosarium istilah domain agar terminologi di kode, eksperimen, dan `final_report.tex` konsisten.

---

## Bagian A — Architecture Decision Records (ADR)

### ADR-01: Pemilihan Tiga Mekanisme Fusion Inductive ZSL & Hiperparameter Identik E02
- **Status:** Diterima (18 Des 2026)
- **Konteks:** Feedback dosen #1 menyoroti bahwa eksperimen sebelumnya hanya memakai *cosine similarity* dan belum membandingkan variasi teknik fusion multimodal. Namun, dalam *inductive multi-label ZSL* dengan hanya 10 kelas *seen*, mekanisme fusion tidak boleh memiliki bobot per kelas dan rentan *overfitting* jika terlalu banyak parameter di interaksi kelas.
- **Keputusan:**
  1. Menambahkan 3 keluarga fusion berbeda pada config terpilih **E02** (`DenseNet-121 + T1 + ASL`):
     - **F1 (`bilinear`):** Low-rank bilinear compatibility ($u_v^\top u_t / \sqrt{r} + b$, $r=256$) untuk menguji interaksi proyeksi linier terfaktor tanpa normalisasi kosinus kaku.
     - **F2 (`mlp_fusion`):** Feature-level fusion (`[v', t'_c, v' ⊙ t'_c, |v' - t'_c|]` → shared MLP `1024→256→1`) untuk menguji interaksi non-linier eksplisit antar-elemen fitur visual dan teks.
     - **F3 (`cross_attn`):** Spatial Cross-Attention (feature map $7\times 7$ DenseNet sebagai K/V, embedding teks $T$ sebagai Q, $d=256$, $H=4$) untuk menguji apakah perhatian lokal per penyakit lebih baik daripada global average pooling.
  2. Mempertahankan **hiperparameter training 100% identik dengan E02** (`AdamW lr=1e-4`, `wd=1e-4`, `batch=64`, `max 10 epoch`, `patience=2`, `ASL`).
- **Konsekuensi:**
  - *Positif:* Variabel uji antara E02 dan F1–F3 murni mekanisme fusion; E02 seed 42 tidak perlu dilatih ulang; ketiga fusion mencakup spektrum lengkap (linier/bilinear, non-linier fitur global, dan atensi spasial).
  - *Negatif:* Bug interaksi `ReduceLROnPlateau` vs `patience=2` tetap ada (effective constant LR `1e-4`), yang tetap dicatat secara transparan di Bab 3.

---

### ADR-02: Baseline Image-Only Menggunakan Setting Seen-Only 10 Kelas dengan ASL (`I01`)
- **Status:** Diterima (18 Des 2026)
- **Konteks:** Feedback dosen #2 meminta uji baseline dengan *training foto saja* tanpa teks tambahan. Sebelumnya hanya ada `E08` (supervised 14 kelas, melihat unseen, loss BCE), yang tidak mengisolasi efek teks terhadap performa 10 kelas *seen* pada protokol yang sama dengan E02.
- **Keputusan:** Menambahkan eksperimen **I01 (`image_only_seen`)**: `DenseNet-121 + Linear(1024, 10)` dilatih hanya pada split `train.csv` (10 kelas seen, unseen-filtered) dengan loss **ASL** dan hiperparameter identik E02, dijalankan pada 3 seed (`42, 43, 44`). Evaluasi difokuskan pada perbandingan `mAUROC_S` terhadap E02 dan F1–F3.
- **Konsekuensi:**
  - *Positif:* Menjawab secara eksak apakah cabang teks membantu atau membebani klasifikasi kelas *seen* tanpa *loss mismatch* (ASL vs ASL) maupun *data mismatch* (sama-sama `train.csv`).
  - *Negatif:* `I01` tidak menghasilkan `mAUROC_U` atau `H` (karena secara matematis CNN murni tanpa teks tidak dapat memprediksi kelas unseen); `E08` tetap dipertahankan sebagai *supervised upper bound* 14 kelas.

---

### ADR-03: Strategi Perbandingan Paper Tambahan (VLP Zero-Shot Inference + Tabel Literatur)
- **Status:** Diterima (18 Des 2026)
- **Konteks:** Feedback dosen #3 meminta perbandingan tidak hanya terhadap Hayat et al. (2021). Re-training paper ZSL lain dari nol (mis. Mahapatra 2025 atau Soysal 2023) berisiko tinggi terhadap tenggat 24 Des (kode publik tidak selalu tersedia/kompatibel).
- **Keputusan:** Menggabungkan dua jalur:
  1. **Evaluasi langsung pada `splits/test.csv` kita (tanpa training):** Menjalankan inferensi zero-shot 2 model VLP publik pretrained MIMIC-CXR: **P01 (BioViL / Xplainer)** dan **P02 (CheXzero)**, menghasilkan metrik `mAUROC_S`, `mAUROC_U`, `H`, dan 95% bootstrap CI pada split pasien yang persis sama.
  2. **Perluasan tabel literatur:** Menambahkan angka terpublikasi dari **Soysal et al. (2023)**, **Mahapatra et al. (2025)**, dan **KAD (Zhang et al., 2023)** pada tabel perbandingan dengan pemisahan baris/catatan kaki yang jujur mengenai perbedaan protokol (split acak vs split pasien; pretraining MIMIC-CXR vs ImageNet).
- **Konsekuensi:**
  - *Positif:* Memberikan perbandingan empiris yang adil pada test set yang sama (<30 menit total GPU) sekaligus memperkaya konteks literatur terkini (2021–2025) tanpa klaim *apples-to-apples* yang menyesatkan.
  - *Negatif:* P01/P02 dilatih pada korpus MIMIC-CXR yang jauh lebih besar (bukan 10 kelas seen NIH), sehingga harus diposisikan sebagai *reference VLP zero-shot transfer*, bukan pesaing dengan anggaran data yang sama.

---

### ADR-04: Ruang Lingkup Multi-Seed (3 Seed: `42, 43, 44`) dan Pelaporan Varians
- **Status:** Diterima (18 Des 2026)
- **Konteks:** Feedback dosen #5 mewajibkan percobaan multi-seed (minimal 3 seed). Sebelumnya seluruh eksperimen hanya 1 seed (`s42`).
- **Keputusan:**
  1. Menjalankan **3 seed (`42, 43, 44`)** untuk seluruh eksperimen inti pembanding utama: **E02, E04, E06** (menjawab RQ1 variasi teks pada ASL), seluruh varian fusion **F1, F2, F3** (menjawab feedback #1), dan baseline image-only **I01** (menjawab feedback #2). Total 18 run baru, dibagi merata ke 4 anggota (4–5 run/anggota).
  2. Pelaporan di tabel utama menggunakan format **`mean ± std`** lintas 3 seed untuk `mAUROC_S`, `mAUROC_U`, dan `H`.
- **Konsekuensi:**
  - *Positif:* Memisahkan sinyal metodologis dari fluktuasi inisialisasi/shuffling; beban GPU hanya ~5,5–8 jam per anggota (masih menyisakan >12 jam buffer dari kuota 20+ jam Kaggle T4).
  - *Negatif:* Run lama non-inti (`E01, E03, E05` BCE, `E07` ResNet50, `E08` supervised BCE, `B2` Hayat) tetap 1 seed (`s42`) dan diberi tanda jelas di tabel.

---

### ADR-05: Revisi Bab 3 (`final_report.tex`) & Pembekuan Scope N01/Grad-CAM
- **Status:** Diterima (18 Des 2026)
- **Konteks:** Feedback dosen #4 meminta Bab 3 menjelaskan mekanisme pembuatan teks T1–T3 secara eksplisit. Selain itu, N01 (few-shot) dan Grad-CAM (A06) sebelumnya memakai checkpoint E04.
- **Keputusan:**
  1. Mempertahankan format IEEE berbahasa Inggris di `final_report.tex`. Memperluas Bab 3 dengan **diagram pipeline TikZ** pembuatan T1–T3, **tabel contoh 1 penyakit** (T1 vs T2 vs T3 + contoh hasil validasi), penjelasan rinci aturan validasi T3 & encoding PubMedBERT, serta sub-bagian perbandingan formal 4 mekanisme fusion.
  2. Mempertahankan hasil N01 dan Grad-CAM pada E04 (dengan catatan eksplisit di teks) agar fokus tim 100% pada 5 feedback dosen; pengulangan N01 hanya bersifat opsional pada H-2 (22 Des) jika semua tugas wajib selesai.

---

## Bagian B — Domain & Technical Glossary

| Istilah | Definisi dalam Proyek Ini |
|---|---|
| **Inductive GZSL** (*Generalized Zero-Shot Learning*) | Protokol di mana saat training dan pemilihan model (*validation*), model sama sekali tidak pernah melihat citra maupun label dari 4 kelas *unseen* (Pneumonia, Edema, Emphysema, Fibrosis). Saat *test*, model menilai seluruh 14 kelas sekaligus. |
| **Cosine Similarity Fusion (E02)** | Mekanisme interaksi *late similarity* dasar: vektor visual $v$ dan vektor teks $t_c$ sama-sama dinormalisasi L2 di ruang $\mathbb{R}^{768}$, lalu skor dihitung melalui $\cos(v, t_c)/\tau + b$. |
| **Low-Rank Bilinear Fusion (F1)** | Mekanisme fusion linier terfaktor: fitur visual $f$ dan teks $t_c$ diproyeksikan masing-masing ke ruang laten berdimensi rendah $r=256$ ($W_v f$, $W_t t_c$) lalu dikalikan secara *dot product* berskala $1/\sqrt{r}$ ditambah bias $b$. |
| **Feature-Level Concat/Hadamard MLP Fusion (F2)** | Mekanisme fusion non-linier: proyeksi visual $v'$ dan teks $t'_c$ digabung secara eksplisit melalui konkatenasi, perkalian elemen (*Hadamard product* $v' \odot t'_c$), dan selisih absolut ($|v' - t'_c|$), lalu diskor oleh satu MLP bersama (*shared MLP*) untuk semua kelas. |
| **Spatial Cross-Attention Fusion (F3)** | Mekanisme fusion berbasis atensi spasial: setiap embedding teks kelas $t_c$ bertindak sebagai *Query* terhadap 49 token spasial ($7\times 7$) dari *feature map* terakhir DenseNet-121 (*Key/Value*), menghasilkan representasi visual lokal khusus kelas $a_c$ sebelum diskor. |
| **Image-Only Seen-Only Baseline (I01)** | Model CNN murni (`DenseNet-121 + Linear(1024, 10)`) tanpa cabang teks, dilatih pada 10 kelas *seen* dengan split dan loss ASL yang identik dengan E02 untuk mengukur dampak penggunaan cabang teks terhadap `mAUROC_S`. |
| **T1 / T2 / T3** | Tiga tingkat representasi semantik teks per penyakit: **T1** = nama klinis terstandarisasi; **T2** = definisi verbatim ontologi (DO/MeSH/NCIt/HPO); **T3** = 3–5 kalimat temuan radiologis visual PA/AP hasil LLM yang telah melalui 4 aturan validasi manual. |
| **VLP Zero-Shot Transfer (P01, P02)** | Evaluasi langsung model *Vision-Language Pretraining* publik (BioViL/Xplainer, CheXzero) yang dilatih pada pasangan citra–laporan radiologi MIMIC-CXR ke `splits/test.csv` kita tanpa pelatihan ulang di NIH ChestX-ray14. |
| **Multi-Seed Variance (`mean ± std`)** | Variabilitas performa antar-run pelatihan dengan *random seed* berbeda (`42, 43, 44`) yang memengaruhi inisialisasi layer baru, urutan *mini-batch*, dan augmentasi; berbeda dari *test-set bootstrap CI* yang hanya mengukur ketidakpastian sampling pada test set untuk satu checkpoint. |
| **Config Terpilih** | Konfigurasi baseline ZSL dengan `val mAUROC_S` tertinggi dari matriks E01–E06, yaitu **E02** (`DenseNet-121 + T1 + ASL`, `val mAUROC_S = 0.8333`), yang menjadi titik acuan pembanding mekanisme fusion F1–F3 dan baseline image-only I01. |

