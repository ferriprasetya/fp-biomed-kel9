# 10. Rencana Revisi Pasca-Demo Final Progress (18–24 Des 2026)

Dokumen ini merupakan rencana kerja revisi pasca-demo final progress berdasarkan 5 poin feedback dosen, hasil audit terhadap eksperimen eksisting (`05_experiments.md`, `results/summary.csv`), dan keputusan hasil wawancara desain (`11_adr_revisi_pasca_demo.md`).

**Tenggat akhir:** **24 Desember 2026** (6 hari dari 18 Des).
**Kapasitas komputasi:** 4 anggota (Ferri, Fathur, Fayyazi, Seif), masing-masing memiliki kuota Kaggle T4 **>20 jam** (total >80 jam GPU).

---

## 1. Pemetaan Feedback Dosen & Analisis Gap Eksperimen Eksisting

| # | Feedback Dosen | Kondisi Saat Ini (`05_experiments.md` & `final_report.tex`) | Gap Utama | Solusi Revisi |
|---|---|---|---|---|
| 1 | Coba berbagai **teknik fusion** selain cosine saja, dan perjelas teknik fusionnya | Hanya ada 1 mekanisme interaksi (`ZSLModel`: proyeksi MLP ke 768 lalu `cos(v, t_c)/τ + b`) | Belum ada pembuktian apakah keterbatasan ZSL berasal dari interaksi cosine atau representasi teks; penjelasan fusion di Bab 3 masih singkat | Tambah **3 mekanisme fusion inductive ZSL** pada config terpilih E02 (`DenseNet-121 + T1 + ASL`): **F1 (Low-Rank Bilinear)**, **F2 (Concat/Hadamard + Shared MLP)**, dan **F3 (Spatial Cross-Attention)**; tulis persamaan & diagram perbandingan di Bab 3 |
| 2 | Uji **baseline training foto saja** (pipeline tanpa teks tambahan) | Hanya ada `E08` (supervised 14 kelas, melihat unseen, loss **BCE**); tidak ada baseline image-only pada 10 kelas seen dengan loss ASL | Belum diketahui apakah penambahan cabang teks membantu atau justru menurunkan performa kelas *seen* dibanding CNN murni tanpa teks | Tambah **I01 (Image-Only Seen-Only)**: `DenseNet-121 + Linear(1024, 10)` dilatih hanya pada 10 kelas seen dengan **ASL** (tanpa teks, 3 seed), dibandingkan langsung dengan E02 pada `mAUROC_S` |
| 3 | Bandingkan dengan **paper tambahan** (jangan hanya Hayat dkk.) | Tabel perbandingan (`tab:hayat`) hanya memuat Hayat et al. (2021) (paper + B1a/B1b/B2) | Kurang konteks posisi metode terhadap literatur ZSL/VLP CXR modern | Kombinasi: (a) jalankan inferensi zero-shot 2 model VLP publik (**P01 BioViL/Xplainer**, **P02 CheXzero**) langsung pada `splits/test.csv` kita (tanpa training, <15 menit/model), dan (b) perluas tabel literatur dengan **Soysal et al. (2023)** & **Mahapatra et al. (2025)** beserta catatan perbedaan protokol/pretraining |
| 4 | **Bab 3 `final_report.tex`** harus menjelaskan mekanisme pembuatan teks (T1–T3) | Bab 3 (`\subsection{Class semantic representations}`) hanya 1 paragraf padat; detail prompt, sumber ontologi, dan log edit dilempar ke Appendix | Pembaca tidak melihat alur sistematis konstruksi T1–T3 di badan metodologi utama | Perluas Bab 3 dengan: (a) **diagram pipeline TikZ** alur pembuatan T1/T2/T3 → validasi → PubMedBERT encoding, (b) **tabel contoh konkret 1 penyakit** (mis. *Effusion* atau *Pneumonia*) untuk T1 vs T2 vs T3, dan (c) sub-bagian terstruktur mekanisme normalisasi T1, hierarki ontologi T2, prompt + aturan validasi T3, serta pooling/L2 |
| 5 | Percobaan **multi-seed**, minimal **3 seed** | Seluruh run (`E01–E08`, `B2`) hanya 1 seed (`s42`); `E10–E11` dibatalkan 6 Des | Tidak ada estimasi varians pelatihan antar-seed (`mean ± std`), hanya test-set bootstrap | Jalankan **3 seed (`42, 43, 44`)** untuk semua eksperimen pembanding utama: **E02, E04, E06** (tambah `s43, s44`), seluruh **F1–F3** (`s42, s43, s44`), dan **I01** (`s42, s43, s44`) |

> **Catatan N01 (Few-Shot) & Grad-CAM (A06):** Tetap memakai hasil E04 yang sudah ada dengan penjelasan transparan di laporan (prioritas utama adalah 5 feedback dosen). Pengulangan N01 pada model fusion terbaik hanya dilakukan jika ada sisa waktu pada H-2 (22 Des).

---

## 2. Spesifikasi Teknis Model Baru

Semua model baru mempertahankan **hiperparameter identik dengan E02** (`DenseNet-121` pretrained ImageNet, `AdamW lr=1e-4`, `weight_decay=1e-4`, `batch_size=64`, `epochs=10`, `patience=2`, `AMP=true`, `224×224`, loss **ASL** $\gamma_+=0, \gamma_-=4, m=0.05$, pemilihan checkpoint berdasarkan `val mAUROC_S`). Dengan demikian, selisih performa murni berasal dari **mekanisme fusion** atau **ada/tidaknya teks**.

Seluruh varian fusion **tetap inductive ZSL**: tidak memiliki bobot spesifik per kelas $c$, sehingga embedding teks kelas *unseen* ($t_c \in \mathbb{R}^{768}$) tetap dapat dimasukkan saat inferensi.

### 2.1 Tiga Mekanisme Fusion Baru (pada E02: `DenseNet-121 + T1 + ASL`)

| ID | Nama Fusion | Formulasi Matematis | Dimensi & Proteksi Overfitting (10 Seen) |
|---|---|---|---|
| **E02** *(eksisting)* | **Cosine Similarity** (Late Similarity) | $v = \text{L2}(\text{MLP}(f))$, $z_c = \frac{\cos(v, t_c)}{\tau} + b$ | Proyeksi `1024→512→768`, $\tau=0.07$, skalar $b$ |
| **F1** | **Low-Rank Bilinear** (`bilinear`) | $u_v = \text{Dropout}(W_v f)$, $u_t = \text{Dropout}(W_t t_c)$, $z_c = \frac{u_v^\top u_t}{\sqrt{r}} + b$ (atau dengan L2 + $\tau$) | Rank bottleneck $r = 256$ (`W_v: 1024→256`, `W_t: 768→256`, dropout `0.2`). Menghindari matriks penuh $768\times 768$ (590K param) yang rentan overfit ke subruang 10 kelas seen |
| **F2** | **Feature-Level Concat/Hadamard + Shared MLP** (`mlp_fusion`) | $v' = \text{ReLU}(W_v f) \in \mathbb{R}^{256}$, $t'_c = \text{ReLU}(W_t t_c) \in \mathbb{R}^{256}$, $h_c = [v';\, t'_c;\, v' \odot t'_c;\, |v' - t'_c|] \in \mathbb{R}^{1024}$, $z_c = \text{MLP}_{\text{shared}}(h_c) \in \mathbb{R}$ | Proyeksi ke bottleneck 256, interaksi eksplisit perkalian elemen ($v' \odot t'_c$) & selisih absolut ($|v' - t'_c|$), lalu shared MLP `1024→256→1` (ReLU + dropout `0.2`) yang identik untuk semua kelas $c$ |
| **F3** | **Spatial Cross-Attention** (`cross_attn`) | Ambil feature map spasial sebelum global pooling $F_{\text{sp}} \in \mathbb{R}^{49 \times 1024}$ ($7\times 7$ grid). Query dari teks $Q = W_q T \in \mathbb{R}^{14 \times 256}$, Key/Value dari citra $K = W_k F_{\text{sp}}, V = W_v F_{\text{sp}} \in \mathbb{R}^{49 \times 256}$. Multi-Head Attention ($H=4$): $a_c = \text{MHA}(q_c, K, V) \in \mathbb{R}^{256}$. Skor: $z_c = \frac{\cos(\text{L2}(a_c), \text{L2}(q_c))}{\tau} + b$ | Terinspirasi KAD / Query2Label: setiap kelas penyakit menghadiri (*attend*) region paru berbeda di grid $7\times 7$, bukan fitur global tunggal. Dimensi $d=256$, $H=4$, dropout `0.2`, tetap inductive ZSL |

### 2.2 Baseline Image-Only Seen-Only (`I01`)

- **Arsitektur (`model: image_only_seen`):** `DenseNet-121` (pretrained ImageNet) → `nn.Linear(1024, 10)` (hanya 10 kelas *seen*, tanpa cabang teks, tanpa embedding PubMedBERT).
- **Training:** Data `train.csv` (unseen-filtered, identik dengan E02), loss **ASL** ($\gamma_+=0, \gamma_-=4, m=0.05$), hiperparameter identik dengan E02, 3 seed (`42, 43, 44`).
- **Evaluasi:** Hanya mengevaluasi `mAUROC_S` (dan per-disease AUROC pada 10 kelas seen) pada `splits/test.csv`. Kolom *unseen* ditandai `N/A` (tidak dapat memprediksi unseen tanpa teks).
- **Tujuan metodologis:** Mengukur secara adil (same data, same backbone, same ASL loss) apakah arsitektur ZSL berbasis teks (E02, F1–F3) mengorbankan atau justru membantu performa klasifikasi kelas *seen* dibanding klasifikasi citra murni.

### 2.3 Pembanding Paper Tambahan (`P01`, `P02` + Tabel Literatur)

| ID | Paper / Model | Jenis Evaluasi | Protokol & Catatan Kejujuran |
|---|---|---|---|
| **P01** | **BioViL / Xplainer** (Pellegrini et al., 2023 / Bannur et al.) | **Inferensi langsung** pada `splits/test.csv` kita (tanpa training, <15 menit di T4) | Pretrained VLP pada **MIMIC-CXR** (bukan dilatih pada 10 seen NIH). Diberi label jelas *VLP Zero-Shot Transfer (MIMIC-CXR pretrained)*; memakai prompt observasi Xplainer / T3 |
| **P02** | **CheXzero** (Tiu et al., 2022) | **Inferensi langsung** pada `splits/test.csv` kita (tanpa training, <15 menit di T4) | CLIP ViT-B/32 pretrained pada **MIMIC-CXR** (laporan radiologi), inferensi positif/negatif (`"{disease}"` vs `"no {disease}"`). Label jelas *VLP Zero-Shot Transfer* |
| **Lit-1** | **Soysal et al. (2023)** (IEEE Access) | **Tabel literatur** (angka paper) | ZSL berbasis ontologi di ChestX-ray14; catat perbedaan split kelas seen/unseen & evaluasi |
| **Lit-2** | **Mahapatra et al. (2025)** (IEEE TMI) | **Tabel literatur** (angka paper) | Multi-label GZSL CXR dengan feature disentanglement; catat perbedaan split (mengikuti Hayat random split vs patient-level split kita) |
| **Lit-3** | **KAD (Zhang et al., 2023)** (Nature Comm.) | **Tabel literatur** (angka paper) | Knowledge-enhanced VLP (MIMIC-CXR + UMLS) diuji zero-shot pada ChestX-ray14 |

> **Mitigasi P01/P02:** Jika salah satu checkpoint publik (mis. CheXzero Google Drive) bermasalah di Kaggle, gunakan HuggingFace mirror resmi atau fallback ke `BioViL-T` / `BiomedCLIP` dan catat secara eksplisit di log.

---

## 3. Matriks Eksperimen Revisi & Pembagian Paralel Merata

Total eksperimen baru: **18 training runs** + **2 inference-only runs** (P01, P02).
Estimasi durasi per training run di Kaggle T4: **~75–90 menit** (~1,3–1,5 jam).

### 3.1 Matriks Lengkap Run Baru

| Kelompok | Run ID | Model / Fusion | Teks | Loss | Seed | Status | Pemilik |
|---|---|---|---|---|---|---|---|
| **Multi-seed E02** | `E02_T1_asl_densenet121_s43` | Cosine (ZSL) | T1 | ASL | 43 | Baru | **Fathur** |
| | `E02_T1_asl_densenet121_s44` | Cosine (ZSL) | T1 | ASL | 44 | Baru | **Fathur** |
| **Multi-seed E04** | `E04_T2_asl_densenet121_s43` | Cosine (ZSL) | T2 | ASL | 43 | Baru | **Fayyazi** |
| | `E04_T2_asl_densenet121_s44` | Cosine (ZSL) | T2 | ASL | 44 | Baru | **Fayyazi** |
| **Multi-seed E06** | `E06_T3_asl_densenet121_s43` | Cosine (ZSL) | T3 | ASL | 43 | Baru | **Ferri** |
| | `E06_T3_asl_densenet121_s44` | Cosine (ZSL) | T3 | ASL | 44 | Baru | **Ferri** |
| **Fusion F1** | `F1_T1_asl_bilinear_s42` | Low-Rank Bilinear | T1 | ASL | 42 | Baru | **Fathur** |
| | `F1_T1_asl_bilinear_s43` | Low-Rank Bilinear | T1 | ASL | 43 | Baru | **Fathur** |
| | `F1_T1_asl_bilinear_s44` | Low-Rank Bilinear | T1 | ASL | 44 | Baru | **Fathur** |
| **Fusion F2** | `F2_T1_asl_mlp_s42` | Concat/Hadamard MLP | T1 | ASL | 42 | Baru | **Fayyazi** |
| | `F2_T1_asl_mlp_s43` | Concat/Hadamard MLP | T1 | ASL | 43 | Baru | **Fayyazi** |
| | `F2_T1_asl_mlp_s44` | Concat/Hadamard MLP | T1 | ASL | 44 | Baru | **Fayyazi** |
| **Fusion F3** | `F3_T1_asl_xattn_s42` | Spatial Cross-Attn | T1 | ASL | 42 | Baru | **Ferri** |
| | `F3_T1_asl_xattn_s43` | Spatial Cross-Attn | T1 | ASL | 43 | Baru | **Ferri** |
| | `F3_T1_asl_xattn_s44` | Spatial Cross-Attn | T1 | ASL | 44 | Baru | **Seif** |
| **Image-Only I01** | `I01_imgonly_asl_densenet121_s42` | Image-Only (10 seen) | — | ASL | 42 | Baru | **Seif** |
| | `I01_imgonly_asl_densenet121_s43` | Image-Only (10 seen) | — | ASL | 43 | Baru | **Seif** |
| | `I01_imgonly_asl_densenet121_s44` | Image-Only (10 seen) | — | ASL | 44 | Baru | **Seif** |
| **Paper VLP** | `P01_biovil_xplainer_test` | BioViL / Xplainer | Prompt | — | — | Inferensi | **Fayyazi** |
| | `P02_chexzero_test` | CheXzero (CLIP) | Prompt | — | — | Inferensi | **Seif** |

*(Catatan: `E02_s42`, `E04_s42`, `E06_s42` sudah selesai dan tidak perlu diulang.)*

### 3.2 Ringkasan Beban Paralel per Anggota

| Anggota | Training Runs | Inferensi / Kode | Est. GPU Kaggle | Sisa Buffer Kuota (dari 20+ jam) | Tanggung Jawab Analisis & Laporan (`final_report.tex`) |
|---|---|---|---|---|---|
| **Ferri** | **4 runs** (`E06 s43–44`, `F3 s42–43`) | Implementasi `F1/F2/F3`, `I01`, smoke test, config YAML, skrip inferensi `P01/P02` | ~5,5–6 jam | >14 jam | **Bab 3 (Method):** mekanisme T1–T3 (diagram TikZ + tabel contoh + validasi), formulasi F1/F2/F3 & I01 |
| **Fathur** | **5 runs** (`E02 s43–44`, `F1 s42–44`) | Jalankan `merge_results.py` + skrip agregasi multi-seed (`mean ± std`) | ~6,5–7,5 jam | >12,5 jam | **Bab 5 (Results):** tabel multi-seed (E02/E04/E06, F1–F3, I01) & analisis efek fusion + image-only |
| **Fayyazi** | **5 runs** (`E04 s43–44`, `F2 s42–44`) | Jalankan **P01** (BioViL/Xplainer zero-shot inference, ~15 mnt) | ~7–8 jam | >12 jam | **Bab 6 (Discussion):** interpretasi perbandingan fusion, trade-off image-only vs ZSL, varians seed |
| **Seif** | **4 runs** (`I01 s42–44`, `F3 s44`) | Jalankan **P02** (CheXzero zero-shot inference, ~15 mnt) + kompilasi tabel literatur Soysal (2023), Mahapatra (2025), KAD (2023) | ~5,5–6,5 jam | >13,5 jam | **Bab 2 & Bab 5.4 (Related Work & Comparison):** perluasan tabel & narasi perbandingan paper tambahan |

---

## 4. Rencana Revisi Bab 3 `final_report.tex` (Feedback #4)

Sub-bagian `\subsection{Class semantic representations}` di [final_report.tex](file:///home/ferri/ITS/semester5/komputasi_biomedik/fp/fp-zsl-cxr/final_report.tex#L150-L174) akan direstrukturisasi agar pembaca memahami **mekanisme pembuatan T1–T3** tanpa harus membuka Appendix:

1. **Diagram Pipeline (TikZ):** Alur paralel 3 jalur (T1 Label Normalization → T2 Ontology Priority Lookup [DO → MeSH → NCIt → HPO] → T3 LLM Radiographic Prompting + 4-Rule Manual Validation Loop) → Frozen PubMedBERT → Token Mean Pooling + Sentence Averaging + L2 Normalization → $T \in \mathbb{R}^{14\times 768}$.
2. **Penjelasan Mekanisme per Varian:**
   - **T1:** Aturan pemetaan 14 nama label NIH ke terminologi klinis standar (contoh: *Infiltration* → *"pulmonary infiltrate"*, *Effusion* → *"pleural effusion"*).
   - **T2:** Hierarki pencarian definisi verbatim ontologi biomedis (Disease Ontology sebagai prioritas utama, lalu MeSH, NCIt, HPO), jumlah kelas per sumber (5/5/3/1), dan aturan menjaga objektivitas (tanpa modifikasi teks definisi).
   - **T3:** Mekanisme prompt berbasis persona radiolog (5 temuan visual PA/AP, larangan menyebut nama penyakit untuk mencegah *shortcut* ke T1, larangan menyebut gejala/terapi/CT), dilanjutkan **4 aturan kurasi/validasi** (cek konsistensi terhadap T2 & referensi radiologi, hapus temuan non-CXR/CT-only seperti *honeycombing*, hapus temuan terlalu generik, perbaikan frasa), serta ringkasan statistik kurasi (70 → 63 kalimat; 7 dihapus, 9 diedit; status *frozen* sebelum training).
3. **Tabel Contoh Konkret (1 Penyakit Unseen, mis. *Pneumonia* atau *Fibrosis*):** Menampilkan perbandingan langsung teks mentah T1, T2, dan T3 (termasuk contoh kalimat yang dihapus saat validasi T3) langsung di Bab 3.
4. **Sub-bagian Fusion (`\subsection{Multimodal fusion mechanisms}`):** Menggantikan penjelasan cosine singkat dengan perbandingan formal 4 mekanisme interaksi (Cosine, Low-Rank Bilinear, Concat/Hadamard MLP, Spatial Cross-Attention) + jumlah parameter tambahan masing-masing.

---

## 5. Jadwal Eksekusi Harian (18–24 Des 2026)

| Tanggal | Fase | Ferri | Fathur | Fayyazi | Seif |
|---|---|---|---|---|---|
| **Jum 18 Des** (Sore–Malam) | **Fondasi Kode** | Implementasi `F1, F2, F3, I01` di `common/model.py` & `train.py`; buat 18 YAML config; smoke test (2% data, 1 epoch) semua model baru; **umumkan "fondasi revisi siap"** | Review config `E02 s43–44` & `F1`; siapkan Kaggle notebook | Review config `E04 s43–44` & `F2`; siapkan Kaggle notebook | Kompilasi angka & protokol literatur Soysal (2023), Mahapatra (2025), KAD (2023); siapkan Kaggle notebook |
| **Sab 19 Des** | **Training Paralel Gelombang 1** | Push skrip inferensi `P01/P02`; jalankan **`E06 s43` & `E06 s44`** | Jalankan **`E02 s43`, `E02 s44`, `F1 s42`** | Jalankan **`E04 s43`, `E04 s44`, `F2 s42`** | Jalankan **`I01 s42`, `I01 s43`, `I01 s44`** |
| **Min 20 Des** | **Training Paralel Gelombang 2 + Inferensi VLP** | Jalankan **`F3 s42` & `F3 s43`** | Jalankan **`F1 s43` & `F1 s44`** | Jalankan **`F2 s43` & `F2 s44`** + **`P01` (BioViL/Xplainer)** | Jalankan **`F3 s44`** + **`P02` (CheXzero)** |
| **Sen 21 Des** | **Feature Freeze & Agregasi Hasil** | **Buffer/rerun** jika ada run gagal; tambah skrip agregasi multi-seed (`mean ± std`) | Jalankan `merge_results.py` & agregasi multi-seed; bagikan tabel gabungan lengkap | Cek hasil `P01`, mulai draft analisis Diskusi (fusion + seed variance) | Cek hasil `P02`, finalisasi tabel perbandingan paper tambahan |
| **Sel 22 Des** | **Penulisan Laporan (`final_report.tex`)** | Revisi **Bab 3** (pipeline T1–T3 TikZ, tabel contoh, formulasi F1–F3 & I01) + *(opsional: rerun N01 jika semua selesai)* | Update **Bab 5** (tabel utama multi-seed, tabel fusion, tabel image-only vs ZSL) | Update **Bab 6** (Diskusi & Keterbatasan baru) + Abstrak/Kesimpulan | Update **Bab 2 & Bab 5.4** (perbandingan Hayat, BioViL/Xplainer, CheXzero, Soysal, Mahapatra, KAD) |
| **Rab 23 Des** | **Review Silang & Kompilasi PDF** | Kompilasi LaTeX, cek konsistensi seluruh angka `summary.csv` ↔ `final_report.tex`, update slide presentasi jika perlu | Review silang Bab 3 & 6 | Review silang Bab 5 & 5.4 | Review silang Bab 3 & 5; cek sitasi BibTeX |
| **Kam 24 Des** | **Finalisasi & Pengumpulan** | Final check PDF, repo git clean, push semua `results/` & `final_report.pdf`, **submit sebelum tenggat** | Verifikasi semua artifact & link checkpoint | Verifikasi semua artifact & link checkpoint | Verifikasi semua artifact & link checkpoint |

---

## 6. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| `F3` (Spatial Cross-Attention) OOM atau jauh lebih lambat di T4 | Training `F3` molor | Uji di smoke test pada 18 Des; fitur spasial DenseNet hanya $7\times 7 = 49$ token (sangat ringan untuk attention $14\times 49$ dengan $d=256$ + AMP). Jika tetap lambat, gunakan `grad_accum` tanpa ubah effective batch size 64 |
| `F1` atau `F2` overfit berat pada 10 kelas seen (U turun drastis) | Hasil fusion lebih rendah dari cosine | Itu **temuan ilmiah yang valid** (bukan kegagalan!): kapasitas parameter fusion lebih tinggi pada 10 kelas seen dapat memperparah bias seen-unseen. Tetap dilaporkan jujur & dianalisis di Diskusi |
| Checkpoint `P02` (CheXzero) bermasalah saat unduh di Kaggle | Perbandingan VLP tertunda | Jalankan `P01` (BioViL/Xplainer via HuggingFace) lebih dulu; jika `P02` gagal unduh dalam 2 jam, fallback ke `BiomedCLIP` (HuggingFace) atau cukup `P01` + angka paper CheXzero di tabel literatur |
| Satu anggota terlambat menyelesaikan run di 20 Des | Agregasi 21 Des tertahan | Kuota GPU tiap anggota masih >12 jam buffer; run yang belum jalan pada Minggu malam langsung dialihkan ke anggota yang sudah selesai |
| Evaluasi `I01` error karena output 10 kolom (bukan 14) | `evaluate.py` crash | Pada `common/evaluate.py`, tambahkan penanganan `model == "image_only_seen"`: hitung `mAUROC_S` & 10 AUROC seen, set `mAUROC_U = NaN`, `H = NaN` secara eksplisit |

