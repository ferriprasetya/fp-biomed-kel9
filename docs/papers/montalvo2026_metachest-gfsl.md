# MetaChest: generalized few-shot learning of pathologies from chest X-rays

| Field | Isi |
|---|---|
| Sitasi | Montalvo-Lezama, B., & Fuentes-Pineda, G. (2026). MetaChest: generalized few-shot learning of pathologies from chest X-rays. *Visual Computing for Industry, Biomedicine, and Art*, 9:4. https://doi.org/10.1186/s42492-026-00214-4 |
| File | `docs/papers/pdf/montalvo2026_metachest-gfsl.pdf` |
| Ref §17 | 13 |
| Reviewer | Ferri |
| Tanggal review | 2026-12-06 |
| Relevansi | Pembanding paradigma (GFSL vs GZSL) / kandidat metode non-embedding-teks / dukungan empiris resolusi & backbone |

## Ringkasan
Paper ini mengkaji *generalized few-shot learning* (GFSL) multi-label pada rontgen dada — skenario ketika model harus mengenali patologi baru dari sedikit contoh berlabel ($k$-shot, $k \in \{1, 5, 15, 30\}$) sambil tetap mempertahankan kinerja pada patologi yang sudah dikenal (seen) (hlm. 1, 8, 12). Penulis memperkenalkan benchmark **MetaChest** (479.215 citra dari gabungan CheXpert, MIMIC-CXR-JPG, ChestX-ray14, dan PadChest; 15 patologi) beserta partisi kelas disjoint untuk meta-learning dan algoritma pembangkit episode multi-label (hlm. 4, 6, 8). Dua pendekatan dibandingkan: **BatchBased** (standard transfer learning pada kelas seen diikuti pelatihan ulang linear head di tiap episode dengan backbone dibekukan) dan **ProtoNet-ML** (ekstensi multi-label ProtoNet dengan sigmoid atas selisih jarak rata-rata ke prototipe) (hlm. 9–10). Hasil utama menunjukkan bahwa **BatchBased secara konsisten mengungguli ProtoNet-ML** hampir di semua konfigurasi (kecuali sebagian setting 1-unseen / 1-shot), pre-training ImageNet-1K selalu membantu, resolusi lebih tinggi menaikkan kinerja secara moderat dengan biaya komputasi jauh lebih besar, dan arsitektur efisien (mis. ConvNeXt-Atto, MobileNetV3) mendekati kinerja arsitektur besar (hlm. 11–16).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | MetaChest: gabungan CheXpert, MIMIC-CXR-JPG, ChestX-ray14, PadChest (479.215 citra, pasien usia 10–80 tahun; 322.475 multi-label, 156.740 normal; hlm. 4). Partisi kelas disjoint: 7 `C_meta-trn`, 3 `C_meta-val`, 5 `C_meta-tst` (hlm. 6, Tabel 2). Citra dipisah disjoint ke `D_meta-trn`, `D_meta-val`, `D_meta-tst` (hlm. 8, Fig. 3); pemisahan per pasien tidak dilaporkan. | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Meta-val: Emphysema, Fibrosis, Hernia (3 kelas). Meta-test: Cardiomegaly, Edema, Pneumothorax, Consolidation, Pneumonia (5 kelas) (hlm. 6, Tabel 2). | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | Default: MobileNetV3-Small-0.75 (ImageNet-1K), 384 × 384 (hlm. 10, Tabel 3). Juga diuji MobileNetV3-Large-1.0, MobileViTV2-1.0/2.0, ConvNeXt-Atto/Tiny, DenseNet-121, DenseNet-161 pada resolusi 224–1024 (hlm. 14–16, Tabel 7–8). | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Tidak ada (murni berbasis contoh visual $k$-shot; tidak memakai teks/ontologi/embedding kelas). | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | Tidak dilaporkan secara eksplisit di teks (hlm. 9–10 hanya menyebut output probabilitas biner dengan fungsi sigmoid). | BCE / ASL, hanya label seen |
| Pemilihan model | Early stopping (patience 10, max 150 epoch) berdasarkan **HM pada meta-validation episodes** (yang mengandung kelas unseen `C_meta-val`; hlm. 10, Tabel 3). | val mAUROC seen (tanpa informasi unseen) |

## Hasil yang bisa dikutip
Semua nilai di bawah dalam skala persentase (0–100) ± 95% CI, dirata-rata atas 10.000 episode meta-test (hlm. 10). Default: BatchBased, MobileNetV3-Small-0.75 (ImageNet-1K), 384 × 384, 3-way, 1-unseen, 30-shot, kecuali disebutkan lain.

| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, MobileNetV3Large100, ImageNet-1K (3-way, 1-unseen, 30-shot) | 86.49 ± 0.11 / 83.80 ± 0.31 / 84.08 ± 0.22 | hlm. 11, Tabel 4 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, MobileNetV3Large100, Random init | 82.42 ± 0.14 / 78.17 ± 0.35 / 78.83 ± 0.25 | hlm. 11, Tabel 4 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, ProtoNet-ML, MobileNetV3Large100, ImageNet-1K | 82.10 ± 0.12 / 79.45 ± 0.30 / 79.77 ± 0.20 | hlm. 11, Tabel 4 |
| HM (AUC-ROC) | GFSL, 3-way, 1-unseen, 1-shot (BatchBased vs ProtoNet-ML) | 70.32 ± 0.31 vs 73.28 ± 0.21 | hlm. 12, Tabel 5 |
| HM (AUC-ROC) | GFSL, 5-way, 1-unseen, 30-shot (BatchBased vs ProtoNet-ML) | 85.34 ± 0.08 vs 81.24 ± 0.10 | hlm. 12, Tabel 5 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, 5-way, 1-unseen, 30-shot | 85.59 ± 0.07 / 85.36 ± 0.13 / 85.34 ± 0.08 | hlm. 13, Tabel 6 |
| Unseen / HM (AUC-ROC) | SFSL (5-way, 5-unseen), BatchBased: 1-shot / 5-shot / 15-shot / 30-shot | 58.79 / 65.73 / 70.43 / 73.07 | hlm. 13, Tabel 6 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, DenseNet-121, 224 × 224 (batch size 32) | 84.97 ± 0.12 / 83.27 ± 0.29 / 83.17 ± 0.21 | hlm. 14, Tabel 7 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, DenseNet-121, 384 × 384 (batch size 32) | 85.04 ± 0.12 / 82.97 ± 0.29 / 83.03 ± 0.20 | hlm. 14, Tabel 7 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, DenseNet-121, 512 × 512 (batch size 32) | 85.39 ± 0.12 / 83.37 ± 0.29 / 83.43 ± 0.20 | hlm. 14, Tabel 7 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, ConvNeXt-Tiny, 768 × 768 (tertinggi di eksperimen resolusi) | 88.16 ± 0.10 / 84.53 ± 0.30 / 85.29 ± 0.22 | hlm. 14, Tabel 7 |
| Seen / Unseen / HM (AUC-ROC) | GFSL, BatchBased, 384 × 384: ConvNeXt-Atto (3,37M) vs ConvNeXt-Tiny (27,81M) | 86.88 / 84.47 / 84.71 vs 87.85 / 84.58 / 85.22 | hlm. 16, Tabel 8 |

## Definisi metrik di paper
- **Seen** (hlm. 10): AUC-ROC dari **seluruh label kelas seen dalam satu episode yang digabung sebagai satu tugas klasifikasi biner** (*"The AUC-ROC of all labels of the seen classes in the episode as a single binary classification task"*), lalu dirata-rata atas 10.000 episode meta-test beserta 95% CI. Ini setara micro-averaged AUC-ROC per episode, bukan macro-average per penyakit.
- **Unseen** (hlm. 11): sama seperti Seen, tetapi untuk seluruh label kelas unseen dalam episode sebagai satu tugas klasifikasi biner.
- **HM** (hlm. 11): harmonic mean $\text{HM} = \frac{2 \times \text{Seen} \times \text{Unseen}}{\text{Seen} + \text{Unseen}}$. Pada kasus SFSL murni ($n_{\text{unseen}} = n\text{-way}$, tidak ada kelas seen), nilai HM dilaporkan sama dengan Unseen (hlm. 13, Tabel 6).
- **Jaminan contoh negatif**: setiap subset $D_{\text{trn}}$ dan $D_{\text{tst}}$ selalu ditambah 1 citra *not finding* agar setiap kelas memiliki minimal satu contoh negatif sehingga ROC-AUC selalu terdefinisi (hlm. 9).
- **P/R/F1@k, mAP, threshold**: tidak digunakan / tidak dilaporkan.

## Perbedaan protokol dengan proyek ini
- **Paradigma GFSL ($k \ge 1$ shot) vs GZSL ($k = 0$ shot)** → **tidak sebanding langsung**. Di MetaChest, model selalu diberi $k \in \{1, 5, 15, 30\}$ citra berlabel dari kelas unseen untuk mengadaptasi head (BatchBased) atau membentuk prototipe (ProtoNet-ML), sedangkan di proyek kita kelas unseen dikenali murni dari teks klinis tanpa contoh citra ($k = 0$).
- **Evaluasi episodik (3–5 way, 10.000 episode) vs seluruh test set (14 kelas sekaligus)** → **tidak sebanding langsung**. Episode MetaChest menyaring keluar citra yang memiliki label di luar $n$-way terpilih (`C_excluded`, hlm. 8), sehingga distraktor kelas lain lebih sedikit dibanding evaluasi 14 kelas penuh pada seluruh test set resmi NIH (termasuk ±39% citra No Finding).
- **Definisi AUROC micro/pooled per episode vs macro per penyakit** → **tidak sebanding langsung**. Menggabungkan semua label seen (atau unseen) menjadi satu tugas biner dapat menghasilkan skor berbeda dari rata-rata AUROC per penyakit (mAUROC-S / mAUROC-U) yang kita pakai.
- **Dataset gabungan 4 rumah sakit (479.215 citra) vs ChestX-ray14 tunggal (112.120 citra)** → skala training dan variasi domain berbeda jauh; sebagian kelas seen/unseen di MetaChest juga berbeda dari split Hayat dkk. (di MetaChest, Emphysema & Fibrosis masuk `C_meta-val`, sedangkan Pneumonia & Edema masuk `C_meta-tst` bersama Cardiomegaly, Pneumothorax, Consolidation).
- **Pemilihan model memakai kelas unseen validasi (`C_meta-val`)** → berbeda dari protokol inductive ZSL ketat kita yang memilih model hanya dari `val mAUROC seen`.
- **Pemisahan per pasien**: tidak dilaporkan secara eksplisit apakah pembagian `D_meta-trn`/`D_meta-val`/`D_meta-tst` bebas kebocoran pasien pada masing-masing dataset sumber (hlm. 4, 8).

## Kelemahan / kejanggalan
- **Inkonsistensi jumlah kelas antara teks dan Tabel 2**: di hlm. 4 tertulis *"from the remaining nine pathologies, the five with the largest number of images were selected for Cmeta-trn and the other four for Cmeta-val"* (5 + 4 + 5 = 14 kelas), padahal MetaChest memiliki 15 patologi dan Tabel 2 (hlm. 6) memuat **7** kelas di `C_meta-trn`, **3** kelas di `C_meta-val`, dan **5** kelas di `C_meta-tst`.
- **Salah baca tanda selisih pada hasil DenseNet-121 (hlm. 14)**: teks menyatakan *"All three architectures exhibit improved performance at a resolution of 384 × 384 ... DenseNet-121 achieve gains of 0.14 HM points"*, padahal di Tabel 7 (hlm. 14) HM DenseNet-121 justru **turun** 0,14 poin dari `83.17 ± 0.21` (224 × 224) menjadi `83.03 ± 0.20` (384 × 384).
- **Fungsi loss tidak disebutkan secara eksplisit**: teks (hlm. 9–10) menyebut probabilitas biner berbasis sigmoid, tetapi tidak pernah menuliskan loss function yang dipakai saat training maupun adaptasi head.
- **Perbedaan default `lr_head` antara Tabel 3 dan Tabel 9**: Tabel 3 (hlm. 10) mencantumkan `Meta-tst lrhead = 0.05`, sedangkan analisis hiperparameter di Tabel 9 (hlm. 17) hanya menguji `0.01` dan `0.005` — dan angka `82.57 ± 0.23` untuk `lrhead = 0.005, ptctrn = 0.5` di Tabel 9 identik persis dengan angka default `3-way, 1-unseen, 30-shot` di Tabel 5 (hlm. 12) dan Tabel 6 (hlm. 13).
- **Tidak ada verifikasi patient-level split**: paper memisahkan citra disjoint antar meta-set (hlm. 8, Fig. 3), tetapi tidak menjelaskan apakah citra berbeda dari pasien yang sama bisa muncul di meta-train dan meta-test.

## Yang kita pakai atau tiru
- **Dukungan empiris keputusan resolusi 224 × 224 (`08_decisions_refs.md` §16, `03_model_training.md` §8.4)**: Tabel 7 (hlm. 14) menunjukkan bahwa pada **DenseNet-121**, kenaikan resolusi dari 224 × 224 (`HM = 83.17`) ke 384 × 384 (`83.03`) tidak memberi peningkatan, dan ke 512 × 512 (`83.43`) hanya naik 0,26 poin HM dengan biaya memori GPU yang jauh lebih tinggi (768 dan 1024 bahkan OOM untuk DenseNet-121, hlm. 15).
- **Kandidat eksperimen metode non-embedding-teks (revisi v1.6 di `08_decisions_refs.md` §16)**: jika tim ingin menambahkan perbandingan metode selain ZSL berbasis embedding teks tanpa laporan radiologi, **BatchBased** (membekukan backbone DenseNet-121 yang dilatih pada 10 seen lalu melatih linear head dengan $k$-shot, mis. $k=1, 5$, untuk 4 unseen) atau **ProtoNet-ML** (prototipe rata-rata embedding visual $k$-shot) sangat mudah diterapkan pada pipeline ChestX-ray14 kita untuk menjawab pertanyaan: *berapa contoh visual berlabel ($k$-shot) yang setara dengan informasi teks klinis T3 pada $k=0$?*
- **Konteks latar belakang (bab Pendahuluan / Diskusi)**: membedakan secara jelas posisi proyek kita (GZSL, $k=0$ dengan semantik teks) terhadap GFSL ($k \ge 1$ dengan contoh citra berlabel) seperti MetaChest.
