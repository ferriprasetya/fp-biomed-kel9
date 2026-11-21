# Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning

| Field | Isi |
|---|---|
| Sitasi | Tiu, E., Talius, E., Patel, P., Langlotz, C. P., Ng, A. Y., & Rajpurkar, P. (2022). Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning. *Nature Biomedical Engineering*, 6(12), 1399–1406. https://doi.org/10.1038/s41551-022-00936-9 |
| File | `docs/papers/pdf/tiu2022_chexzero.pdf` |
| Ref §17 | 4 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Latar / pembanding paradigma (vision-language self-supervised berbasis laporan radiologi vs label-only GZSL) |

## Ringkasan
Paper memperkenalkan **CheXzero**, metode self-supervised contrastive learning berbasis CLIP yang dilatih pada 377.110 pasangan citra rontgen dada dan laporan radiologi mentah (bagian *impressions*) dari MIMIC-CXR tanpa anotasi label eksplisit (hlm. 1399, 1404–1405). Saat inferensi multi-label, setiap penyakit dievaluasi dengan prosedur positive–negative softmax menggunakan pasangan prompt `<label>` dan `no <label>` (hlm. 1400, 1405). Pada CheXpert test set (5 patologi kompetisi), ensemble 10 checkpoint CheXzero mencapai mean AUC `0.889` serta mean MCC `0.523` dan mean F1 `0.606` yang tidak berbeda signifikan secara statistik dari rata-rata tiga radiolog bersertifikat (MCC `0.530`, F1 `0.619`), sekaligus mengungguli baseline self-supervised ConVIRT, MedAug, dan MoCo-CXR (hlm. 1400, 1402, Tabel 1–2). Pada validasi eksternal PadChest (n = 39.053), CheXzero meraih AUC ≥ `0.900` pada 6 temuan dan ≥ `0.700` pada 38 dari 57 temuan (n > 50), serta mengungguli model fully supervised CheXNet pada 3 dari 8 patologi (hlm. 1400, 1403, Fig. 3, Tabel 4).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | Train: MIMIC-CXR (377.110 citra / 227.835 studi, proyeksi AP/PA); Val: CheXpert validation set (berlabel); Test eksternal: CheXpert test set (500 citra, 5 patologi utama) & subset beranotasi radiolog PadChest (39.053 citra, 57 temuan dengan n > 50) (hlm. 1400, 1404) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Tidak membagi seen/unseen secara eksplisit; seluruh patologi uji tidak pernah diberi label eksplisit saat training (tetapi istilah penyakit muncul dalam teks laporan MIMIC-CXR) (hlm. 1403–1404) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | ViT-B/32 (diinisialisasi dari bobot pre-trained OpenAI CLIP), resolusi 224 × 224 (zero-padded, normalisasi mean/std training set) (hlm. 1404–1405) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Text Transformer CLIP (63M parameter, 12 layer, width 512, 8 head, BPE vocab 49.408, max context length 77 token; 512 token lewat knowledge distillation untuk auxiliary tasks); teks training = bagian *impressions* laporan MIMIC-CXR; prompt uji = `<label>` vs `no <label>` (hlm. 1404–1405) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | Contrastive loss (CLIP): memaksimalkan cosine similarity pasangan citra–laporan valid dalam batch dan meminimalkan pasangan tidak cocok (SGD lr `0.0001`, momentum `0.9`, batch size 64, 4 epoch) (hlm. 1405) | BCE / ASL, hanya label seen |
| Pemilihan model | Hyperparameter sweep, checkpoint saving (tiap 1.000 batch), pemilihan top-10 checkpoint untuk ensembling, dan penentuan probability threshold (optimasi MCC) seluruhnya menggunakan **CheXpert validation set yang berlabel** (hlm. 1404–1405) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Mean AUC (5 patologi CheXpert) | Zero-shot ensemble (0% label), CheXpert test (n = 500) | `0.889` (Atelectasis `0.816`, Cardiomegaly `0.906`, Consolidation `0.892`, Oedema `0.897`, Pleural effusion `0.932`) | hlm. 1402, Tabel 1 |
| Mean MCC (CheXzero vs 3 radiolog) | Zero-shot ensemble, CheXpert test | `0.523 (0.486, 0.561)` vs `0.530 (0.499, 0.558)`; selisih `−0.005 (−0.043, 0.034)` | hlm. 1400, 1402, Tabel 1 |
| Mean F1 (CheXzero vs 3 radiolog) | Zero-shot ensemble, CheXpert test | `0.606 (0.571, 0.638)` vs `0.619 (0.585, 0.642)`; selisih `−0.009 (−0.038, 0.018)` | hlm. 1400, 1402, Tabel 1 |
| Mean AUC pembanding supervised (DAM / DenseNet-121) | 100% label, CheXpert test | `0.931` (selisih CheXzero `−0.042`) / `0.902` | hlm. 1401–1402, Tabel 2 |
| Mean AUC pembanding self-supervised | CheXpert test | GLoRIA (0%) `0.534`; ConVIRT-ResNet-50 (1% / 10% / 100%) `0.870 / 0.881 / 0.881`; ConVIRT-ViT (1% / 10% / 100%) `0.725 / 0.809 / 0.856`; MedAug (1%) `0.810`; MoCo-CXR (1% / 10% / 100%) `0.802 / 0.850 / 0.884` | hlm. 1402, Tabel 2 |
| AUC Pleural effusion | CheXpert test | CheXzero (0%) `0.932 (0.906, 0.955)` vs MoCo-CXR (0.1% / 1% / 10% / 100%) `0.813 / 0.885 / 0.920 / 0.953`, MedAug (1%) `0.906` | hlm. 1402, Tabel 3 |
| AUC PadChest (57 temuan, n > 50) | Zero-shot eksternal, PadChest (n = 39.053) | ≥ `0.900` pada 6 temuan; ≥ `0.700` pada 38/57 temuan (Pleural effusion `0.958`, Oedema `0.961`, Atelectasis `0.798`, Consolidation `0.871`, Cardiomegaly `0.898`) | hlm. 1400, 1403, Fig. 3 |
| AUC CheXzero (0%) vs CheXNet (100%) pada 8 patologi | Eksternal PadChest (n = 39.053) | Atelectasis `0.798` vs `0.794`, Cardiomegaly `0.898` vs `0.908`, Consolidation `0.871` vs `0.840`, Oedema `0.961` vs `0.939`, Lesion `0.651` vs `0.707`, Pneumonia `0.789` vs `0.806`, Pneumothorax `0.766` vs `0.873`, No finding `0.755` vs `0.871` | hlm. 1403, Tabel 4 |
| Dampak ensembling (single best vs top-10 ensemble) | 5 patologi CheXpert | AUC `0.878` → `0.889`; F1 `0.563` → `0.606`; MCC `0.473` → `0.523` | hlm. 1404, Tabel 5 |
| Auxiliary tasks (single model, full report 512 token) | Zero-shot (PadChest / CheXpert) | Sex prediction AUC `0.936 (0.910, 0.959)`; AP vs PA projection AUC `0.799 (0.7595, 0.835)` | hlm. 1400–1401 |
| Evaluasi di ChestX-ray14, GZSL seen/unseen split, P/R/F1@k, mAP | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **Skor probabilitas multi-label (positive–negative softmax)**: untuk tiap penyakit, dihitung logit dari prompt positif (`<label>`) dan prompt negatif (`no <label>`), lalu dilakukan softmax di antara kedua logit tersebut dan diambil probabilitas logit positif sebagai skor keberadaan penyakit (hlm. 1405). Untuk ensemble, probabilitas dari top-10 checkpoint dirata-ratakan setelah softmax (hlm. 1405).
- **AUROC**: dihitung per patologi dari probabilitas ensemble pada CheXpert test set (n = 500) dan PadChest (n = 39.053), lalu dirata-ratakan pada 5 patologi kompetisi untuk Mean AUC di CheXpert (hlm. 1402, 1405).
- **MCC & F1 (berbasis threshold)**: probabilitas diubah menjadi prediksi biner menggunakan **condition-specific probability threshold** yang dipilih dengan memaksimalkan MCC tiap patologi pada CheXpert validation set; threshold yang sama dipakai untuk menghitung MCC dan F1 di CheXpert test set (hlm. 1404–1405).
- **95% Confidence Interval (CI)**: non-parametric bootstrap dengan 1.000 resample berukuran n (with replacement), persentil ke-2,5 dan ke-97,5 ($\alpha = 0{,}05$) untuk AUROC, F1, MCC, serta selisih antara dua metode (hlm. 1405).

## Perbedaan protokol dengan proyek ini
- **Sumber supervisi (laporan radiologi vs label-only)**: CheXzero dilatih dengan 377.110 pasangan citra–laporan radiologi MIMIC-CXR, sedangkan proyek kita bekerja pada setting **label-only** di ChestX-ray14 yang tidak menyediakan laporan radiologi → **angka tidak sebanding langsung**; CheXzero menjadi acuan paradigma vision-language, bukan baseline langsung.
- **Definisi "unseen"**: di CheXzero, patologi disebut "unseen" karena tidak diberi label biner eksplisit, tetapi teks laporan training tetap menyebut patologi tersebut secara bebas (hlm. 1403–1404). Di proyek kita (inductive GZSL ketat), citra dan label 4 penyakit unseen tidak pernah muncul sama sekali saat training maupun validasi.
- **Dataset evaluasi & kelas**: CheXzero tidak dievaluasi pada ChestX-ray14, melainkan CheXpert (5 patologi utama, n = 500) dan PadChest (n = 39.053).
- **Pemilihan model & threshold memakai label target di validation**: hyperparameter, top-10 checkpoint ensemble, dan threshold MCC/F1 dituning pada CheXpert validation set yang berlabel untuk 5 patologi target (hlm. 1404–1405). Proyek kita tidak menggunakan label unseen saat validasi dan menghindari threshold untuk unseen (memakai P/R/F1@k).
- **Arsitektur & skala komputasi**: ViT-B/32 + Text Transformer pre-trained CLIP + ensemble 10 checkpoint (hlm. 1404–1405) vs model tunggal DenseNet-121 + PubMedBERT frozen di proyek kita.
- **Sisi teks saat inferensi**: CheXzero hanya memakai prompt singkat `<label>` vs `no <label>` tanpa menguji definisi ontologi atau deskripsi klinis panjang (T2/T3).

## Kelemahan / kejanggalan
- **Kontradiksi caption Fig. 2a vs teks Results & Tabel 1**: teks Results (hlm. 1400) dan Tabel 1 (hlm. 1402) menyatakan F1 CheXzero unggul signifikan pada **cardiomegaly** (`0.065; 95% CI 0.013, 0.115`) dan tidak berbeda signifikan pada **pleural effusion** (`−0.034; 95% CI −0.078, 0.008`), tetapi caption Fig. 2a (hlm. 1401) menulis kebalikannya (unggul signifikan pada pleural effusion, tidak signifikan pada cardiomegaly).
- **Kesalahan angka di Tabel 1 (hlm. 1402)**: kolom MCC `Radiologists (mean)` untuk `Pleural effusion` tertulis `0.548 (0.496, 0.606)`—identik persis dengan kolom `Atelectasis`—padahal MCC CheXzero adalah `0.628` dan selisihnya tercatat `−0.04 (−0.096, 0.013)` (seharusnya MCC radiolog ≈ `0.668`).
- **Kesalahan keterangan pada Tabel 4 & Tabel 5**:
  - Catatan kaki Tabel 4 (hlm. 1403) menulis *"Numbers within parentheses indicate 95% CI"*, padahal Tabel 4 tidak memuat 95% CI sama sekali; referensi `47` yang disematkan pada `CheXNet47` menunjuk studi kasus Radiopaedia (Gaillard, 2010) di daftar pustaka (hlm. 1406) akibat pergeseran nomor referensi (mis. MedAug juga dirujuk ke ref 46 yang adalah PadChest di Tabel 2).
  - Caption Tabel 5 (hlm. 1404) menyebut evaluasi dilakukan *"on the CheXpert validation dataset"*, padahal seluruh angka Ensemble model (`0.889`, `0.606`, `0.523`) dan Radiologists (`0.619`, `0.530`) identik persis dengan Tabel 1 yang merupakan **CheXpert test dataset**.
- **Ketergantungan pada validation set berlabel**: meski menekankan "0% labels", pemilihan hyperparameter, top-10 ensemble, dan threshold MCC/F1 tetap bergantung pada CheXpert validation set berlabel (diakui sebagai keterbatasan di hlm. 1404).
- **Sensitivitas terhadap terminologi laporan**: jika patologi jarang/tidak disebut atau memakai istilah berbeda dalam laporan training, kinerja zero-shot menurun (diakui di hlm. 1404).
- **Ketidakkonsistenan jumlah citra training**: bagian Methods (hlm. 1404) menyebut hanya memilih proyeksi AP/PA bila satu studi memiliki lebih dari satu citra, tetapi tidak melaporkan jumlah akhir citra setelah penyaringan dan tetap menyebut `377,110` citra untuk training (hlm. 1404, Reporting Summary PDF hlm. 10).

## Yang kita pakai atau tiru
- **Posisi literatur (latar belakang)**: dikutip di `docs/plan/00_overview.md` §2.4 sebagai contoh utama paradigma vision-language self-supervised yang kuat namun **membutuhkan pasangan citra–laporan radiologi** (MIMIC-CXR), sehingga menegaskan celah proyek kita pada setting **label-only** (ChestX-ray14 tanpa laporan).
- **Uji keandalan non-parametric bootstrap (1.000 resample, 95% CI untuk metrik dan selisih antar-metode)** (hlm. 1405): sejalan dengan protokol evaluasi kita di `docs/plan/04_evaluation.md` §9.3 (1.000 resample bootstrap 95% CI & paired bootstrap selisih T_x − T1).
- **Catatan terminologi & prompt**: pengamatan paper bahwa model sensitif terhadap variasi istilah klinis saat hanya memakai nama label singkat (hlm. 1404) memperkuat motivasi RQ1 kita untuk membandingkan nama label (T1) dengan definisi ontologi (T2) dan deskripsi radiologis LLM (T3).
