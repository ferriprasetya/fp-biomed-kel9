# R03 — Bab 4 Data dan Protokol Evaluasi, Bab 5 Hasil (draft)

Penulis: Muhammad Fathur Aziz · draft 8 Des 2026, diperbarui 9 Des (E02 + config terpilih) · status: **draft, belum direview (R05)**

Sumber angka: `results/data_stats.json`, `results/summary.csv` (A01), `results/A04_bootstrap/` (A04),
`results/A08_per_disease/` (A08), `docs/experiments/<run_id>/result.md`, `results/A06_gradcam/` (subbagian Grad-CAM
dari Seif, `docs/report/A06_gradcam_bab5.md`). Semua angka = test set resmi kecuali ditandai. Sitasi `[n]` = nomor di
`docs/plan/08_decisions_refs.md` §17. Nomor tabel/gambar menyesuaikan format akhir.

---

## 4. Data dan Protokol Evaluasi

### 4.1 Dataset

Kami memakai ChestX-ray14, rilis NIH yang diperbarui dari ChestX-ray8 [3]: 112.120 citra rontgen dada frontal dari 30.805 pasien dengan 14 label penyakit
(ditambah "No Finding"). Label diekstraksi otomatis dari laporan radiologi dengan NLP sehingga mengandung noise; ini
dicatat sebagai keterbatasan. Citra diambil dari mirror Kaggle yang sudah di-resize ke 224 × 224 (grayscale PNG,
CC0), sedangkan daftar split resmi diambil dari rilis asli NIH. Citra dinormalisasi dengan mean/std ImageNet;
augmentasi training berupa rotasi acak ±10° dan sedikit perubahan brightness/contrast, tanpa flip.

### 4.2 Pembagian penyakit seen dan unseen

Mengikuti Hayat dkk. [2], 4 dari 14 penyakit dijadikan unseen: **Pneumonia, Edema, Emphysema, dan Fibrosis**.
Sepuluh lainnya (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumothorax, Consolidation,
Pleural Thickening, Hernia) adalah seen. Dengan pembagian yang sama, hasil kami dapat diletakkan berdampingan dengan
angka Hayat dkk., walaupun protokol split berbeda (§4.7). "No Finding" bukan kelas: citra No Finding adalah vektor
label 14 nol.

### 4.3 Split dan aturan inductive ZSL

1. Split resmi NIH (`train_val_list.txt`, `test_list.txt`) dipakai apa adanya; split ini sudah terpisah per pasien.
2. Dari train_val, 10% **pasien** (bukan citra) diambil acak dengan seed 42 sebagai validation; sisanya train.
   Pemeriksaan otomatis memastikan tidak ada `Patient ID` di dua split.
3. **Inductive ZSL:** semua citra yang memiliki minimal satu label unseen dibuang dari train dan validation, sehingga
   model tidak pernah melihat citra, label, maupun skor penyakit unseen selama training dan pemilihan model. Test
   memakai seluruh citra test resmi dengan ke-14 label.

**Tabel 4.1.** Statistik split (`results/data_stats.json`).

| Split | Citra | Pasien | Citra dibuang (berlabel unseen) | No Finding |
|---|---|---|---|---|
| Train | 73.901 | 24.739 | 4.283 | 45.453 (61,5%) |
| Validation | 7.904 | 2.753 | 436 | 5.047 (63,9%) |
| Test | 25.596 | 2.797 | 0 | 9.912 (38,7%) |

**Tabel 4.2.** Jumlah citra positif per penyakit pada test (prevalensi dari 25.596 citra).

| Seen | Positif | Seen | Positif | Unseen | Positif |
|---|---|---|---|---|---|
| Atelectasis | 3.255 (12,7%) | Pneumothorax | 2.661 (10,4%) | Pneumonia | 477 (1,9%) |
| Cardiomegaly | 1.065 (4,2%) | Consolidation | 1.815 (7,1%) | Edema | 925 (3,6%) |
| Effusion | 4.648 (18,2%) | Pleural Thickening | 1.143 (4,5%) | Emphysema | 1.093 (4,3%) |
| Infiltration | 6.088 (23,8%) | Hernia | 86 (0,3%) | Fibrosis | 435 (1,7%) |
| Mass | 1.712 (6,7%) | | | | |
| Nodule | 1.615 (6,3%) | | | | |

Prevalensi penyakit unseen rendah (1,7–4,3%), sehingga AUROC lebih tepat daripada akurasi, dan metrik berbasis
presisi (mAP) cenderung kecil. Hernia (86 citra positif) adalah kelas seen paling langka; AUROC-nya paling tidak
stabil.

Dua pengecualian yang disengaja:
- **E08 (upper bound supervised)** dilatih pada `train_full`/`val_full` (78.184 / 8.340 citra, tanpa filter
  unseen) dengan 14 label. Run ini sengaja melihat unseen dan hanya berfungsi sebagai batas atas.
- **N01 (few-shot, §16 v1.7)** memakai k ∈ {1, 5, 10, 20, 50} citra positif per penyakit unseen yang diambil **hanya**
  dari 4.283 citra train yang dibuang filter unseen (pasien train saja), 20 episode per k. Backbone dan proyeksi
  E04 (config terpilih sementara saat N01 dijalankan, sebelum E02 selesai) tetap beku; N01 dilaporkan terpisah sebagai setting few-shot, bukan ZSL.

### 4.4 Pemilihan model

Satu-satunya kriteria pemilihan adalah **mAUROC seen pada validation** (val mAUROC_S). Kriteria ini dipakai untuk
early stopping (patience 2, maksimum 10 epoch), memilih checkpoint terbaik dalam satu run, dan memilih
**config terpilih** di antara E01–E06 (run yang hanya berbeda teks dan loss). Config terpilih adalah E02 (T1 + ASL,
val mAUROC_S 0,833; sebelum E02 selesai: E04, val 0,831). Test dievaluasi **sekali** dari checkpoint terpilih. Harmonic mean di validation tidak dipakai
karena memerlukan label unseen.

### 4.5 Metrik

| Metrik | Definisi | Peran |
|---|---|---|
| AUROC per penyakit | Area di bawah kurva ROC tiap penyakit pada test | Utama |
| mAUROC_S | Rata-rata AUROC 10 penyakit seen | Utama |
| mAUROC_U | Rata-rata AUROC 4 penyakit unseen | Metrik kunci RQ1 |
| H | Harmonic mean `2·S·U / (S + U)` | Utama untuk GZSL |
| zsl_mAUROC_U | AUROC 4 unseen bila kandidat hanya 4 unseen (softmax atas logit) | Sekunder |
| P/R/F1@k (k = 2, 3) | Presisi, recall, F1 dari k prediksi teratas per citra (14 penyakit), micro-average | Sekunder; tanpa threshold |
| mAP | Rata-rata average precision per penyakit | Sekunder; sensitif terhadap ketimpangan kelas |

Semua metrik dihitung dalam setting GZSL (skor 14 penyakit sekaligus), kecuali zsl_mAUROC_U. Threshold tidak dipakai
untuk penyakit unseen karena menentukannya memerlukan label unseen; P/R/F1@k menjadi pengganti metrik berbasis
keputusan.

### 4.6 Uji keandalan

- **Bootstrap 95% CI.** Citra test di-resample dengan pengembalian sebanyak 1.000 kali (seed 42); untuk setiap
  resample dihitung AUROC per penyakit, mAUROC_S, mAUROC_U, dan H. CI = persentil 2,5–97,5.
- **Paired bootstrap.** Dua run dibandingkan pada resample citra yang **sama** (indeks identik untuk semua run),
  sehingga variasi antar-citra yang dialami kedua model saling meniadakan. Kami melaporkan selisih Δ = a − b,
  CI 95% selisih, dan proporsi resample dengan Δ ≤ 0. Selisih disebut **signifikan** bila CI 95% tidak memuat 0.
  Uji ini lebih kuat daripada membandingkan apakah dua CI tunggal overlap.
- **Setiap perbandingan hanya mengubah satu variabel** (teks, loss, atau backbone), dengan seed 42 untuk semua run.
  Variasi antar-seed tidak diukur (E10–E11 dibatalkan, §16 v1.6), sehingga CI di sini hanya menangkap
  ketidakpastian sampel test, bukan ketidakpastian training. Ini dibahas di Keterbatasan (Bab 6).

### 4.7 Baseline dan pembanding

| Baseline | Cara | Fungsi |
|---|---|---|
| E09 acak | Skor acak uniform | Lower bound (AUROC ≈ 0,5) |
| E01 (T1) | Nama label | Baseline teks; pembanding utama T2/T3 |
| E08 supervised | DenseNet-121, 14 label, `train_full` | Upper bound |
| B1a/B1b Hayat dkk. [2] | Kode dan protokol paper: bobot rilis (B1a) dan training ulang (B1b) | Reproduksi literatur pada split acak paper |

| B2 Hayat dkk. [2] | Kode resmi pada split per pasien proyek, pemilihan val S; training tanpa No Finding | Pembanding pada test resmi penuh yang sama; komposisi training berbeda |

**Tabel 4.3.** Perbedaan protokol dengan literatur.

| Aspek | Soysal dkk. [1] | Hayat dkk. [2] | Proyek ini |
|---|---|---|---|
| Definisi unseen | Kombinasi label (semua penyakit tetap di training) | 4 penyakit | 4 penyakit (sama dengan Hayat) |
| Split | Acak per citra | Acak 70/10/20 | Resmi NIH per pasien + 10% pasien val |
| Pemilihan model | Di test | Ditulis: H di val (kode: AUROC seen di val) | val mAUROC_S saja |
| Test | — | 10.510 menurut paper; 10.505 di CSV kode resmi. Tidak menyertakan No Finding disimpulkan dari jumlah citra paper | Test resmi penuh termasuk No Finding (25.596) |
| Metrik | Precision (exact match / at least one) | AUROC S/U/H, P/R/F1@k | AUROC S/U/H + per penyakit, P/R/F1@k, mAP, bootstrap CI, paired bootstrap |

Karena split, test set, dan perlakuan No Finding berbeda, angka kami **tidak sebanding langsung** dengan angka paper
Hayat dkk.; B1a/B1b menjelaskan seberapa jauh angka paper dapat direproduksi pada protokol paper itu sendiri.

---

## 5. Hasil

Semua run memakai seed 42 dan dievaluasi sekali pada test resmi (25.596 citra). CI = bootstrap 95% (1.000
resample); Δ = paired bootstrap pada resample yang sama (§4.6).

### 5.1 Hasil utama zero-shot

**Tabel 5.1.** Hasil test seluruh run ZSL beserta lower dan upper bound (`results/summary.csv`,
`results/A04_bootstrap/ci_per_run.csv`).

| Run | Teks | Loss | Backbone | val S | mAUROC_S [CI] | mAUROC_U [CI] | H [CI] | ZSL U | mAP |
|---|---|---|---|---|---|---|---|---|---|
| E09 acak | — | — | — | 0,494 | 0,500 [0,493–0,507] | 0,487 [0,475–0,498] | 0,493 [0,486–0,500] | 0,488 | 0,076 |
| E01 | T1 | BCE | DenseNet-121 | 0,785 | 0,726 [0,719–0,733] | 0,563 [0,554–0,574] | 0,635 [0,627–0,642] | 0,518 | 0,194 |
| **E02 (terpilih)** | **T1** | **ASL** | **DenseNet-121** | **0,833** | **0,787 [0,782–0,792]** | **0,621 [0,612–0,632]** | **0,694 [0,688–0,701]** | 0,568 | 0,216 |
| E03 | T2 | BCE | DenseNet-121 | 0,770 | 0,700 [0,693–0,707] | 0,536 [0,526–0,547] | 0,607 [0,600–0,615] | 0,570 | 0,177 |
| E04 | T2 | ASL | DenseNet-121 | 0,831 | 0,780 [0,774–0,786] | 0,562 [0,552–0,573] | 0,653 [0,646–0,661] | **0,619** | **0,216** |
| E05 | T3 | BCE | DenseNet-121 | 0,748 | 0,670 [0,663–0,677] | 0,572 [0,562–0,582] | 0,617 [0,611–0,624] | 0,454 | 0,155 |
| E06 | T3 | ASL | DenseNet-121 | 0,793 | 0,731 [0,724–0,737] | 0,580 [0,571–0,591] | 0,647 [0,641–0,654] | 0,467 | 0,195 |
| E07 | T1 | BCE | ResNet50 | 0,789 | 0,732 [0,725–0,739] | 0,540 [0,530–0,550] | 0,621 [0,614–0,629] | 0,502 | 0,199 |
| E08 supervised | — (14 label) | BCE | DenseNet-121 | 0,840\* | 0,796 [0,790–0,801] | 0,814 [0,805–0,823] | 0,805 [0,800–0,810] | 0,751 | 0,261 |

\* E08 dihitung pada `val_full` (memuat unseen). Tebal = terbaik di antara run ZSL (mAP E02 0,2160 dan E04 0,2161
praktis sama).

Pengamatan utama:
- **Config terpilih adalah E02 (T1 + ASL).** Menurut aturan §10.4 (val mAUROC_S tertinggi di antara E01–E06), E02
  (0,8333) sedikit di atas E04 (0,8310). Selisih val hanya 0,002, tetapi di test E02 unggul dari E04 di ketiga
  metrik (§5.2). Catatan: N01 (§5.5) dan Grad-CAM (§5.6) dibangun di atas E04, yang menjadi config terpilih
  sementara sebelum E02 selesai (9 Des). Karena waktu tidak cukup, tim memutuskan N01 dan Grad-CAM
  tidak diulang di E02 (9 Des 2026); hasil keduanya dibaca sebagai hasil pada E04.
- **E02 terbaik di S, U, dan H sekaligus** di antara run ZSL (0,787 / 0,621 / 0,694).
- **Semua run ZSL menangkap sinyal unseen.** Batas bawah CI mAUROC_U setiap run (0,526–0,612) di atas 0,5. Config
  terpilih unggul dari acak dengan ΔU +0,135 [0,120 s.d. 0,149] dan ΔH +0,201 [0,192 s.d. 0,210].
- **ZSL masih jauh dari supervised.** Dibanding E08, E02 tertinggal ΔU −0,193 [−0,204 s.d. −0,181] dan ΔH −0,110 [−0,117 s.d. −0,103], sedangkan di
  seen selisihnya hanya ΔS −0,009 [−0,013 s.d. −0,004].
- **Gap val–test mAUROC_S 0,05–0,08** muncul di semua run ZSL (E01 0,059, E02 0,046, E03 0,070, E04 0,051,
  E05 0,078, E06 0,062, E07 0,057) dan juga pada E08 supervised (0,044), sehingga lebih mungkin mencerminkan
  perbedaan distribusi split resmi (test 38,7% No Finding vs val 63,9%) daripada overfitting satu run.

### 5.2 Paired bootstrap untuk setiap pertanyaan penelitian (A04)

**Tabel 5.2.** Selisih antarpasangan yang hanya berbeda satu variabel (Δ = a − b, CI 95%,
`results/A04_bootstrap/paired_bootstrap.csv`; Gambar 5.3 = `results/A04_bootstrap/paired_forest.png`). Tebal = CI
tidak memuat 0.

| RQ | a − b | Variabel | ΔS | ΔU | ΔH |
|---|---|---|---|---|---|
| RQ1 | E03 − E01 | T2 vs T1 (BCE) | **−0,026** [−0,031, −0,022] | **−0,027** [−0,036, −0,018] | **−0,027** [−0,033, −0,021] |
| RQ1 | E05 − E01 | T3 vs T1 (BCE) | **−0,056** [−0,060, −0,052] | **+0,009** [0,000, 0,016] | **−0,017** [−0,023, −0,012] |
| RQ1 | E05 − E03 | T3 vs T2 (BCE) | **−0,030** [−0,035, −0,025] | **+0,036** [0,027, 0,044] | **+0,010** [0,004, 0,016] |
| RQ1 | E04 − E02 | T2 vs T1 (ASL) | **−0,007** [−0,011, −0,003] | **−0,059** [−0,070, −0,049] | **−0,041** [−0,048, −0,034] |
| RQ1 | E06 − E02 | T3 vs T1 (ASL) | **−0,056** [−0,062, −0,050] | **−0,041** [−0,052, −0,029] | **−0,047** [−0,055, −0,040] |
| RQ1 | E06 − E04 | T3 vs T2 (ASL) | **−0,049** [−0,055, −0,042] | **+0,019** [0,007, 0,030] | −0,006 [−0,014, 0,002] |
| RQ2 | E02 − E01 | ASL vs BCE (T1) | **+0,061** [0,054, 0,067] | **+0,058** [0,049, 0,066] | **+0,060** [0,054, 0,066] |
| RQ2 | E04 − E03 | ASL vs BCE (T2) | **+0,080** [0,073, 0,087] | **+0,025** [0,018, 0,033] | **+0,046** [0,040, 0,051] |
| RQ2 | E06 − E05 | ASL vs BCE (T3) | **+0,061** [0,056, 0,065] | **+0,009** [0,001, 0,016] | **+0,030** [0,025, 0,035] |
| RQ3 | E01 − E07 | DenseNet-121 vs ResNet50 (T1, BCE) | **−0,006** [−0,010, −0,001] | **+0,023** [0,017, 0,030] | **+0,013** [0,008, 0,018] |
| RQ4 | E02 − E08 | config terpilih vs supervised | **−0,009** [−0,013, −0,004] | **−0,193** [−0,204, −0,181] | **−0,110** [−0,117, −0,103] |

Interpretasi per pertanyaan:
- **RQ1 (sumber teks): teks klinis yang lebih kaya tidak lebih baik dari nama label.** Pada loss terbaik (ASL),
  nama label (T1) mengungguli definisi ontologi (T2) dan deskripsi LLM (T3) di ketiga metrik; urutan U menjadi
  T1 > T3 > T2. Pada BCE urutan U adalah T3 > T1 > T2, tetapi keunggulan T3 atas T1 tipis (+0,009, batas bawah CI
  hampir 0) dan dibayar dengan penurunan S (−0,056) sehingga H T3 tetap lebih rendah. Teks yang lebih panjang
  **menurunkan S di semua pasangan** (−0,007 sampai −0,056). H1 dan H2 tidak didukung secara keseluruhan.
- **RQ2 (loss): ASL lebih baik dari BCE untuk ketiga sumber teks** (H3 didukung). Efek di seen konsisten
  (ΔS +0,061 sampai +0,080), sedangkan efek di unseen bergantung pada teks: besar pada T1 (+0,058), sedang pada T2
  (+0,025), kecil pada T3 (+0,009). Interaksi teks × loss ini membuat kesimpulan RQ1 bergantung pada loss yang dipakai.
- **RQ3 (backbone): DenseNet-121 lebih baik di U (+0,023) dan H (+0,013)**, sedangkan ResNet50 sedikit lebih baik di
  seen (−0,006). Arah ini mendukung H4 untuk tujuan GZSL (diuji pada T1 + BCE saja).
- **RQ4 (upper bound): jarak ke supervised besar dan hampir seluruhnya di unseen.** H5 didukung.

### 5.3 Kinerja per penyakit (A08)

**Gambar 5.1** (`results/A08_per_disease/unseen_auroc_ci.png`) menunjukkan AUROC tiap penyakit unseen dengan CI 95%;
**Gambar 5.2** (`results/A08_per_disease/auroc_heatmap.png`) menunjukkan AUROC ke-14 penyakit untuk semua run.

**Tabel 5.3.** AUROC per penyakit unseen (test; `results/A08_per_disease/auroc_per_label_wide.csv`).

| Run | Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|---|
| E09 acak | 0,466 | 0,497 | 0,496 | 0,488 |
| E07 T1·BCE·ResNet50 | 0,515 | **0,694** | 0,487 | 0,465 |
| E01 T1·BCE | 0,516 | 0,670 | 0,556 | 0,510 |
| **E02 T1·ASL (terpilih)** | 0,543 | 0,636 | 0,667 | **0,639** |
| E03 T2·BCE | 0,540 | 0,541 | 0,568 | 0,496 |
| E04 T2·ASL | 0,525 | 0,485 | **0,689** | 0,549 |
| E05 T3·BCE | **0,659** | 0,644 | 0,516 | 0,468 |
| E06 T3·ASL | 0,657 | 0,664 | 0,621 | 0,380 |
| E08 supervised | 0,709 | 0,841 | 0,892 | 0,813 |

Tebal = terbaik di antara run ZSL.

- **Setiap sumber teks unggul di penyakit yang berbeda.** T1 terbaik di Edema (0,670–0,694 dengan BCE) dan
  Fibrosis (0,639 dengan ASL), T2 + ASL di Emphysema (0,689), T3 di Pneumonia (0,657–0,659). Mengganti sumber teks
  menggeser profil per penyakit secara besar dan signifikan: misalnya E06 − E02 memberi Pneumonia +0,114
  [0,090, 0,138] tetapi Fibrosis −0,259 [−0,294, −0,227] (`paired_unseen_per_label.csv`). Rata-rata mAUROC_U
  menyembunyikan pertukaran ini.
- **E02 adalah satu-satunya run ZSL dengan keempat AUROC unseen di atas 0,54.** Keunggulannya bukan dari satu
  penyakit, melainkan dari profil yang paling seimbang: dibanding E01, ASL menaikkan Emphysema +0,111 [0,095, 0,126]
  dan Fibrosis +0,129 [0,103, 0,153], sementara Edema turun −0,035 [−0,044, −0,025].
- **Fibrosis paling sulit** untuk run lain: di bawah 0,55 di semua run ZSL kecuali E02.
- **Beberapa AUROC unseen berada di bawah acak dengan CI yang seluruhnya di bawah 0,5**: E04 Edema 0,485
  [0,470–0,500], dan Fibrosis pada E05 0,468 [0,445–0,492], E06 0,380 [0,356–0,403], serta E07 0,465
  [0,437–0,491]. Skor kelas tersebut terbalik: model memberi skor lebih tinggi pada citra negatif, konsisten dengan
  embedding teks kelas yang terlalu dekat dengan kelas seen lain (Bab 6).
- **Seen relatif stabil antar-config** (Effusion 0,81–0,82), kecuali **Hernia** (86 citra positif): di bawah 0,5
  pada semua run BCE ZSL (0,39–0,46) dan E06, tetapi 0,80–0,86 pada E02 dan E04.
- **Prediksi ZSL murni** (kandidat hanya 4 unseen, kolom ZSL U di Tabel 5.1) memperlihatkan masalah yang sama: T3 di
  bawah acak (0,454 dan 0,467) walaupun AUROC GZSL-nya tinggi. Di antara empat kelas unseen, T3 cenderung menukar
  urutan penyakit.

### 5.4 Dibanding literatur

**Tabel 5.4.** Posisi terhadap Hayat dkk. [2]. B1a/B1b memakai split acak dan test tanpa No Finding (protokol paper),
sehingga hanya sebanding satu sama lain; baris "kita" memakai protokol §4.

| Metode | Protokol | S | U | H |
|---|---|---|---|---|
| Hayat dkk. (paper) | split acak, test tanpa No Finding | 0,79 | 0,66 | 0,72 |
| B1a: bobot rilis Hayat, dievaluasi ulang | protokol paper | 0,783 | 0,643 | 0,706 |
| B1b: kode Hayat dilatih ulang (seed 1002) | protokol paper | 0,789 | 0,619 | 0,694 |
| E02 config terpilih (kita) | split resmi per pasien, test penuh, pemilihan val S | 0,787 | 0,621 | 0,694 |
| B2: kode Hayat pada split pasien proyek | test resmi penuh, pemilihan val S; training tanpa No Finding | 0,760 | 0,621 | 0,683 |

Kedekatan angka E02 dan B1b hanya bersifat deskriptif karena test dan protokol berbeda. E02 memakai
PubMedBERT, sedangkan B1b memakai BioBERT; keduanya menggunakan nama label tetapi encoder berbeda.
B2 memberikan pembanding yang lebih sesuai pada test penuh yang sama (25.596 citra): U hampir sama dengan
E02 (0,6208 vs 0,6212), sedangkan S dan H lebih rendah. Training B2 tetap menyaring No Finding dan
scheduler memakai subset validation dengan temuan, sehingga protokol training belum identik. Belum tersedia
paired bootstrap B2; kedekatan ini tidak membuktikan kesetaraan metode.

### 5.5 Few-shot sebagai pembanding (N01, RQ5)

Setting ini **bukan ZSL**: k citra berlabel per penyakit unseen diambil dari pasien train, sedangkan backbone dan
proyeksi **E04** tetap beku (§4.3; N01 dijalankan sebelum E02 selesai). S identik dengan E04 (0,780).

**Tabel 5.5.** mAUROC_U rata-rata 20 episode per k (E04 = k 0, 0,562; E02 = 0,621; E08 = 0,814).

| Varian | k = 1 | k = 5 | k = 10 | k = 20 | k = 50 |
|---|---|---|---|---|---|
| N01a prototipe | 0,575 | 0,618 | 0,614 | 0,621 | 0,630 |
| N01c fusi teks + prototipe (λ 0,5) | 0,581 | 0,629 | 0,627 | 0,636 | 0,646 |
| N01b head linear | **0,615** | **0,693** | **0,718** | **0,736** | **0,750** |

- **Head linear melampaui ZSL terbaik mulai k = 5**: N01b k = 1 (0,615) masih setara E02 (0,621), tetapi k = 5
  (0,693) sudah jauh di atasnya. Pada k = 10 (episode median), N01b − E04 ΔU +0,159 [0,145, 0,172] dan ΔH +0,096
  [0,087, 0,104].
- **Prototipe hampir tidak melampaui ZSL terbaik**: N01a dan N01c berkisar 0,575–0,646 di semua k, di bawah atau
  hanya sedikit di atas E02 (0,621).
- **Teks tetap menambah informasi pada prototipe**: N01c − N01a ΔU +0,011 [0,005, 0,017] pada k = 10, dengan
  keunggulan di semua k. Namun fusi tidak mendekati head linear.
- Pada k = 50, N01b menutup sekitar 75% celah U antara E04 dan E08 tanpa melatih ulang backbone.

### 5.6 Visualisasi Grad-CAM pada penyakit unseen

Untuk melihat bagian citra yang mendasari skor penyakit unseen, kami menghitung Grad-CAM [17] pada blok
fitur terakhir DenseNet-121 dengan target logit ZSL kelas unseen (cos(v, T_c)/τ + b). Dua model dibandingkan: E01
(T1, BCE) dan E04 (T2, ASL), config terpilih sementara saat A06 dijalankan; config terpilih akhir E02 (T1, ASL)
belum dianalisis dengan Grad-CAM. Dari split test diambil 25 citra positif per penyakit unseen (acak,
seed 42, citra sama untuk kedua model). Untuk setiap citra kami menghitung peta keempat kelas unseen, lalu mencatat
(i) kelas unseen dengan softmax tertinggi dan (ii) rata-rata korelasi Pearson antar-pasangan keempat peta, yang
mengukur apakah model melihat area berbeda untuk penyakit berbeda (nilai 1 = peta identik).

**Tabel 5.6.** Prediksi unseen teratas dan kespesifikan Grad-CAM (25 citra positif per penyakit; acak = 0,25).

| Model | Top-1 unseen benar | Pneumonia | Edema | Emphysema | Fibrosis | Korelasi antar-CAM |
|---|---|---|---|---|---|---|
| E01 (T1, BCE) | 0,27 | 0,00 | 0,96 | 0,04 | 0,08 | 0,76 |
| E04 (T2, ASL) | 0,35 | 0,80 | 0,00 | 0,00 | 0,60 | 0,85 |

Kedua model menunjukkan keterbatasan dalam membedakan penyakit unseen per citra. E01 memilih Edema pada 80 dari 100 citra, sedangkan E04
memilih Pneumonia (56) atau Fibrosis (35) dan tidak pernah memilih Emphysema; akurasi top-1 hanya 0,27 dan 0,35,
sedikit di atas tebakan acak 0,25. Kelas yang "disukai" berpindah ketika sumber teks berganti, yang konsisten dengan kemungkinan pengaruh geometri embedding teks; pergantian loss juga membatasi atribusi kausal. Peta Grad-CAM keempat kelas pada citra yang
sama juga sangat mirip (korelasi 0,76 untuk E01 dan 0,85 untuk E04; Gambar 5.1): peta kelas yang berbeda sering menyorot area serupa. Ini belum membuktikan penyebab prediksi atau kebenaran lokasi lesi. E04 lebih seragam, sejalan
dengan kemiripan antarkelas embedding T2 yang lebih tinggi (cosine rata-rata 0,98 vs 0,95 untuk T1).

Secara kualitatif, area yang disorot umumnya parenkim paru dengan opasitas di zona tengah–bawah, yang cocok untuk
Pneumonia (mirip temuan seen Consolidation/Infiltration) tetapi tidak untuk Emphysema. Pada beberapa citra peta jatuh
di luar paru, misalnya pada sudut citra atau marker teks ("PORTABLE", "AP"), indikasi shortcut yang lazim pada
ChestX-ray14. Sinyal Emphysema pada E04 (AUROC 0,689, tertinggi di antara unseen) tetap muncul pada ranking
antar-citra, meskipun Emphysema tidak pernah menjadi prediksi teratas di dalam satu citra.

**Gambar 5.1.** Grad-CAM E01 (baris atas) dan E04 (baris bawah) untuk citra positif Pneumonia; kolom = target
kelas unseen, tanda * = label benar. File: `results/A06_gradcam/compare_Pneumonia.png` (juga tersedia untuk Edema,
Emphysema, Fibrosis).

Keterbatasan: 25 citra per penyakit, satu seed, dan tanpa anotasi lokasi oleh radiolog (BBox NIH hanya mencakup
Pneumonia di antara penyakit unseen), sehingga kesimpulan lokasi bersifat kualitatif.

Sampel bersifat multi-label; top-1 terhadap kelas sasaran bukan evaluasi diagnosis lengkap.

![Grad-CAM E01 dan E04 untuk Pneumonia](../../results/A06_gradcam/compare_Pneumonia.png)

### 5.7 Ringkasan status hipotesis

| Hipotesis | Bukti utama | Status |
|---|---|---|
| H1: T3 > T1 pada AUROC unseen | BCE: E05 − E01 ΔU +0,009 [0,000, 0,016]; ASL: E06 − E02 ΔU −0,041 [−0,052, −0,029] | Tidak didukung (hanya tipis pada BCE, terbalik pada ASL) |
| H2: T2 > T1 pada AUROC unseen | BCE: E03 − E01 ΔU −0,027; ASL: E04 − E02 ΔU −0,059 | Tidak didukung (arah sebaliknya pada kedua loss) |
| H3: ASL ≥ BCE | ΔH +0,060 (T1), +0,046 (T2), +0,030 (T3); semua ΔS dan ΔU > 0 | Didukung untuk ketiga teks |
| H4: DenseNet-121 ≥ ResNet50 | E01 − E07 ΔU +0,023, ΔH +0,013; ΔS −0,006 | Didukung untuk U dan H |
| H5: ZSL terbaik < supervised | E02 − E08 ΔU −0,193 | Didukung |
