# Rencana Final Project Komputasi Biomedik — Kelompok 9

**Judul kerja:** Zero-Shot Learning Multi-Label pada ChestX-ray14 dengan Representasi Semantik dari Teks Klinis

**Anggota:** Seifeldein Akbar · Ferri Adi Prasetya · Muhammad Fathur Aziz · Mohammad Akmal Fayyazi

**Versi dokumen:** 1.2 (21 November 2026) — seluruh fondasi dan persiapan dikerjakan Ferri; anggota lain menjalankan eksperimen


## 1. Ringkasan

Proyek ini mengembangkan dan menguji model **Generalized Zero-Shot Learning (GZSL) multi-label** untuk rontgen dada pada dataset ChestX-ray14. Model dilatih hanya pada 10 penyakit (seen), lalu diuji kemampuannya mengenali 4 penyakit yang tidak pernah muncul di training (unseen), menggunakan **representasi semantik dari teks klinis**.

Variabel utama yang diuji adalah **sumber teks yang mendeskripsikan setiap penyakit**:

| Kode | Sumber teks |
|---|---|
| **T1** | Nama label saja (baseline) |
| **T2** | Definisi dari ontologi klinis (Disease Ontology / RadLex) |
| **T3** | Deskripsi temuan radiologis yang dibangkitkan LLM, divalidasi terhadap ontologi |

Proyek ini sekaligus memperbaiki kelemahan protokol pada paper acuan (Soysal dkk., 2023): definisi *unseen* yang hanya berupa kombinasi label, split acak tanpa pemisahan pasien, pemilihan model di test set, tidak adanya baseline, dan metrik tunggal.

---

## 2. Latar Belakang dan Posisi terhadap Paper Acuan

### 2.1 Masalah

- Model supervised hanya bisa mengenali kelas yang ada di data latih. Menambah kelas baru membutuhkan data berlabel dalam jumlah besar.
- Pelabelan citra medis mahal, harus disupervisi radiolog, dan rentan subjektivitas.
- ZSL menawarkan jalan keluar: kelas dikenali lewat deskripsi semantiknya, bukan lewat contoh citra.

### 2.2 Paper acuan: Soysal dkk. (IEEE Access, 2023)

Pendekatan: ResNet50 memprediksi 1.258 atribut biner dari DBpedia, lalu kelas dipilih dengan jarak terkecil (Euclidean/Cosine/Hamming). Hasil: 23,25% (*one-to-one*) dan 29,59% (*at least one*).

### 2.3 Kelemahan paper acuan dan cara proyek ini menjawabnya

| Kelemahan paper acuan | Jawaban di proyek ini |
|---|---|
| *Unseen* = kombinasi label (836 kelas); ke-14 penyakit tetap muncul di training | *Unseen* di level **penyakit**: 4 penyakit tidak pernah muncul di training |
| Split acak per citra, tanpa pemisahan pasien | **Split resmi NIH per pasien** + validation set per pasien |
| Pemilihan skenario dan epoch terbaik di test set | Pemilihan model **hanya di validation set** |
| Tidak ada baseline | Baseline acak, T1 (nama label), dan model supervised sebagai upper bound |
| Hanya "precision" (setara top-1 accuracy) | AUROC per penyakit, mean seen/unseen, harmonic mean, P/R/F1@k, bootstrap CI |
| Atribut DBpedia biner, banyak yang tidak visual, tidak dipublikasikan | Embedding padat dari teks klinis; **semua teks dan prompt disimpan di repo** |
| Hiperparameter tidak konsisten (LR/dropout) dan tidak bisa direproduksi | Semua konfigurasi disimpan per run; seed tetap; kode publik di repo tim |

### 2.4 Posisi terhadap literatur terkini

- **Hayat dkk. (MLHC 2021)** — CXR-ML-GZSL: GZSL multi-label pada ChestX-ray14 dengan BioBERT, DenseNet-121, 10 seen / 4 unseen. Hasil di test set: AUROC seen 0,79, unseen 0,66, harmonic mean 0,72. **Protokol seen/unseen kita mengikuti paper ini.**
- **CheXzero (2022), KAD (2023), Xplainer (2023)** — model vision-language yang dilatih dengan pasangan citra–laporan (MIMIC-CXR). Kinerjanya kuat, tetapi **membutuhkan laporan radiologi**, yang tidak tersedia di ChestX-ray14.
- **Celah yang diisi proyek ini:** perbandingan terkontrol sumber semantik kelas (nama label vs ontologi vs deskripsi LLM) pada setting **label-only** (citra berlabel + pengetahuan eksternal, tanpa laporan), dengan protokol evaluasi yang bersih.

Proyek ini **tidak mengklaim** model baru atau state-of-the-art.

---

## 3. Pertanyaan Penelitian dan Hipotesis

### 3.1 Pertanyaan utama

> **RQ1.** Apakah representasi semantik kelas dari teks klinis (T2, T3) menghasilkan kinerja zero-shot yang lebih baik pada penyakit unseen dibandingkan embedding nama label saja (T1)?

### 3.2 Pertanyaan sekunder

> **RQ2.** Apakah Asymmetric Loss (ASL) lebih baik dari Binary Cross-Entropy (BCE) pada setting ini?
>
> **RQ3.** Seberapa besar pengaruh backbone (DenseNet-121 vs ResNet50)?
>
> **RQ4.** Seberapa jauh kinerja zero-shot dari upper bound supervised?

### 3.3 Hipotesis

| Kode | Hipotesis |
|---|---|
| H1 | AUROC unseen T3 > T1 |
| H2 | AUROC unseen T2 > T1 |
| H3 | ASL ≥ BCE pada AUROC seen dan unseen |
| H4 | DenseNet-121 ≥ ResNet50 |
| H5 | Model zero-shot terbaik tetap di bawah supervised penuh pada penyakit unseen |

Semua hipotesis boleh ditolak. Hasil negatif tetap dilaporkan dan dianalisis.

---

## 4. Tujuan Akhir dan Kriteria Keberhasilan

### 4.1 Tujuan akhir (deliverable)

1. Pipeline GZSL multi-label yang bisa dijalankan ulang dari awal sampai angka akhir.
2. Tabel perbandingan T1/T2/T3 × BCE/ASL dengan metrik lengkap dan interval kepercayaan.
3. Analisis kualitatif (Grad-CAM) dan analisis kesalahan pada penyakit unseen.
4. Laporan, slide, dan demo.
5. Repo berisi kode, konfigurasi, teks kelas, prompt LLM, dan hasil per run.

### 4.2 Kriteria keberhasilan terukur

| Tingkat | Kriteria | Cara mengukur |
|---|---|---|
| **Minimum (wajib)** | Model terbaik punya mean AUROC unseen di atas acak | Batas bawah 95% CI bootstrap > 0,50 |
| **Minimum (wajib)** | Seluruh 6 run inti selesai dengan protokol yang sama | Tabel hasil lengkap |
| **Target** | Minimal satu varian teks klinis (T2/T3) mengungguli T1 pada mean AUROC unseen | Paired bootstrap: 95% CI selisih (T_x − T1) tidak memuat 0 |
| **Target** | Mean AUROC seen model zero-shot terbaik ≥ 0,75 | Test set |
| **Acuan (tidak wajib)** | Mendekati angka Hayat dkk. (unseen 0,66; H 0,72) | Hanya sebagai kisaran, karena split berbeda |

> **Catatan perbandingan:** angka Hayat dkk. memakai split acak 70/10/20 dan pemilihan model berdasarkan harmonic mean di validation set (yang memakai label unseen). Protokol kita lebih ketat (split per pasien, pemilihan model hanya berdasarkan seen), sehingga angka tidak sebanding langsung.

---

