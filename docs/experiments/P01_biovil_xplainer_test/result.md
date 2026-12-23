# P01_biovil_xplainer_test

| Field | Isi |
|---|---|
| Eksperimen | P01 — BioViL · adaptasi Xplainer dengan observasi T3 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-22 |
| Commit | Tidak tercatat di output Kaggle |
| Config | [Konfigurasi aktual](../../../results/P01_biovil_xplainer_test/config.yaml) |
| Implementasi | [Skrip P01](../../../scripts/p01_biovil.py) · [Notebook P01](../../../notebooks/fayyazi/p01-biomed.ipynb) |
| Lingkungan | Kaggle, CUDA, batch 32. Inferensi 26.20 menit. [Log](../../../results/P01_biovil_xplainer_test/log.txt) |
| Checkpoint | [Bobot model](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized/tree/d233f2f4e145bba80c80c60af67349873b81c623) |

## Tujuan
Mengukur transfer zero-shot BioViL yang telah dilatih pada MIMIC-CXR ke 25.596 citra NIH ChestX-ray14 sesuai [ADR-03](../../plan/11_adr_revisi_pasca_demo.md). Seluruh 14 kelas dievaluasi tanpa pelatihan di NIH. Pengelompokan 10 kelas *seen* dan 4 *unseen* mengikuti pembagian tim untuk memudahkan perbandingan.

## Metode dan pembanding
- Model memakai encoder citra ResNet-50 BioViL dan encoder teks CXR-BERT specialized v1.1. Citra dari dataset 224 × 224 diubah ukurannya menjadi 512 × 512 lalu dipotong di tengah menjadi 480 × 480.
- Untuk setiap observasi dari [T3](../../../texts/T3/validated.json), skrip menambahkan nama penyakit dari [T1](../../../texts/T1/labels.json) dan membuat dua prompt, positif dan negatif. Totalnya 63 [pasangan prompt](../../../results/P01_biovil_xplainer_test/prompts.json).
- Softmax atas dua kemiripan kosinus memberi probabilitas positif setiap observasi. Skor penyakit adalah rata-rata geometrik probabilitas tersebut. Urutan citra mengikuti [split test](../../../splits/test.csv).
- Tidak ada tahap validasi, pemilihan model, atau checkpoint baru. Seed 42 hanya dipakai untuk bootstrap.

## Hasil utama
Nilai dari [metrics.json](../../../results/P01_biovil_xplainer_test/metrics.json). Interval kepercayaan 95% dihitung dengan 1.000 pengulangan bootstrap per citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| mAUROC_S | 0.6422 | [0.6357, 0.6485] |
| mAUROC_U | 0.6337 | [0.6245, 0.6440] |
| H | 0.6379 | [0.6322, 0.6439] |
| ZSL mAUROC_U | 0.5387 | — |
| GZSL@k2 F1 / @k3 F1 | 0.1200 / 0.1466 | — |
| mAP | 0.1208 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.6705 | 0.8048 | 0.5916 | 0.4679 |

## Pengamatan
- Pada kelompok *unseen*, AUROC tertinggi terdapat pada Edema (0.8048) dan terendah pada Fibrosis (0.4679). Nilai Fibrosis berada di bawah 0.5.
- Dibanding rata-rata tiga seed F2, mAUROC_U P01 lebih tinggi 0.0400, sedangkan mAUROC_S lebih rendah 0.1368 dan H lebih rendah 0.0359.

## Masalah dan keterbatasan
Waktu inferensi 26.20 menit melampaui estimasi awal 15 menit. Penyesuaian resolusi tidak memulihkan detail yang hilang pada citra 224 × 224. Penggunaan observasi T3 tim dan format prompt ini membatasi perbandingan langsung dengan [Xplainer asli](../../papers/pellegrini2023_xplainer.md).

## Catatan untuk laporan
Laporkan P01 sebagai **VLP Zero-Shot Transfer (MIMIC-CXR pretrained)**. Selisih antara mAUROC_S dan mAUROC_U hanya 0.0085, tetapi AUROC tiap penyakit bervariasi. Perbedaan sumber data pralatih, arsitektur, dan supervisi membatasi penafsiran selisih P01–F2 sebagai efek fusion.
