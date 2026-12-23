# E02_T1_asl_densenet121_s44

| Field | Isi |
|---|---|
| Eksperimen | E02 — DenseNet-121 · T1 · ASL · cosine · seed 44 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-12-23 |
| Commit | `5590099` (kode `common/` dan config) |
| Config | [YAML](../../../configs/fathur/E02_T1_asl_densenet121_s44.yaml) → [konfigurasi aktual](../../../results/E02_T1_asl_densenet121_s44/config.yaml) |
| Lingkungan | Laptop, RTX 4060 8 GB, PyTorch 2.14.1+cu130, AMP. Training 54.7 menit. Epoch terbaik 7, berhenti di 9. [Log](../../../results/E02_T1_asl_densenet121_s44/log.txt) |
| Checkpoint | `checkpoints/E02_T1_asl_densenet121_s44/best.pt` (lokal; belum diunggah ke Kaggle Dataset) |

## Tujuan
Mengukur variasi antar-seed dari config terpilih E02 (cosine, T1, ASL) sebagai pembanding semua varian fusion (ADR-04).

## Hasil utama (test, dari `metrics.json`)
CI 95% = bootstrap 1.000 resample per citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8347 | — |
| mAUROC_S | 0.7858 | [0.7803, 0.7912] |
| mAUROC_U | 0.6267 | [0.6173, 0.6369] |
| H | 0.6973 | [0.6908, 0.7040] |
| ZSL mAUROC_U | 0.5537 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2698 / 0.2647 | — |
| mAP | 0.2133 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5464 | 0.6872 | 0.6655 | 0.6079 |

## Pengamatan
- Selisih terhadap [E02 seed 42](../E02_T1_asl_densenet121_s42/result.md) pada test: mAUROC_S -0.0011, mAUROC_U +0.0055, H +0.0030.
- Per label unseen: Pneumonia +0.0031, Edema +0.0514, Emphysema -0.0012, Fibrosis -0.0311.
- mAUROC_S validasi mencapai puncak pada epoch 7; training berhenti pada epoch 9 (early stopping, patience 2).

## Masalah dan keterbatasan
mAUROC_S validasi melebihi test sebesar 0.0489 (di atas ambang perhatian 0,03; semua run terlatih tim, termasuk E08 supervised, juga memiliki selisih 0,04–0,08). Tidak ada baris error atau NaN di log.

## Variasi antar-seed E02
SD sampel (ddof = 1) dari nilai sebelum pembulatan. Seed yang tersedia: 42, 43, 44.

| Seed | mAUROC_S | mAUROC_U | H |
|---|---:|---:|---:|
| 42 | 0.7869 | 0.6212 | 0.6943 |
| 43 | 0.7771 | 0.6069 | 0.6815 |
| 44 | 0.7858 | 0.6267 | 0.6973 |
| **Rata-rata ± SD** | 0.7832 ± 0.0054 | 0.6183 ± 0.0103 | 0.6910 ± 0.0084 |
