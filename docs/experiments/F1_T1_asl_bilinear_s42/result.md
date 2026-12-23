# F1_T1_asl_bilinear_s42

| Field | Isi |
|---|---|
| Eksperimen | F1 — DenseNet-121 · T1 · ASL · low-rank bilinear · seed 42 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-12-23 |
| Commit | `5590099` (kode `common/` dan config) |
| Config | [YAML](../../../configs/fathur/F1_T1_asl_bilinear_s42.yaml) → [konfigurasi aktual](../../../results/F1_T1_asl_bilinear_s42/config.yaml) |
| Lingkungan | Kaggle T4, dua run paralel berbagi CPU, AMP. Training 114.5 menit. Epoch terbaik 7, berhenti di 9. [Log](../../../results/F1_T1_asl_bilinear_s42/log.txt) |
| Checkpoint | `checkpoints/F1_T1_asl_bilinear_s42/best.pt` (lokal; belum diunggah ke Kaggle Dataset) |

## Tujuan
Menguji apakah interaksi low-rank bilinear tanpa normalisasi kosinus mengubah hasil dibanding E02 (ADR-01). Hanya mekanisme fusion yang berbeda; teks, loss, backbone, dan hiperparameter sama.

## Hasil utama (test, dari `metrics.json`)
CI 95% = bootstrap 1.000 resample per citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8246 | — |
| mAUROC_S | 0.7772 | [0.7719, 0.7821] |
| mAUROC_U | 0.6004 | [0.5917, 0.6104] |
| H | 0.6775 | [0.6717, 0.6840] |
| ZSL mAUROC_U | 0.5638 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2757 / 0.2723 | — |
| mAP | 0.2059 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5252 | 0.6788 | 0.6246 | 0.5729 |

## Pengamatan
- Selisih terhadap [E02 seed 42](../E02_T1_asl_densenet121_s42/result.md) pada test: mAUROC_S -0.0097, mAUROC_U -0.0208, H -0.0168.
- Per label unseen: Pneumonia -0.0181, Edema +0.0431, Emphysema -0.0422, Fibrosis -0.0661.
- mAUROC_S validasi mencapai puncak pada epoch 7; training berhenti pada epoch 9 (early stopping, patience 2).

## Masalah dan keterbatasan
mAUROC_S validasi melebihi test sebesar 0.0474 (di atas ambang perhatian 0,03; semua run terlatih tim, termasuk E08 supervised, juga memiliki selisih 0,04–0,08). Tidak ada baris error atau NaN di log.

## Variasi antar-seed F1
SD sampel (ddof = 1) dari nilai sebelum pembulatan. Seed yang tersedia: 42.

| Seed | mAUROC_S | mAUROC_U | H |
|---|---:|---:|---:|
| 42 | 0.7772 | 0.6004 | 0.6775 |
