# F1_T1_asl_bilinear_s43

| Field | Isi |
|---|---|
| Eksperimen | F1 — DenseNet-121 · T1 · ASL · low-rank bilinear · seed 43 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-12-23 |
| Commit | `5590099` (kode `common/` dan config) |
| Config | [YAML](../../../configs/fathur/F1_T1_asl_bilinear_s43.yaml) → [konfigurasi aktual](../../../results/F1_T1_asl_bilinear_s43/config.yaml) |
| Lingkungan | Kaggle T4, dua run paralel berbagi CPU, AMP. Training 98.3 menit. Epoch terbaik 7, berhenti di 9. [Log](../../../results/F1_T1_asl_bilinear_s43/log.txt) |
| Checkpoint | `checkpoints/F1_T1_asl_bilinear_s43/best.pt` (lokal; belum diunggah ke Kaggle Dataset) |

## Tujuan
Menguji apakah interaksi low-rank bilinear tanpa normalisasi kosinus mengubah hasil dibanding E02 (ADR-01). Hanya mekanisme fusion yang berbeda; teks, loss, backbone, dan hiperparameter sama.

## Hasil utama (test, dari `metrics.json`)
CI 95% = bootstrap 1.000 resample per citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8245 | — |
| mAUROC_S | 0.7754 | [0.7698, 0.7809] |
| mAUROC_U | 0.5996 | [0.5905, 0.6098] |
| H | 0.6762 | [0.6700, 0.6830] |
| ZSL mAUROC_U | 0.5665 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2747 / 0.2737 | — |
| mAP | 0.2025 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5006 | 0.6669 | 0.6554 | 0.5754 |

## Pengamatan
- Selisih terhadap [E02 seed 43](../E02_T1_asl_densenet121_s43/result.md) pada test: mAUROC_S -0.0017, mAUROC_U -0.0073, H -0.0053.
- Per label unseen: Pneumonia -0.0354, Edema +0.0052, Emphysema +0.0204, Fibrosis -0.0194.
- mAUROC_S validasi mencapai puncak pada epoch 7; training berhenti pada epoch 9 (early stopping, patience 2).

## Masalah dan keterbatasan
mAUROC_S validasi melebihi test sebesar 0.0491 (di atas ambang perhatian 0,03; semua run terlatih tim, termasuk E08 supervised, juga memiliki selisih 0,04–0,08). Tidak ada baris error atau NaN di log.

## Variasi antar-seed F1
SD sampel (ddof = 1) dari nilai sebelum pembulatan. Seed yang tersedia: 42, 43.

| Seed | mAUROC_S | mAUROC_U | H |
|---|---:|---:|---:|
| 42 | 0.7772 | 0.6004 | 0.6775 |
| 43 | 0.7754 | 0.5996 | 0.6762 |

## Ulangan di mesin lain
Seed 43 juga dilatih di RTX 4060 lokal dan selesai 10 menit setelah versi Kaggle ini: S 0.7762, U 0.6101, H 0.6832. Yang dipakai adalah run yang selesai lebih dulu, sesuai aturan yang ditetapkan sebelumnya. Rincian di [A11](../../../results/A11_ulangan/README.md).
