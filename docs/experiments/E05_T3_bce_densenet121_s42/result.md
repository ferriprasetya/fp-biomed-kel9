# E05_T3_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E05 — DenseNet-121 · T3 · BCE · seed 42 |
| Pelaksana | Ferri |
| Tanggal | 2026-11-24 |
| Commit | |
| Config | `configs/ferri/E05_T3_bce_densenet121_s42.yaml` → `results/E05_T3_bce_densenet121_s42/config.yaml` |
| Lingkungan | |
| Checkpoint | |

## Tujuan / hipotesis
RQ1 / H1 (AUROC unseen T3 > T1). Ekspektasi sebelum run: mAUROC_U naik di atas E01 (0.563) dan E03 (0.536),
terutama Emphysema dan Fibrosis yang lemah di E01/E03; mAUROC_S kira-kira setara E01 (±0.01), karena hanya teks
yang berubah. Risiko: cos antarkelas T3 sangat tinggi (mean 0,993, lebih tinggi dari T1 0,95), sehingga embedding
kurang diskriminatif dan U bisa justru turun; H1 dianggap didukung hanya jika paired bootstrap mAUROC_U vs E01 positif.

## Perubahan vs run pembanding
Pembanding utama: E01_T1_bce_densenet121_s42 (beda hanya `text`: T1 → T3). Pembanding sekunder: E03 (T2 → T3).
Sisa hiperparameter = `configs/base.yaml`.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | | — |
| mAUROC_S | | |
| mAUROC_U | | |
| H | | |
| ZSL mAUROC_U | | — |
| GZSL@k2 F1 / @k3 F1 | | — |
| mAP | | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| | | | |

## Pengamatan
-

## Masalah & penyimpangan
-

## Implikasi untuk eksperimen berikutnya
-

## Catatan untuk laporan
-
