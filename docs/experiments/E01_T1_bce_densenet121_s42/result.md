# E01_T1_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E01 — DenseNet-121 · T1 · BCE · seed 42 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-11-23 (rencana) |
| Commit | |
| Config | `configs/fathur/E01_T1_bce_densenet121_s42.yaml` → `results/E01_T1_bce_densenet121_s42/config.yaml` |
| Lingkungan | |
| Checkpoint | |

## Tujuan / hipotesis
Baseline teks untuk RQ1 (H1, H2): embedding nama label saja (T1). Sebelum run, mAUROC_U diperkirakan di atas
acak (E09: 0.487) tetapi **lebih rendah** dari E03 (T2: 0.536), sesuai H2. Cos antarkelas T1 sangat tinggi (mean 0.95),
sehingga pemisahan unseen diperkirakan lemah. mAUROC_S diperkirakan setara E03 (±0.01), karena teks terutama
memengaruhi kelas unseen. Jika U T1 ≥ U T2, H2 tidak didukung. Perbandingannya dilaporkan dengan paired bootstrap (A04).

## Perubahan vs run pembanding
Pembanding utama E03 (`E03_T2_bce_densenet121_s42`): hanya `text` yang berbeda (T1 vs T2), semua
hyperparameter lain sama (`base.yaml`). E01 juga menjadi pembanding untuk E02 (loss), E05 (T3), E07 (backbone), dan
E01c (centering).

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
- Apa yang naik/turun dibanding pembanding, label mana yang mencolok, perilaku kurva training.

## Masalah & penyimpangan
- Bug, OOM, run ulang, penyimpangan dari rencana/config (tulis "tidak ada" jika bersih).

## Implikasi untuk eksperimen berikutnya
- Keputusan/saran konkret (mis. "pakai ASL untuk E12", "turunkan lr").

## Catatan untuk laporan
- Kalimat/temuan siap kutip, gambar yang perlu dibuat (Grad-CAM, kurva) beserta path-nya.
