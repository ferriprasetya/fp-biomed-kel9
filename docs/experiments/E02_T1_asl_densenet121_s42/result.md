# E02_T1_asl_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E02 — DenseNet-121 · T1 · ASL · seed 42 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-11-24 (rencana) |
| Commit | |
| Config | `configs/fathur/E02_T1_asl_densenet121_s42.yaml` → `results/E02_T1_asl_densenet121_s42/config.yaml` |
| Lingkungan | |
| Checkpoint | |

## Tujuan / hipotesis
RQ2 / H3: ASL (γ+ 0, γ- 4, clip 0.05) ≥ BCE. Sebelum run, mAUROC_S dan mAP diperkirakan naik sedikit dibanding
E01 (sekitar +0.005–0.02), karena ASL menekan gradien dari negatif mudah pada label yang sangat imbalanced.
mAUROC_U diperkirakan tidak turun (≥ E01 dalam CI). Jika S atau U turun signifikan (paired bootstrap), H3 tidak didukung.

## Perubahan vs run pembanding
Pembanding E01 (`E01_T1_bce_densenet121_s42`): hanya `loss` yang berbeda (ASL vs BCE), teks T1 dan semua
hyperparameter lain sama. Pasangan lain untuk RQ2: E04 ↔ E03 (T2) dan E06 ↔ E05 (T3).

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
