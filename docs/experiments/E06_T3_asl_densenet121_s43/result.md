# E06_T3_asl_densenet121_s43

| Field | Isi |
|---|---|
| Eksperimen | E06 — DenseNet-121 · T3 · ASL · seed 43 (multi-seed, revisi pasca-demo feedback #5, ADR-04) |
| Pelaksana | Ferri |
| Tanggal | 2026-12-18 |
| Commit | Kode run: Kaggle Dataset `prasetyaferri/fp-zsl-cxr-code` (snapshot 24 Nov, sama dengan s42); config `2d20140` |
| Config | `configs/ferri/E06_T3_asl_densenet121_s43.yaml` → `results/E06_T3_asl_densenet121_s43/config.yaml` (dijalankan sebagai config s42 + `--set seed=43 run_id=…`; isi identik, hanya `seed`/`run_id` beda dari s42) |
| Lingkungan | Kaggle kernel `prasetyaferri/fp-zsl-cxr-e06-s43` v1 (script, push via Kaggle CLI, docker image sama dengan s42), T4 ×2 (GPU 0 saja), AMP; train_time_min 80.17; total 93,5 menit; best_epoch 6 dari 8 (early stop) |
| Checkpoint | https://www.kaggle.com/datasets/prasetyaferri/e06-t3-asl-densenet121-s43 |

## Tujuan / hipotesis
Feedback dosen #5: estimasi varians antar-seed untuk E06. Ekspektasi: metrik berada dalam CI bootstrap s42
(S 0.724–0.737, U 0.571–0.591, H 0.641–0.654). Run ini juga menguji apakah klaim s42 (H3 di T3; E06 vs E04) tahan seed.

## Perubahan vs run pembanding
Pembanding utama `E06_T3_asl_densenet121_s42`: hanya `seed` (42 → 43). Seed memengaruhi init proyeksi, dropout,
augmentasi, dan urutan mini-batch; data, kode, teks, dan hyperparameter sama.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.7900 | — |
| mAUROC_S | 0.7316 | 0.7255–0.7376 |
| mAUROC_U | 0.5712 | 0.5616–0.5815 |
| H | 0.6415 | 0.6349–0.6485 |
| ZSL mAUROC_U | 0.4414 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2729 / 0.2663 (findings: 0.3656 / 0.3732) | — |
| mAP | 0.1976 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.6839 | 0.6916 | 0.5207 | 0.3886 |

## Pengamatan
- **vs s42:** S praktis identik (+0.001), U −0.009, H −0.005; ketiganya di dalam CI bootstrap s42. Profil unseen
  bergeser: Pneumonia +0.027, Edema +0.028, tetapi Emphysema 0.621 → 0.521 (−0.100). Korelasi Pearson skor test
  s42–s43 rata-rata per label 0.874.
- **H3 (vs E05 BCE s42, paired bootstrap 1000):** S Δ +0.0616 (CI +0.057 s.d. +0.066, p = 0.000), H Δ +0.0244
  (CI +0.020 s.d. +0.029, p = 0.000), tetapi **U Δ −0.0007 (CI −0.008 s.d. +0.007, p = 0.563)**. Kenaikan U tipis di s42
  (+0.009) tidak muncul di seed ini.
- **vs E04 (T2 ASL s42):** S Δ −0.048 (p = 1.000), U Δ +0.009 (CI −0.002 s.d. +0.021, p = 0.041), H Δ −0.0115
  (CI −0.019 s.d. −0.004, p = 0.998). Di s42 selisih H tidak konklusif; di s43 E06 di bawah E04.
- **vs E02 (T1 ASL s42):** S −0.055, U −0.050, H −0.053, semua p = 1.000.
- **Red flags (sama dengan s42):** val–test gap 0.058; ZSL mAUROC_U 0.441 < 0.5; Fibrosis 0.389 dan Hernia 0.475 < 0.5.
  best_epoch 6 (bukan 1/maks.); log bersih, tanpa NaN.
- **Kurva:** val S 0.740 → 0.790 (epoch 6), lalu 0.788 / 0.788; LR turun ke 1e-5 di epoch 8 lalu early stop.

## Masalah & penyimpangan
- Tidak ada. Smoke `SMOKE_E06_T3_asl_densenet121_s43` lolos di kernel yang sama (2%, 1 epoch, 1,8 menit; hasil tidak dicatat terpisah).
- Epoch 1 35,9 menit (cache disk Kaggle), berikutnya ±6,2 menit.

## Implikasi untuk eksperimen berikutnya
- Agregasi 3 seed E06 lihat [E06 s44](../E06_T3_asl_densenet121_s44/result.md#agregasi-3-seed-e06-s42-s43-s44).

## Catatan untuk laporan
- "On seed 43, the T3 + ASL improvement over T3 + BCE holds for seen AUROC and H, but the unseen AUROC gain vanishes (Δ −0.001, CI −0.008 to +0.007)."
