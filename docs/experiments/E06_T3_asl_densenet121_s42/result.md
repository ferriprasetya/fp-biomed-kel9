# E06_T3_asl_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E06 — DenseNet-121 · T3 · ASL · seed 42 |
| Pelaksana | Ferri |
| Tanggal | 2026-12-06 |
| Commit | `20bbff0` dirty (kode dari dataset Kaggle `prasetyaferri/fp-zsl-cxr-code`, snapshot 24 Nov; `common/`, `configs/`, `texts/`, `splits/` tidak berubah sejak itu) |
| Config | `configs/ferri/E06_T3_asl_densenet121_s42.yaml` → `results/E06_T3_asl_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle kernel `prasetyaferri/fp-zsl-cxr-e06` v1 (script), T4 ×2 (GPU 0 saja), AMP; train_time_min 79.98; best_epoch 5 dari 7 (early stop) |
| Checkpoint | https://www.kaggle.com/datasets/prasetyaferri/e06-t3-asl-densenet121-s42 |

## Tujuan / hipotesis
RQ2 / H3: ASL (γ+ 0, γ- 4, clip 0.05) ≥ BCE pada AUROC seen dan unseen, untuk teks T3. Ekspektasi sebelum run,
berdasarkan pola di T2 (E04 vs E03: S +0.080, U +0.025): mAUROC_S naik dari E05 (0.670), setidaknya +0.02, sehingga
sebagian kerugian S T3 vs T1 tertutup; mAUROC_U tidak turun (≥ E05 0.572 dalam CI); H > E05 (0.617).
H3 dianggap didukung jika paired bootstrap E06 − E05 untuk S dan U tidak negatif signifikan. Risiko: cos antarkelas
T3 sangat tinggi (mean 0,993), sehingga ASL bisa menaikkan S tanpa memperbaiki ZSL mAUROC_U (E05 0.454 < 0.5).
Run ini juga melengkapi matriks teks × loss; setelah E02 dan E06 selesai, config terpilih dikunci (§10.4, val mAUROC_S).

## Perubahan vs run pembanding
Pembanding utama E05 (`E05_T3_bce_densenet121_s42`): hanya `loss` yang berbeda (ASL vs BCE), teks T3 dan semua
hyperparameter lain sama (`configs/base.yaml`). Pembanding sekunder E04 (`E04_T2_asl_densenet121_s42`, beda hanya
`text`: T2 → T3). Pasangan lain untuk RQ2: E02 ↔ E01 (T1) dan E04 ↔ E03 (T2).

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.7934 | — |
| mAUROC_S | 0.7308 | 0.7244–0.7370 |
| mAUROC_U | 0.5805 | 0.5707–0.5910 |
| H | 0.6470 | 0.6407–0.6539 |
| ZSL mAUROC_U | 0.4667 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2695 / 0.2602 (findings: 0.3610 / 0.3646) | — |
| mAP | 0.1948 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.6567 | 0.6640 | 0.6212 | 0.3799 |

## Pengamatan
- **H3 didukung untuk T3.** Paired bootstrap (1000 resample, E06 − E05, `evaluate.paired_bootstrap` pada `scores_test.npy`): mAUROC_S Δ +0.0608 (CI +0.0562 s.d. +0.0652, p(Δ ≤ 0) = 0.000); mAUROC_U Δ +0.0086 (CI +0.0013 s.d. +0.0158, p = 0.013); H Δ +0.0299 (CI +0.0251 s.d. +0.0346, p = 0.000). Ekspektasi S ≥ +0.02, U tidak turun, H > 0.617 semuanya terpenuhi; kenaikan U kecil.
- **ASL menutup kerugian S dari T3.** S 0.731 kembali setara E01 (T1 BCE, 0.726), padahal E05 hanya 0.670.
- **Unseen per label vs E05:** Emphysema naik terbesar 0.516 → 0.621 (+0.105), Edema 0.644 → 0.664 (+0.020), Pneumonia hampir sama 0.659 → 0.657, Fibrosis turun 0.468 → 0.380 (−0.089, jauh di bawah acak).
- **vs E04 (T2 ASL, beda hanya teks):** S Δ −0.0488 (CI −0.0552 s.d. −0.0423, p = 1.000), U Δ +0.0187 (CI +0.0074 s.d. +0.0302, p = 0.001), H Δ −0.0060 (CI −0.0139 s.d. +0.0022, p = 0.940, tidak konklusif). Profil unseen berbeda: E04 kuat di Emphysema/Fibrosis (0.689/0.549), E06 kuat di Pneumonia/Edema (0.657/0.664).
- **Posisi:** H 0.647 di atas E09 acak (0.493), jauh di bawah E08 supervised (0.805). Batas bawah CI U 0.571 > 0.5.
- **Red flags:** (1) val–test mAUROC_S gap 0.063 (> 0.03; E05 0.078, E04 0.051). (2) ZSL mAUROC_U 0.467 < 0.5 (E05 0.454): di antara 4 kelas unseen saja, T3 masih salah arah; ASL tidak memperbaikinya. (3) Fibrosis 0.380 dan Hernia 0.443 di bawah 0.5. best_epoch 5 bukan 1 atau maksimum; log bersih tanpa error/NaN; checkpoint link sudah URL dataset.
- **Kurva:** val mAUROC_S 0.743 → 0.793 (epoch 5), lalu 0.787 / 0.792; LR turun ke 1e-5 di epoch 7 lalu early stop.

## Masalah & penyimpangan
- Tidak ada penyimpangan dari config. Epoch 1 butuh 41.31 menit, berikutnya ±6.4 menit (cache disk Kaggle, sama seperti E05).
- Smoke `SMOKE_E06_T3_asl_densenet121_s42` lolos di kernel yang sama (2%, 1 epoch, 1.7 menit: val S 0.570, test S 0.557 / U 0.576 / H 0.566); hasil tidak dicatat terpisah.
- T4 ×2 tersedia tetapi `train.py` hanya memakai GPU 0 (`CUDA_VISIBLE_DEVICES=0`), sama seperti E05, agar sebanding.

## Implikasi untuk eksperimen berikutnya
- Config terpilih (§10.4, val mAUROC_S): E04 0.831 > **E06 0.793** > E01 0.785 > E03 0.770 > E05 0.748. E06 tidak menggeser E04; pilihan final menunggu E02.
- Di kedua pasangan teks yang sudah ada (T2: E04 vs E03, T3: E06 vs E05), ASL ≥ BCE pada S dan U; E02 vs E01 menentukan apakah pola ini berlaku di ketiga teks (RQ2).
- ZSL mAUROC_U < 0.5 dan Fibrosis di bawah acak pada T3 (baik BCE maupun ASL) adalah sifat teks, bukan loss; bahas di R04 bersama matriks kemiripan teks (F18).

## Catatan untuk laporan
- "Mengganti BCE dengan ASL pada teks T3 menaikkan mAUROC_S 0.061 (CI 0.056–0.065) dan mAUROC_U 0.009 (CI 0.001–0.016), sehingga H naik dari 0.617 ke 0.647; ASL menutup penurunan kinerja seen yang muncul pada T3 + BCE."
- Gambar: matriks 3 teks × 2 loss (H dan mAUROC_U) dari `results/summary.csv` setelah E02 selesai; bar chart AUROC per label unseen E04 vs E05 vs E06.
