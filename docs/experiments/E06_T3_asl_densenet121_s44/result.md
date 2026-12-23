# E06_T3_asl_densenet121_s44

| Field | Isi |
|---|---|
| Eksperimen | E06 — DenseNet-121 · T3 · ASL · seed 44 (multi-seed, revisi pasca-demo feedback #5, ADR-04) |
| Pelaksana | Ferri |
| Tanggal | 2026-12-18 |
| Commit | Kode run: Kaggle Dataset `prasetyaferri/fp-zsl-cxr-code` (snapshot 24 Nov, sama dengan s42); config `ef189e4` |
| Config | `configs/ferri/E06_T3_asl_densenet121_s44.yaml` → `results/E06_T3_asl_densenet121_s44/config.yaml` (config s42 + `--set seed=44 run_id=…`; hanya `seed`/`run_id` beda dari s42) |
| Lingkungan | Kaggle kernel `prasetyaferri/fp-zsl-cxr-e06-s44` v1 (script, push via Kaggle CLI, docker image sama dengan s42), T4 ×2 (GPU 0 saja), AMP; train_time_min 69.57; total 86,6 menit; best_epoch 6 dari 8 (early stop) |
| Checkpoint | https://www.kaggle.com/datasets/prasetyaferri/e06-t3-asl-densenet121-s44 |

## Tujuan / hipotesis
Seed ketiga E06 (feedback dosen #5). Ekspektasi sama dengan s43: metrik di dalam CI bootstrap s42.

## Perubahan vs run pembanding
Pembanding `E06_T3_asl_densenet121_s42` dan `_s43`: hanya `seed`.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.7933 | — |
| mAUROC_S | 0.7320 | 0.7256–0.7387 |
| mAUROC_U | 0.5861 | 0.5761–0.5965 |
| H | 0.6509 | 0.6443–0.6577 |
| ZSL mAUROC_U | 0.4287 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2668 / 0.2621 (findings: 0.3574 / 0.3674) | — |
| mAP | 0.1944 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.6771 | 0.6870 | 0.5594 | 0.4207 |

## Pengamatan
- **vs s42:** S +0.001, U +0.006, H +0.004, di dalam CI s42. Emphysema lagi-lagi jauh di bawah s42 (0.559 vs 0.621).
- **H3 (vs E05 BCE s42):** S Δ +0.0619, U Δ +0.0142 (CI +0.007 s.d. +0.021), H Δ +0.0338; semua p = 0.000.
- **vs E04 (T2 ASL s42):** S Δ −0.048 (p = 1.000), U Δ +0.024 (CI +0.013 s.d. +0.036, p = 0.000), H Δ −0.002 (CI −0.010 s.d. +0.006, p = 0.699, tidak konklusif).
- **vs E02 (T1 ASL s42):** S −0.055, U −0.035, H −0.043, semua p = 1.000.
- **Red flags (sama dengan s42/s43):** val–test gap 0.061; ZSL mAUROC_U 0.429 < 0.5; Fibrosis 0.421 dan Hernia 0.468 < 0.5. Log bersih, tanpa NaN.
- **Kurva:** val S 0.740 → 0.793 (epoch 6), lalu 0.793 / 0.788; LR turun ke 1e-5 di epoch 8 lalu early stop.

## Masalah & penyimpangan
- Tidak ada. Smoke `SMOKE_E06_T3_asl_densenet121_s44` lolos (1,3 menit). Epoch 1 22,5 menit, berikutnya ±6,6 menit.

## Agregasi 3 seed E06 (s42, s43, s44)
`mean ± std` (std sampel, ddof = 1); "rentang" = maks − min.

| Metrik | s42 | s43 | s44 | mean ± std | rentang |
|---|---|---|---|---|---|
| val mAUROC_S | 0.7934 | 0.7900 | 0.7933 | 0.7922 ± 0.0019 | 0.0034 |
| mAUROC_S | 0.7308 | 0.7316 | 0.7320 | **0.7315 ± 0.0006** | 0.0011 |
| mAUROC_U | 0.5805 | 0.5712 | 0.5861 | **0.5792 ± 0.0075** | 0.0149 |
| H | 0.6470 | 0.6415 | 0.6509 | **0.6465 ± 0.0047** | 0.0094 |
| ZSL mAUROC_U | 0.4667 | 0.4414 | 0.4287 | 0.4456 ± 0.0194 | 0.0380 |
| GZSL@k2 F1 | 0.2695 | 0.2729 | 0.2668 | 0.2698 ± 0.0031 | 0.0061 |
| mAP | 0.1948 | 0.1976 | 0.1944 | 0.1956 ± 0.0018 | 0.0033 |
| val–test gap S | 0.0626 | 0.0584 | 0.0613 | 0.0607 ± 0.0022 | 0.0042 |
| Pneumonia | 0.6567 | 0.6839 | 0.6771 | 0.6726 ± 0.0141 | 0.0271 |
| Edema | 0.6640 | 0.6916 | 0.6870 | 0.6809 ± 0.0148 | 0.0277 |
| Emphysema | 0.6212 | 0.5207 | 0.5594 | 0.5671 ± 0.0507 | 0.1005 |
| Fibrosis | 0.3799 | 0.3886 | 0.4207 | 0.3964 ± 0.0215 | 0.0408 |

Paired bootstrap per seed terhadap pembanding s42 (Δ = E06 − pembanding; ✓ = CI > 0, ✗ = CI < 0, ~ = CI memuat 0):

| Pembanding | Metrik | s42 | s43 | s44 | Kesimpulan |
|---|---|---|---|---|---|
| E05 (T3 BCE) | S | +0.061 ✓ | +0.062 ✓ | +0.062 ✓ | robust |
| | U | +0.009 ✓ | −0.001 ~ | +0.014 ✓ | **tidak robust** (2/3 seed) |
| | H | +0.030 ✓ | +0.024 ✓ | +0.034 ✓ | robust |
| E04 (T2 ASL) | S | −0.049 ✗ | −0.048 ✗ | −0.048 ✗ | robust (T3 < T2) |
| | U | +0.019 ✓ | +0.009 ~ | +0.024 ✓ | cenderung T3 > T2 |
| | H | −0.006 ~ | −0.012 ✗ | −0.002 ~ | seri / T3 ≤ T2 |
| E02 (T1 ASL) | S, U, H | — | semua ✗ (−0.035 s.d. −0.055) | semua ✗ | T3 < T1 (menunggu seed E02) |

(Δ s42 dari result.md s42; s43/s44 dihitung dengan `common.evaluate.paired_bootstrap`, 1000 resample, seed 42.)

Temuan:
- **S sangat stabil antar-seed** (std 0.0006, jauh lebih kecil dari lebar CI bootstrap ±0.006). **U dan H tidak**: std U
  0.0075 setara setengah lebar CI bootstrap (±0.010), jadi ketidakpastian seed sama besarnya dengan ketidakpastian
  sampling test. Selisih U/H antar-konfigurasi < ~0.015 tidak bisa diklaim dari satu seed.
- **Varians U didominasi Emphysema** (std 0.051, rentang 0.10); label unseen lain std 0.014–0.022. Klaim s42 "ASL
  menaikkan Emphysema +0.105 vs E05" tidak bisa dipertahankan.
- **Red flags konsisten di semua seed** (jadi sifat T3, bukan noise): Fibrosis < 0.5, Hernia < 0.5, ZSL mAUROC_U < 0.5
  (dan makin rendah), val–test gap ±0.06.

## Implikasi untuk eksperimen berikutnya
- Fathur (agregasi Bab 5): pakai angka di atas; std dihitung ddof = 1. Perbandingan E06 vs E02/E04 baru final setelah
  s43/s44 E02 dan E04 tersedia — idealnya bandingkan mean ± std lintas seed, bukan paired bootstrap satu seed.
- Untuk F1–F3 dan I01: gunakan ambang yang sama. Selisih U/H < 2 × std seed (±0.015 untuk U) jangan diklaim.

## Catatan untuk laporan
- "Across three seeds, E06 (T3 + ASL) reaches seen AUROC 0.732 ± 0.001, unseen AUROC 0.579 ± 0.008, and H 0.647 ± 0.005. Seed variance in unseen AUROC is comparable to the test-set bootstrap CI half-width, so differences below ≈ 0.015 are not interpreted."
- "The ASL gain over BCE on T3 is robust for seen AUROC and H across all seeds, but the unseen AUROC gain is significant in only two of three seeds."
- Revisi teks yang perlu: klaim Emphysema +0.105 (dari s42) di `final_report.tex` / summary harus diganti dengan mean ± std.
