# E02_T1_asl_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E02 — DenseNet-121 · T1 · ASL · seed 42 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-12-08 (run, selesai 9 Des 00.31 WIB), 2026-12-09 (analisis) |
| Commit | Kode run: Kaggle Dataset `fp-biomed-kel9-code` (`git archive` 23 Nov; `common/`, `configs/base.yaml`, config E02, embedding T1, dan `splits/` tidak berubah sampai `f066314`); analisis di `f066314` (dirty) |
| Config | `configs/fathur/E02_T1_asl_densenet121_s42.yaml` → `results/E02_T1_asl_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle sesi interaktif, GPU T4 ×2 (dipakai 1), CUDA, AMP; train_time_min 77,32; total 85,7 menit; best_epoch 8 (maks. 10; early stop di epoch 10) |
| Checkpoint | https://www.kaggle.com/datasets/mfathuraziz/e02-t1-asl-densenet121-s42-ckpt (public) |

## Tujuan / hipotesis
RQ2 / H3: ASL (γ+ 0, γ- 4, clip 0.05) ≥ BCE. Sebelum run, mAUROC_S dan mAP diperkirakan naik sedikit dibanding
E01 (sekitar +0.005–0.02), karena ASL menekan gradien dari negatif mudah pada label yang sangat imbalanced.
mAUROC_U diperkirakan tidak turun (≥ E01 dalam CI). Jika S atau U turun signifikan (paired bootstrap), H3 tidak didukung.

## Perubahan vs run pembanding
Pembanding E01 (`E01_T1_bce_densenet121_s42`): hanya `loss` yang berbeda (ASL vs BCE), teks T1 dan semua
hyperparameter lain sama. Pasangan lain untuk RQ2: E04 ↔ E03 (T2) dan E06 ↔ E05 (T3). Untuk RQ1 pada ASL, E02 menjadi
baseline T1 bagi E04 (T2) dan E06 (T3).

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.8333 | — |
| mAUROC_S | 0.7869 | 0.7818–0.7923 |
| mAUROC_U | 0.6212 | 0.6116–0.6316 |
| H | 0.6943 | 0.6878–0.7012 |
| ZSL mAUROC_U | 0.5678 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2714 / 0.2643 | — |
| mAP | 0.2160 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.5433 | 0.6357 | 0.6668 | 0.6390 |

## Pengamatan
- **H3 didukung, dan efeknya jauh lebih besar dari perkiraan.** Paired bootstrap (1000 resample, E02 − E01,
  `scripts/bootstrap_analysis.py`, indeks identik dengan `evaluate.paired_bootstrap`): ΔS +0.0605 (CI 0.0542–0.0673),
  ΔU +0.0579 (CI 0.0491–0.0660), ΔH +0.0598 (CI 0.0539–0.0658), semua p(Δ ≤ 0) = 0.000. Ekspektasi ΔS +0.005–0.02
  terlampaui sekitar 3×, dan U tidak sekadar "tidak turun" tetapi naik.
- **Kenaikan U datang dari Emphysema dan Fibrosis**: Emphysema 0.556 → 0.667 (+0.111, CI 0.095–0.126), Fibrosis
  0.510 → 0.639 (+0.129, CI 0.103–0.153), Pneumonia +0.027 (CI 0.009–0.044); Edema turun 0.670 → 0.636 (−0.035, CI
  −0.044 s.d. −0.025). E02 adalah **satu-satunya run ZSL dengan keempat AUROC unseen > 0.54** dan Fibrosis tertinggi di
  antara run ZSL (run lain ≤ 0.549). Bias ke Edema yang terlihat pada E01 (Grad-CAM, A06) tampak berkurang.
- **RQ1 pada ASL: T1 mengungguli T2 dan T3.** E04 − E02: ΔS −0.0073 (CI −0.0109 s.d. −0.0034), ΔU −0.0594
  (CI −0.0699 s.d. −0.0485), ΔH −0.0413 (CI −0.0483 s.d. −0.0337). E06 − E02: ΔS −0.0560, ΔU −0.0407 (CI −0.0523 s.d.
  −0.0290), ΔH −0.0473. Semua CI di bawah 0. Dengan BCE urutan U adalah T3 > T1 > T2; dengan ASL menjadi **T1 > T3 > T2**.
- **Config terpilih berubah.** val mAUROC_S 0.8333 > E04 0.8310 (sebelumnya tertinggi), sehingga menurut §10.4 E02
  menjadi config terpilih E01–E06. Selisih val hanya 0.0023, tetapi di test E02 lebih baik dari E04 di S, U, dan H
  (semua CI paired di luar 0).
- **Posisi H**: 0.694, di antara E09 acak (0.493) dan E08 supervised (0.805), sekitar 64% dari jarak keduanya
  (E01 45%, E04 51%). Batas bawah CI U 0.612 > 0.5. Tertinggal dari E08 terutama di unseen (U 0.621 vs 0.814).
- **Kurva training**: val mAUROC_S 0.770 → 0.833 (epoch 8), lalu 0.830 / 0.823; lr turun ke 1e-5 di epoch 10, early
  stop di epoch 10 (= maks. epoch). best_epoch 8 bukan 1 dan bukan maksimum. Loss ASL 0.049 → 0.038 (skala berbeda dari BCE).
- **Red flags:**
  - val–test mAUROC_S gap 0.046 (> 0.03), terkecil di antara run ZSL (E01 0.059, E04 0.051) dan sejalan dengan E08
    (0.044); kemungkinan karakteristik split, bukan run ini.
  - ZSL mAUROC_U 0.568 (> 0.5, di bawah E04 0.619); tidak ada AUROC unseen di bawah acak. Tidak ada error/NaN/warning
    di `log.txt`.

## Masalah & penyimpangan
- Run batch Kaggle tidak dipakai; dijalankan di sesi interaktif. Tab browser sempat tertutup di tengah training,
  tetapi sesi Kaggle tetap berjalan di server (dicek lewat Active Events) dan sel selesai normal.
- Run dijadwalkan 6 Des, baru dijalankan 8–9 Des (setelah feature freeze M05 akhir 7 Des). E02 tetap dijalankan
  karena §16 v1.6 (d) mensyaratkan E02 dan E06 selesai sebelum config terpilih dikunci. Tidak ada perubahan kode
  atau config.

## Implikasi untuk eksperimen berikutnya
- **Config terpilih = E02 (T1 + ASL) menurut §10.4.** N01 (few-shot) dan Grad-CAM A06 dibangun di atas E04 karena
  E02 belum ada; perlu keputusan tim: (a) tetap melaporkan N01/A06 dari E04 dengan catatan bahwa E04 adalah config
  terpilih sementara sebelum E02, atau (b) menjalankan ulang N01/A06 di atas E02. Dengan tenggat 9 Des, opsi (a)
  lebih realistis.
- Klaim RQ1 di laporan perlu diperbarui: teks klinis yang lebih kaya **tidak** lebih baik dari nama label; dengan
  loss terbaik (ASL), nama label justru terbaik di U dan H.

## Catatan untuk laporan
- "Mengganti BCE dengan ASL pada embedding nama label menaikkan mAUROC seen, unseen, dan harmonic mean masing-masing
  sekitar 0,06 (paired bootstrap, semua CI 95% di atas 0), dan menjadikan T1 + ASL konfigurasi zero-shot terbaik:
  S 0,787, U 0,621, H 0,694."
- "Dengan ASL, nama label (T1) mengungguli definisi ontologi (T2, ΔU −0,059) dan deskripsi LLM (T3, ΔU −0,041)."
- Gambar: `results/A08_per_disease/unseen_auroc_ci.png` (E02 vs run lain), `results/A04_bootstrap/paired_forest.png`.
