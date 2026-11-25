# E05_T3_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E05 — DenseNet-121 · T3 · BCE · seed 42 |
| Pelaksana | Ferri |
| Tanggal | 2026-11-24 |
| Commit | `5fa00b3` (kode dari snapshot working tree; hanya `results/E05_*` yang belum di-commit) |
| Config | `configs/ferri/E05_T3_bce_densenet121_s42.yaml` → `results/E05_T3_bce_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle kernel `prasetyaferri/fp-zsl-cxr-e05` v5 (script), T4 (GPU 0 saja), AMP; train_time_min 83.72; best_epoch 4 dari 6 (early stop) |
| Checkpoint | https://www.kaggle.com/datasets/prasetyaferri/e05-t3-bce-densenet121-s42 |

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
| val mAUROC_S (pemilihan model) | 0.7479 | — |
| mAUROC_S | 0.6701 | 0.6629–0.6772 |
| mAUROC_U | 0.5719 | 0.5623–0.5818 |
| H | 0.6171 | 0.6109–0.6239 |
| ZSL mAUROC_U | 0.4537 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2245 / 0.2205 (findings: 0.3008 / 0.3091) | — |
| mAP | 0.1550 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.6590 | 0.6440 | 0.5160 | 0.4685 |

## Pengamatan
- **H1 didukung secara statistik, tetapi efeknya kecil.** mAUROC_U T3 0.5719 vs E01 (T1) 0.5633. Paired bootstrap (1000 resample, E05 − E01): Δ +0.0086, CI 95% 0.0003–0.0164, p(Δ ≤ 0) = 0.022. Batas bawah CI hampir 0.
- **Harga di seen besar.** mAUROC_S Δ −0.0563 (CI −0.0602 s.d. −0.0523) dan H Δ −0.0174 (CI −0.0227 s.d. −0.0123) vs E01, keduanya p(Δ ≤ 0) = 1.000. Ekspektasi "S setara ±0.01" tidak terpenuhi.
- **vs E03 (T2):** U Δ +0.0355 (CI 0.0267–0.0443), H Δ +0.0097 (CI 0.0040–0.0155), S Δ −0.0300 (CI −0.0345 s.d. −0.0254). Urutan U: T3 > T1 > T2.
- **Kenaikan U datang dari Pneumonia saja**, bukan dari Emphysema/Fibrosis seperti diduga: Pneumonia 0.659 (E01 0.516, +0.143); Edema 0.644 (−0.026); Emphysema 0.516 (−0.040); Fibrosis 0.468 (−0.042, di bawah acak).
- **Posisi:** H 0.617 di atas E09 acak (0.493), jauh di bawah E08 supervised (0.805). Batas bawah CI U 0.562 > 0.5.
- **Red flags:** (1) val–test mAUROC_S gap 0.078 (> 0.03, lebih besar dari E01 0.059). (2) ZSL mAUROC_U 0.454 < 0.5 (E01 0.518, E03 0.570): saat hanya membandingkan 4 kelas unseen, T3 justru salah arah. (3) Hernia AUROC 0.391 dan Fibrosis 0.468 di bawah acak. best_epoch 4 bukan 1 atau maksimum; log bersih tanpa error/NaN.
- **Kurva:** val mAUROC_S 0.711 → 0.748 (epoch 4), lalu datar; LR turun ke 1e-5 di epoch 6 lalu early stop.

## Masalah & penyimpangan
- Epoch 1 butuh 51.24 menit, epoch berikutnya ±6.4 menit (cache disk Kaggle saat pertama membaca citra), bukan masalah kode.
- Dijalankan lewat Kaggle CLI dengan kode dari dataset private `prasetyaferri/fp-zsl-cxr-code` (snapshot repo), bukan `git clone`. Version 1–4 kernel gagal/dibatalkan (antrean, path arsip); v5 bersih. Smoke `SMOKE_E05_T3_bce_densenet121_s42` lolos di kernel yang sama, hasil tidak dicatat terpisah.

## Implikasi untuk eksperimen berikutnya
- Config terpilih sementara (§10.4, val mAUROC_S): E04 0.831 > E01 0.785 > E03 0.770 > E05 0.748. T3 tidak menggeser pilihan; kunci setelah E02/E06 selesai.
- E06 (T3 + ASL) tetap dijalankan: di T2, ASL menaikkan S dan U (E04 vs E03), jadi bisa menutup kerugian S di T3.
- A03 (matriks kemiripan teks) perlu menjelaskan kenapa T3 dengan cos antarkelas 0.993 menurunkan S dan ZSL U.

## Catatan untuk laporan
- "Deskripsi LLM (T3) menaikkan mAUROC_U unseen sedikit di atas nama label (Δ +0.009, CI 0.000–0.016), terutama karena Pneumonia, tetapi menurunkan mAUROC_S seen 0.056 sehingga H lebih rendah dari T1."
- Gambar: bar chart AUROC per label unseen E01 vs E03 vs E05.
