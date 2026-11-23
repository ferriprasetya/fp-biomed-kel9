# E01_T1_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E01 — DenseNet-121 · T1 · BCE · seed 42 |
| Pelaksana | Muhammad Fathur Aziz |
| Tanggal | 2026-11-23 (run), 2026-11-24 (analisis) |
| Commit | Kode run: `git archive` 23 Nov (`common/` frozen); analisis di `92b3647` (dirty) |
| Config | `configs/fathur/E01_T1_bce_densenet121_s42.yaml` → `results/E01_T1_bce_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle sesi interaktif, Tesla T4, CUDA, AMP; train_time_min 68.2 (lihat Masalah); best_epoch 4 (early stop di epoch 6 dari maks. 10) |
| Checkpoint | https://www.kaggle.com/datasets/mfathuraziz/e01-t1-bce-densenet121-s42-ckpt (public; slug `-ckpt` karena `e01-t1-bce-densenet121-s42` sudah dipakai notebook run) |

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
| val mAUROC_S (pemilihan model) | 0.7849 | — |
| mAUROC_S | 0.7264 | 0.7191–0.7331 |
| mAUROC_U | 0.5633 | 0.5535–0.5739 |
| H | 0.6345 | 0.6272–0.6418 |
| ZSL mAUROC_U | 0.5176 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2792 / 0.2718 | — |
| mAP | 0.1943 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.5164 | 0.6705 | 0.5562 | 0.5102 |

## Pengamatan
- **H2 tidak didukung.** mAUROC_U T1 0.5633 justru lebih tinggi dari E03 (T2) 0.5364. Paired bootstrap (1000 resample, E01 − E03): Δ +0.0270, CI 95% 0.0177–0.0358, p(Δ ≤ 0) = 0.000.
- **mAUROC_S juga tidak setara E03**, berbeda dari dugaan ±0.01: 0.7264 vs 0.7001. Paired Δ S +0.0263 (CI 0.0218–0.0307). H: 0.6345 vs 0.6074, paired Δ +0.0272 (CI 0.0209–0.0330). Ketiganya p(Δ ≤ 0) = 0.000.
- **Keunggulan U datang hampir seluruhnya dari Edema** (0.670 vs E03 0.541). Pneumonia (0.516 vs 0.540), Emphysema
  (0.556 vs 0.568), dan Fibrosis (0.510 vs 0.496) setara atau lebih rendah. ZSL mAUROC_U (hanya antar-4 unseen) malah
  lebih rendah dari E03 (0.518 vs 0.570). T1 tampak tidak membedakan antar-unseen; skor Edema terbawa kemiripan dengan
  kelas seen (pola sama dengan E07 T1, Edema 0.694).
- **vs E07 (T1, ResNet50; beda backbone saja):** S 0.7264 vs 0.732, U 0.5633 vs 0.540, H 0.6345 vs 0.621. Paired bootstrap (E01 − E07): S Δ −0.0056 (CI −0.0102 s.d. −0.0008), U Δ +0.0234 (CI 0.0165–0.0302), H Δ +0.0131 (CI 0.0082–0.0179). DenseNet-121 sedikit lebih rendah di S tetapi lebih tinggi di U dan H. Unseen: Emphysema +0.070, Fibrosis +0.046, Edema −0.023.
- **vs E04 (T2 + ASL; beda teks dan loss, bukan pembanding bersih):** paired Δ U +0.0015 (CI −0.0085 s.d. 0.0115, setara), S −0.0533 dan H −0.0185 (keduanya CI di bawah 0).
- **Posisi H:** 0.6345, di antara E09 acak (0.493) dan E08 supervised (0.805), sekitar 45% dari jarak keduanya.
  Batas bawah CI mAUROC_U (0.5535) > 0.5, jadi menurut aturan E09 run ini menangkap sinyal unseen.
- **Kurva training:** val mAUROC_S naik sampai epoch 4 (0.7849), lalu turun/datar; lr turun ke 1e-5 di epoch 6 dan
  early stop (patience 2). Epoch 1 24.9 menit (cache gambar), epoch berikutnya ±6.8 menit.
- **Red flags:**
  - Selisih val–test mAUROC_S 0.0585 (> 0.03). Pola sama di E03 (0.070), E04 (0.051), E07 (0.057), jadi kemungkinan
    karakteristik split (val dan test beda distribusi), bukan masalah run ini.
  - Hernia 0.438 (< 0.5, kelas seen paling langka); tidak ada error/NaN di `log.txt`.

## Masalah & penyimpangan
- Run batch (commit) Kaggle tertahan Queued ±4 jam tanpa GPU (dua kali), jadi run penuh dijalankan di sesi interaktif.
- Folder `results/` asli terhapus tak sengaja (sel training dijalankan ulang, `rm -rf` di awal sel; training ulang
  di-interrupt sebelum mulai, `best.pt` utuh). `results/` direkonstruksi dari `best.pt` dengan `predict`, `build_metrics`,
  dan `save_run` dari `common/` (tanpa perubahan kode). Hasil eval ulang identik dengan output run asli
  (val S 0.7849, test S 0.7264, U 0.5633, H 0.6345). Konsekuensi:
  - `log.txt` disusun ulang dari output sel asli (isi identik) plus satu baris catatan rekonstruksi.
  - `train_time_min` = 68.2 adalah total run termasuk evaluasi akhir (nilai training murni sedikit lebih kecil;
    jumlah durasi epoch 58.7 menit).

## Implikasi untuk eksperimen berikutnya
- Config terpilih (§10.4, val mAUROC_S): sementara E04 (0.831) > E01 (0.785) > E03 (0.770). Belum dikunci sampai E01–E06 lengkap.
- Klaim RQ1 jangan bertumpu pada mAUROC_U saja: laporkan per label dan ZSL mAUROC_U, karena T1 > T2 di U tetapi T1 < T2 di ZSL U.
- E02 (T1 ASL) jalan berikutnya; bandingkan dengan E01 (beda loss saja) dan dengan pasangan E03→E04 (efek ASL di T2).

## Catatan untuk laporan
- "Dengan backbone dan loss yang sama, embedding nama label (T1) memberi mAUROC_U 0.563 (CI 0.554–0.574), lebih tinggi
  dari definisi ontologi T2 (0.536), tetapi keunggulan ini hampir seluruhnya berasal dari Edema; pada setting ZSL murni T1
  lebih rendah (0.518 vs 0.570)."
- Gambar: AUROC per label unseen E01 vs E03 vs E07 (bar chart) untuk menunjukkan dominasi Edema.
