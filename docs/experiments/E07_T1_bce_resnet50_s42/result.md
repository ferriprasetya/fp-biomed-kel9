# E07_T1_bce_resnet50_s42

| Field | Isi |
|---|---|
| Eksperimen | E07 — ResNet50 · T1 · BCE · seed 42 |
| Pelaksana | Seifeldein Akbar |
| Tanggal | 2026-11-23 |
| Commit | `eb7015e` (clone bersih di Kaggle; working tree lokal saat pencatatan dirty, hanya `docs/` dan notebook) |
| Config | `configs/seif/E07_T1_bce_resnet50_s42.yaml` → `results/E07_T1_bce_resnet50_s42/config.yaml` |
| Lingkungan | Kaggle, GPU T4 x2 (dipakai 1), AMP; train_time_min 59.3 (log total 68.5 menit termasuk evaluasi); best_epoch 5; early stopping di epoch 7 (patience 2) |
| Checkpoint | https://www.kaggle.com/datasets/seifeldeinakbar/e07-t1-bce-resnet50-s42 |

## Tujuan / hipotesis
Menjawab RQ3 (pengaruh backbone DenseNet-121 vs ResNet50) dengan H4: DenseNet-121 ≥ ResNet50. E07 adalah
pasangan backbone dari E01 (DenseNet-121 · T1 · BCE); selain backbone, config identik.
(dicatat setelah hasil — bukan pre-registration)

## Perubahan vs run pembanding
Pembanding langsung: E01 (DenseNet-121 · T1 · BCE · seed 42), **belum ada di `summary.md`**. Satu-satunya perbedaan:
`backbone: resnet50`. Konteks dari `summary.md`: E09 acak (test S 0.500, U 0.487, H 0.493); E03 (DenseNet-121 · T2 · BCE)
H 0.607, beda backbone dan teks sehingga bukan pembanding RQ3. E08 (upper bound) belum ada.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.7889602917396424 | — |
| mAUROC_S | 0.7319922320088784 | [0.7244998093182945, 0.7387948597341624] |
| mAUROC_U | 0.5398851340851012 | [0.5302660475106676, 0.549622920538801] |
| H | 0.6214305480425775 | [0.6141816094737382, 0.6286515208308536] |
| ZSL mAUROC_U | 0.5024338241921277 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2948983609676361 / 0.2760726809501648 | — |
| GZSL@k2 F1 / @k3 F1 (findings) | 0.39502623677253723 / 0.3869042992591858 | — |
| mAP | 0.1994924561450151 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5145698091340982 | 0.6939106972076856 | 0.4865257457318276 | 0.4645342842667931 |

## Pengamatan
- **H4: tidak konklusif.** E01 belum selesai, jadi belum ada pembanding DenseNet-121 dengan teks dan loss yang sama.
- mAUROC_U 0.5399 dengan batas bawah CI 0.5303 > 0,5 dan di atas E09 acak (0.487), jadi ada sinyal unseen pada setting GZSL.
  Namun sinyal itu terkonsentrasi di **Edema (0.694)**; Pneumonia (0.515) mendekati acak, sedangkan Emphysema (0.487) dan
  Fibrosis (0.465) di bawah acak.
- ZSL mAUROC_U (hanya skor unseen) 0.5024 ≈ 0,5. Sinyal unseen di GZSL belum terlihat ketika skor dibatasi ke 4 kelas unseen.
- H 0.621 berada di atas E09 (0.493); posisi terhadap E08 belum bisa dinilai.
- Seen: AUROC tertinggi Cardiomegaly 0.849, Pneumothorax 0.820, Effusion 0.820; terendah Hernia 0.458 (di bawah acak).
- Kurva training: val mAUROC_S naik sampai epoch 5 (0.7890), lalu turun/datar (0.7755, 0.7860); lr turun ke 1e-5 di epoch 7
  sebelum early stopping. best_epoch bukan 1 dan bukan epoch maksimum.

## Masalah & penyimpangan
- **Red flag:** selisih val–test mAUROC_S 0.7890 − 0.7320 = 0.057 (> 0,03). Pola serupa ada di E03 (0.070), jadi
  kemungkinan sifat split/protokol, bukan khas E07; tetap disebut saat interpretasi.
- Epoch pertama 25.30 menit, epoch berikutnya ±5.6 menit (citra sudah ter-cache setelah pembacaan pertama). Total jauh di
  bawah perkiraan awal ±30 menit/epoch.
- Grep `error|nan|warn` pada `log.txt`: tidak ada temuan. `checkpoint_link.txt` sudah berisi URL Kaggle Dataset.
- Run penuh dijalankan via Save Version (commit) di Kaggle setelah smoke E07/E08 lolos (task P03).

## Implikasi untuk eksperimen berikutnya
- Bandingkan dengan E01 begitu selesai (paired bootstrap, A04) untuk menjawab H4. Jangan klaim backbone mana yang lebih baik
  sebelum itu.
- E12 (ResNet50) tetap menunggu config terpilih dari E01–E06 (§10.4, berdasarkan val mAUROC_S). E07 tidak ikut seleksi.
- Kemampuan unseen yang bergantung pada satu label (Edema) dan ZSL ≈ 0,5 mendukung pengujian teks lebih kaya (T2/T3) sesuai RQ1.

## Catatan untuk laporan
- Dengan teks nama label (T1) dan BCE, ResNet50 mencapai test mAUROC_U 0.540 (95% CI 0.530–0.550) dan H 0.621, di atas
  baseline acak (U 0.487); sinyal unseen didominasi Edema (AUROC 0.694), sementara Emphysema dan Fibrosis masih di bawah acak.
- Grad-CAM tidak dijadwalkan untuk E07; checkpoint tersedia di Kaggle Dataset bila dibutuhkan.
