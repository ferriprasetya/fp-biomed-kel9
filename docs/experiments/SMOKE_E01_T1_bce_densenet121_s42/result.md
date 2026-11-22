# SMOKE_E01_T1_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | Smoke test E01 — DenseNet-121 · T1 · BCE · seed 42 (frac 0.02, 1 epoch) |
| Pelaksana | Ferri |
| Tanggal | 2026-11-22 |
| Commit | `469d382` (re-smoke setelah P1–P3; run awal `06a6a7f`) |
| Config | `configs/fathur/E01_T1_bce_densenet121_s42.yaml` + `--set frac=0.02 epochs=1 run_id=SMOKE_...` → `results/SMOKE_E01_T1_bce_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle, Tesla T4 (1 GPU dipakai), AMP; train 1.478 / val 159 / test 513 citra; train_time_min 0.72; total 1,3 menit; best_epoch 1 |
| Checkpoint | `/kaggle/working/ckpt/SMOKE_E01_T1_bce_densenet121_s42/best.pt` (dihapus setelah run; smoke) |

## Tujuan / hipotesis
Task F19 (§10.3): memastikan pipeline end-to-end berjalan sebelum run penuh. Lolos jika training berjalan,
`metrics.json` keluar dengan semua kunci, AUROC terhitung untuk ke-14 penyakit, dan durasi per epoch tercatat.
(dicatat setelah hasil — bukan pre-registration)

## Perubahan vs run pembanding
— (smoke, tidak ada pembanding)

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.5470534483522737 | — |
| mAUROC_S | 0.522957828301474 | [0.4975742859954807, 0.5887340781113394] |
| mAUROC_U | 0.5452293539422813 | [0.47063156315518956, 0.6235532191953245] |
| H | 0.5338614123134187 | [0.4971279556022578, 0.5894666136397205] |
| ZSL mAUROC_U | 0.4973897560565544 | — |
| GZSL@k2 F1 / @k3 F1 | 0.1056651771068573 / 0.126679465174675 | — |
| mAP | 0.10723802951240703 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.6515450361604207 | 0.7197692307692307 | 0.47012295081967215 | 0.33948019801980195 |

## Pengamatan
- Kriteria smoke §10.3 terpenuhi: training jalan di GPU dengan AMP, semua kunci `metrics.json` ada, AUROC ke-14 label terhitung (tidak ada NaN).
- Durasi 0,61 menit per epoch (train + val) untuk 1.478 citra train → estimasi run penuh (73.901 citra) ±30 menit per epoch, ±5 jam untuk 10 epoch tanpa early stopping (masih di bawah batas 12 jam sesi Kaggle).
- Angka metrik tidak bermakna (subset 2%, 1 epoch): mAUROC_U 0,545 dengan CI [0,471; 0,624] overlap 0,5. Hernia 0,139 dan Fibrosis 0,339 berasal dari sangat sedikit positif di subset test.
- Red flags: best_epoch = 1 = epoch maksimum (wajar untuk smoke); val vs test mAUROC_S selisih 0,024 (< 0,03); tidak ada error/nan/warn di `log.txt`.

- Re-smoke setelah perbaikan shuffle (F05), metrik (F09), dan flag centering (F06): S/U/H identik dengan run awal (0,523 / 0,545 / 0,534), sesuai harapan karena split `train` memang sudah di-shuffle dan centering default off. Kunci baru `gzsl_at_k_findings` ada (k2 P 0,130 vs overall lebih rendah).
- Kernel yang sama juga menjalankan smoke E01c (`center_emb: true`; S 0,547 / U 0,502 / H 0,524; loss epoch 1 0,689 ≈ ln 2, karena cos awal ≈ 0 sehingga logit ≈ bias; perhatikan kecepatan konvergensi di run penuh) dan E08 (train_full 1.564 / val_full 168 citra; S 0,546 / U 0,578 / H 0,562). Ketiganya tanpa NaN AUROC.

## Masalah & penyimpangan
- Run pertama: AUROC Hernia NaN karena subset 2% test (512 citra) tidak memuat positif Hernia. Diperbaiki di commit `06a6a7f` (`CXRDataset` dengan `frac < 1` menambah 1 citra positif untuk label yang kosong); run ini adalah run ulang setelah perbaikan.
- Kernel memakai T4×2, tetapi `train.py` hanya memakai 1 GPU.

## Implikasi untuk eksperimen berikutnya
- Pipeline siap untuk run penuh E01–E09; anggota bisa menjalankan smoke P01–P03 dengan `--set frac=0.02 epochs=1`.
- Anggarkan ±5 jam GPU per run penuh; jika terlalu lambat, naikkan `num_workers` (bottleneck kemungkinan dataloader).

## Catatan untuk laporan
- Smoke test 2% data, 1 epoch di Tesla T4: 0,61 menit per epoch; pipeline menghasilkan semua metrik untuk 14 penyakit.
