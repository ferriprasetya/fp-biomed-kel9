# E04_T2_asl_densenet121_s44

| Field | Isi |
|---|---|
| Eksperimen | E04 — DenseNet-121 · T2 · ASL · seed 44 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-22 |
| Commit | Tidak tercatat di output Kaggle |
| Config | `configs/fayyazi/E04_T2_asl_densenet121_s44.yaml` → `results/E04_T2_asl_densenet121_s44/config.yaml` |
| Lingkungan | Kaggle, CUDA, AMP. Training 107.99 menit. Epoch terbaik 7. |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e04-seed-44 |

## Tujuan / hipotesis
Mengukur variasi performa E04 antar-seed agar perbandingan teks T1, T2, dan T3 pada ASL (RQ1) mencakup tiga pengulangan sesuai [ADR-04](../../plan/11_adr_revisi_pasca_demo.md).

## Perubahan vs run pembanding
Dibanding [E04 seed 42](../E04_T2_asl_densenet121_s42/result.md), hanya `seed` dan `run_id` yang berubah di konfigurasi. Log mencatat 73.901 citra train, 7.904 validasi, dan 25.596 test.

## Hasil utama (test, dari `metrics.json`)

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8242 | — |
| mAUROC_S | 0.7755 | [0.7691, 0.7819] |
| mAUROC_U | 0.5908 | [0.5811, 0.6018] |
| H | 0.6707 | [0.6637, 0.6779] |
| ZSL mAUROC_U | 0.6134 | — |
| GZSL@k2 F1 / @k3 F1 | 0.3187 / 0.2822 | — |
| mAP | 0.2137 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5757 | 0.5023 | 0.7198 | 0.5655 |

## Pengamatan
- Selisih terhadap seed 42 pada test adalah mAUROC_S -0.0041, mAUROC_U +0.0290, H +0.0177.
- Keempat label unseen naik dari seed 42. Kenaikan terbesar terjadi pada Pneumonia (+0.0509).
- mAUROC_S validasi mencapai puncak pada epoch 7. Training berhenti pada epoch 9 setelah dua epoch tanpa perbaikan.

## Masalah & penyimpangan
Log tidak mencatat error. mAUROC_S validasi melebihi nilai test sebesar 0.0487, melampaui ambang perhatian 0.03.

## Implikasi untuk eksperimen berikutnya
Bandingkan E04 dengan E02 dan E06 menggunakan rata-rata dan simpangan baku pada seed 42, 43, dan 44.

## Catatan untuk laporan
Pada tiga seed, E04 memperoleh mAUROC_S 0.7769 ± 0.0024, mAUROC_U 0.5728 ± 0.0157, H 0.6593 ± 0.0098 (rata-rata ± simpangan baku sampel). Variasi mAUROC_U antar-seed lebih besar daripada variasi mAUROC_S.
