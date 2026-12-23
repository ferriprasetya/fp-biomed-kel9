# E04_T2_asl_densenet121_s43

| Field | Isi |
|---|---|
| Eksperimen | E04 — DenseNet-121 · T2 · ASL · seed 43 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-22 |
| Commit | Tidak tercatat di output Kaggle |
| Config | `configs/fayyazi/E04_T2_asl_densenet121_s43.yaml` → `results/E04_T2_asl_densenet121_s43/config.yaml` |
| Lingkungan | Kaggle, CUDA, AMP. Training 107.31 menit. Epoch terbaik 6. |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e04-t2-asl-densenet121-s43 |

## Tujuan / hipotesis
Mengukur variasi performa E04 antar-seed agar perbandingan teks T1, T2, dan T3 pada ASL (RQ1) mencakup tiga pengulangan sesuai [ADR-04](../../plan/11_adr_revisi_pasca_demo.md).

## Perubahan vs run pembanding
Dibanding [E04 seed 42](../E04_T2_asl_densenet121_s42/result.md), hanya `seed` dan `run_id` yang berubah di konfigurasi. Log mencatat 73.901 citra train, 7.904 validasi, dan 25.596 test.

## Hasil utama (test, dari `metrics.json`)

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8192 | — |
| mAUROC_S | 0.7755 | [0.7694, 0.7812] |
| mAUROC_U | 0.5659 | [0.5564, 0.5768] |
| H | 0.6543 | [0.6472, 0.6624] |
| ZSL mAUROC_U | 0.6270 | — |
| GZSL@k2 F1 / @k3 F1 | 0.3194 / 0.2820 | — |
| mAP | 0.2070 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5395 | 0.5137 | 0.6567 | 0.5538 |

## Pengamatan
- Selisih terhadap seed 42 pada test adalah mAUROC_S -0.0041, mAUROC_U +0.0042, H +0.0013.
- Emphysema turun 0.0319 dari seed 42, sedangkan tiga label unseen lainnya naik.
- mAUROC_S validasi mencapai puncak pada epoch 6. Training berhenti pada epoch 8 setelah dua epoch tanpa perbaikan.

## Masalah & penyimpangan
Log tidak mencatat error. mAUROC_S validasi melebihi nilai test sebesar 0.0437, melampaui ambang perhatian 0.03.

## Implikasi untuk eksperimen berikutnya
Bandingkan E04 dengan E02 dan E06 menggunakan rata-rata dan simpangan baku pada seed 42, 43, dan 44.

## Catatan untuk laporan
Pada tiga seed, E04 memperoleh mAUROC_S 0.7769 ± 0.0024, mAUROC_U 0.5728 ± 0.0157, H 0.6593 ± 0.0098 (rata-rata ± simpangan baku sampel). Variasi mAUROC_U antar-seed lebih besar daripada variasi mAUROC_S.
