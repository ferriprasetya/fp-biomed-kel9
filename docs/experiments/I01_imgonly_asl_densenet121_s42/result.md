# I01_imgonly_asl_densenet121_s42

I01: Image-only seen-only baseline (DenseNet-121, ASL, seed 42).

Pelaksana Seifeldein Akbar (5054241032), 23 Desember 2026. Kaggle, CUDA, AMP, batch 64. Training berlangsung 103,71 menit dengan total waktu 124,6 menit. Checkpoint terbaik epoch 5, early stopping epoch 7.

DenseNet-121 pralatih ImageNet menghasilkan 1.024 fitur yang dipetakan ke 10 logit kelas seen melalui linear head. Training memakai split train (73.901 citra), pemilihan checkpoint memakai mAUROC_S pada split val (7.904 citra), dan evaluasi memakai 25.596 citra test. Loss ASL dan hiperparameter mengikuti E02. Model menghasilkan probabilitas untuk sepuluh penyakit seen, dengan nilai NaN pada kolom skor unseen dalam berkas NPY.

[Konfigurasi](../../../results/I01_imgonly_asl_densenet121_s42/config.yaml) ? [Log](../../../results/I01_imgonly_asl_densenet121_s42/log.txt) ? [Notebook](../../../notebooks/seif/kaggle_I01.ipynb)

## Hasil utama

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8340 | - |
| mAUROC_S | 0.7935 | [0.7885, 0.7982] |
| mAUROC_U | N/A | N/A |
| H | N/A | N/A |

Interval kepercayaan memakai 1.000 resample bootstrap citra test. Seluruh prediksi dan metrik hasil telah diverifikasi terhadap split repo. Hasil ini adalah satu seed, sehingga agregasi I01 menunggu hasil seed 43 dan 44.

Checkpoint_link.txt mencatat path asli di Kaggle. Bobot checkpoint dan URL Kaggle Dataset belum tersedia pada artefak yang dipulihkan.

[Metrik lengkap](../../../results/I01_imgonly_asl_densenet121_s42/metrics.json).
