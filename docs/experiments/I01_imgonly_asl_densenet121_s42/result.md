# I01_imgonly_asl_densenet121_s42

I01: Image-only seen-only baseline (DenseNet-121, ASL, seed 42).

Pelaksana Seifeldein Akbar (5054241032), 23 Desember 2026. Kaggle, CUDA, AMP, batch 64. Training berlangsung 103.71 menit dengan total waktu 124.6 min. Checkpoint terbaik epoch 5, early stopping setelah dua epoch tanpa perbaikan.

DenseNet-121 pralatih ImageNet menghasilkan 1.024 fitur yang dipetakan ke 10 logit kelas seen melalui linear head. Training memakai split train (73.901 citra), pemilihan checkpoint memakai mAUROC_S pada split val (7.904 citra), dan evaluasi memakai 25.596 citra test. Loss ASL dan hiperparameter mengikuti E02. Nilai NaN mengisi kolom skor unseen dalam berkas NPY.

[Konfigurasi](../../../results/I01_imgonly_asl_densenet121_s42/config.yaml) | [Log](../../../results/I01_imgonly_asl_densenet121_s42/log.txt) | [Notebook](../../../notebooks/seif/kaggle_I01.ipynb)

## Hasil utama

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8340 | - |
| mAUROC_S | 0.7935 | [0.7885, 0.7982] |
| mAUROC_U | N/A | N/A |
| H | N/A | N/A |

Interval kepercayaan memakai 1.000 resample bootstrap citra test. Seluruh prediksi dan metrik hasil telah diverifikasi terhadap split repo.

Checkpoint telah dipulihkan ke `checkpoints/I01_imgonly_asl_densenet121_s42/best.pt` (SHA-256 `9716c0f0d9d5fa40641f2e68ec56dcbf92c59b794fc8bfb98f34779192d244ad`). URL Kaggle Dataset menunggu pengunggahan checkpoint; checkpoint_link.txt mencatat lokasi asli pada sesi Kaggle.

[Metrik lengkap](../../../results/I01_imgonly_asl_densenet121_s42/metrics.json).

## Analisis tiga seed I01

Rata-rata dan simpangan baku sampel dihitung dari metrik tanpa pembulatan.

| Seed | val mAUROC_S | test mAUROC_S |
|---:|---:|---:|
| 42 | 0.8340 | 0.7935 |
| 43 | 0.8354 | 0.7907 |
| 44 | 0.8364 | 0.7909 |
| Rata-rata ? SD | 0.8352 ? 0.0012 | 0.7917 ? 0.0015 |
