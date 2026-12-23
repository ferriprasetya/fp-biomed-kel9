# I01_imgonly_asl_densenet121_s43

I01: Image-only seen-only baseline (DenseNet-121, ASL, seed 43).

Pelaksana Seifeldein Akbar (5054241032), 23 Desember 2026. Kaggle, CUDA, AMP, batch 64. Training berlangsung 46.76 menit dengan total waktu 48.9 min. Checkpoint terbaik epoch 5, early stopping setelah dua epoch tanpa perbaikan.

DenseNet-121 pralatih ImageNet menghasilkan 1.024 fitur yang dipetakan ke 10 logit kelas seen melalui linear head. Training memakai split train (73.901 citra), pemilihan checkpoint memakai mAUROC_S pada split val (7.904 citra), dan evaluasi memakai 25.596 citra test. Loss ASL dan hiperparameter mengikuti E02. Nilai NaN mengisi kolom skor unseen dalam berkas NPY.

[Konfigurasi](../../../results/I01_imgonly_asl_densenet121_s43/config.yaml) | [Log](../../../results/I01_imgonly_asl_densenet121_s43/log.txt) | [Notebook](../../../notebooks/seif/kaggle_I01.ipynb)

## Hasil utama

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8354 | - |
| mAUROC_S | 0.7907 | [0.7849, 0.7961] |
| mAUROC_U | N/A | N/A |
| H | N/A | N/A |

Interval kepercayaan memakai 1.000 resample bootstrap citra test. Seluruh prediksi dan metrik hasil telah diverifikasi terhadap split repo.

Checkpoint telah dipulihkan ke `checkpoints/I01_imgonly_asl_densenet121_s43/best.pt` (SHA-256 `9a22648599ac926f870101690f1fbf58a273651ab480c9d5f3e8edfbb0394e6b`). URL Kaggle Dataset menunggu pengunggahan checkpoint; checkpoint_link.txt mencatat lokasi asli pada sesi Kaggle.

[Metrik lengkap](../../../results/I01_imgonly_asl_densenet121_s43/metrics.json).
