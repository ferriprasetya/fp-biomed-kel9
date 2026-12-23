# I01_imgonly_asl_densenet121_s44

I01: Image-only seen-only baseline (DenseNet-121, ASL, seed 44).

Pelaksana Seifeldein Akbar (5054241032), 23 Desember 2026. Kaggle, CUDA, AMP, batch 64. Training berlangsung 46.52 menit dengan total waktu 48.7 min. Checkpoint terbaik epoch 5, early stopping setelah dua epoch tanpa perbaikan.

DenseNet-121 pralatih ImageNet menghasilkan 1.024 fitur yang dipetakan ke 10 logit kelas seen melalui linear head. Training memakai split train (73.901 citra), pemilihan checkpoint memakai mAUROC_S pada split val (7.904 citra), dan evaluasi memakai 25.596 citra test. Loss ASL dan hiperparameter mengikuti E02. Nilai NaN mengisi kolom skor unseen dalam berkas NPY.

[Konfigurasi](../../../results/I01_imgonly_asl_densenet121_s44/config.yaml) | [Log](../../../results/I01_imgonly_asl_densenet121_s44/log.txt) | [Notebook](../../../notebooks/seif/kaggle_I01.ipynb)

## Hasil utama

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8364 | - |
| mAUROC_S | 0.7909 | [0.7852, 0.7962] |
| mAUROC_U | N/A | N/A |
| H | N/A | N/A |

Interval kepercayaan memakai 1.000 resample bootstrap citra test. Seluruh prediksi dan metrik hasil telah diverifikasi terhadap split repo.

Checkpoint telah dipulihkan ke `checkpoints/I01_imgonly_asl_densenet121_s44/best.pt` (SHA-256 `7e9e949a59ee059f68307913053ccad9831ea71e279e36c642b710efc6b34c4e`). URL Kaggle Dataset menunggu pengunggahan checkpoint; checkpoint_link.txt mencatat lokasi asli pada sesi Kaggle.

[Metrik lengkap](../../../results/I01_imgonly_asl_densenet121_s44/metrics.json).
