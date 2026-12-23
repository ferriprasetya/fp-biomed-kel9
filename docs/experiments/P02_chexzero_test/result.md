# P02_chexzero_test

P02: CheXzero (ViT-B/32, VLP Zero-Shot Transfer MIMIC-CXR pretrained).

Pelaksana Seifeldein Akbar (5054241032), 23 Desember 2026. Inferensi lokal RTX 4060 CUDA, batch 64. Basis repo 6f61822 dengan skrip P02 yang saat itu masih berupa perubahan lokal. Smoke test 8 citra berhasil; inferensi 25.596 citra test selesai dalam 0,81 menit, di luar bootstrap dan persiapan model.

Evaluasi memakai satu checkpoint publik resmi `best_128_0.0002_original_15000_0.859.pt`. Citra NIH 224 x 224 dinormalisasi dengan mean 101,48761 dan std 83,43944 pada skala piksel 0-255 sesuai kode CheXzero. Pasangan prompt T1 positif dan negatif diberi skor cosine, lalu softmax dua skor per kelas. Semua 14 label dievaluasi mengikuti urutan split test tim. Tidak ada pelatihan atau pemilihan checkpoint berdasarkan data NIH.

[Konfigurasi](../../../results/P02_chexzero_test/config.yaml) ? [Log](../../../results/P02_chexzero_test/log.txt) ? [Prompt](../../../results/P02_chexzero_test/prompts.json) ? [Checkpoint resmi](https://drive.google.com/file/d/1bGFF8e--30SLZzDhJAL0qLOLhsq5Ff-7/view)

## Hasil utama

Interval kepercayaan 95% memakai 1.000 bootstrap resample citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| mAUROC_S | 0.7126 | [0.7059, 0.7184] |
| mAUROC_U | 0.6189 | [0.6099, 0.6288] |
| H | 0.6625 | [0.6562, 0.6687] |
| zsl_mAUROC_U | 0.5440 | - |
| mAP | 0.1662 | - |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.6882 | 0.8295 | 0.4835 | 0.4743 |

P02 menggunakan bobot pralatih MIMIC-CXR. Perbandingan dengan model inductive ZSL tim perlu memperhitungkan perbedaan data pralatih, arsitektur dan supervisi. Hasil merupakan transfer satu checkpoint CheXzero.

[Metrik lengkap](../../../results/P02_chexzero_test/metrics.json).
