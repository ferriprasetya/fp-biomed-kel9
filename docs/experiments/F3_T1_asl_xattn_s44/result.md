# F3_T1_asl_xattn_s44

F3: Spatial Cross-Attention (DenseNet-121, T1, ASL, seed 44).

Pelaksana Seifeldein Akbar (5054241032), 23 Desember 2026. Training lokal Windows dengan RTX 4060 CUDA dan AMP, batch 64. Basis repo 6f61822 dengan implementasi F3 yang saat itu masih berupa perubahan lokal. Smoke test berhasil, training 43,05 menit dan total 47,3 menit. Checkpoint terbaik epoch 5, early stopping epoch 7.

F3 memakai 49 token spasial DenseNet-121, proyeksi Q dari embedding teks T1 dan K/V dari fitur citra ke dimensi 256, multi-head attention empat head dan dropout 0,2. Logit adalah cosine similarity keluaran attention dan query dibagi tau 0,07 ditambah bias skalar. Loss ASL menggunakan 10 kelas seen. Pelatihan memakai 73.901 citra, pemilihan checkpoint memakai 7.904 citra validation, dan evaluasi test memakai 25.596 citra.

[Konfigurasi](../../../results/F3_T1_asl_xattn_s44/config.yaml) ? [Log](../../../results/F3_T1_asl_xattn_s44/log.txt) ? [Model](../../../common/model.py)

Checkpoint lokal `checkpoints/F3_T1_asl_xattn_s44/best.pt` (SHA-256 `b7d8117028ca247c1c849f26128ed776279e04b56632cd998d4e9d8234a25895`). URL Kaggle Dataset masih perlu ditambahkan setelah bobot diunggah.

## Hasil utama

Interval kepercayaan 95% memakai 1.000 bootstrap resample citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8348 | - |
| mAUROC_S | 0.7851 | [0.7797, 0.7902] |
| mAUROC_U | 0.5822 | [0.5726, 0.5926] |
| H | 0.6686 | [0.6616, 0.6758] |
| zsl_mAUROC_U | 0.5527 | - |
| mAP | 0.2085 | - |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.4626 | 0.6571 | 0.6023 | 0.6068 |

Hasil seed 44 ini menggunakan proyeksi K dan V terpisah (`kv_projection: separate`). Implementasi F3 tim pada config seed 42 dan 43 menggunakan satu proyeksi K/V bersama. Kedua varian memiliki jumlah parameter serta inisialisasi berbeda. Untuk menghitung rata-rata tiga seed pada arsitektur yang sama, diperlukan seed 44 dengan proyeksi bersama atau seed 42 dan 43 dengan proyeksi terpisah.

[Metrik lengkap](../../../results/F3_T1_asl_xattn_s44/metrics.json).
