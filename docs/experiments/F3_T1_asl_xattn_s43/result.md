# F3_T1_asl_xattn_s43

F3: Spatial Cross-Attention (`DenseNet-121`, T1, ASL, `kv_projection: separate`, seed 43).

Pelaksana: Ferri Adi Prasetya, 23 Desember 2026. Training di Google Colab (NVIDIA L4, CUDA AMP, batch 64, commit `5590099`). Smoke test 2% 1 epoch lolos. Training penuh 27,62 menit; checkpoint terbaik epoch 5, early stopping epoch 7.

[Konfigurasi](../../../results/F3_T1_asl_xattn_s43/config.yaml) · [Log](../../../results/F3_T1_asl_xattn_s43/log.txt) · [Model](../../../common/model.py) · [Metrik lengkap](../../../results/F3_T1_asl_xattn_s43/metrics.json)

## Hasil utama

Interval kepercayaan 95% memakai 1.000 bootstrap resample citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8368 | - |
| mAUROC_S | 0.7916 | [0.7862, 0.7967] |
| mAUROC_U | 0.6150 | [0.6054, 0.6249] |
| H | 0.6922 | [0.6861, 0.6987] |
| zsl_mAUROC_U | 0.5771 | - |
| mAP | 0.2293 | - |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5129 | 0.6313 | 0.6833 | 0.6323 |

## Agregasi 3 Seed F3 (`s42`, `s43`, `s44` — semua `kv_projection: separate`)

Ketiga seed memakai arsitektur identik (`SpatialCrossAttentionModel`, proyeksi $K/V$ terpisah) dan seluruhnya mencapai `best_epoch = 5`.

| Metrik | s42 | s43 | s44 (Seif) | Mean ± Std (ddof=1) |
|---|---:|---:|---:|---:|
| val mAUROC_S | 0.8299 | 0.8368 | 0.8348 | **0.8339 ± 0.0035** |
| mAUROC_S | 0.7893 | 0.7916 | 0.7851 | **0.7887 ± 0.0033** |
| mAUROC_U | 0.5941 | 0.6150 | 0.5822 | **0.5971 ± 0.0166** |
| H | 0.6780 | 0.6922 | 0.6686 | **0.6796 ± 0.0119** |
| zsl_mAUROC_U | 0.5493 | 0.5771 | 0.5527 | **0.5597 ± 0.0151** |
| mAP | 0.2113 | 0.2293 | 0.2085 | **0.2164 ± 0.0113** |
| Pneumonia (U) | 0.5253 | 0.5129 | 0.4626 | **0.5003 ± 0.0332** |
| Edema (U) | 0.6785 | 0.6313 | 0.6571 | **0.6556 ± 0.0236** |
| Emphysema (U) | 0.6033 | 0.6833 | 0.6023 | **0.6297 ± 0.0465** |
| Fibrosis (U) | 0.5693 | 0.6323 | 0.6068 | **0.6028 ± 0.0317** |

## Ringkasan Analisis F3

- **Seen stabil dan tinggi:** F3 mencapai `mAUROC_S = 0.7887 ± 0.0033`, lebih tinggi dari F2 MLP (`0.7790 ± 0.0046`) maupun E02 Cosine s42 (`0.7869`), serta mendekati baseline Image-Only `I01` (`0.7917 ± 0.0012`).
- **Unseen lebih fluktuatif antar-seed:** `mAUROC_U = 0.5971 ± 0.0166` (std ~2× lebih besar dari F2 `0.0079`), dengan seed 43 mencapai `H = 0.6922` (nyaris menyamai E02 s42 `0.6943`), tetapi rata-rata 3 seed tetap di bawah E02 s42 (`0.6212`) karena Pneumonia berkisar di peluang acak (`0.5003 ± 0.0332`).
- **Implikasi metodologis:** Penambahan kapasitas interaksi spasial membantu diskriminasi kelas *seen*, namun pada 10 kelas *seen* saja proyeksi $W_q, W_k, W_v$ lebih sensitif terhadap inisialisasi untuk transfer ke *unseen* dibanding *cosine similarity* yang lebih terregularisasi.
