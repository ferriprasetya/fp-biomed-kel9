# F3_T1_asl_xattn_s42

F3: Spatial Cross-Attention (`DenseNet-121`, T1, ASL, `kv_projection: separate`, seed 42).

Pelaksana: Ferri Adi Prasetya, 23 Desember 2026. Training di Google Colab (NVIDIA L4, CUDA AMP, batch 64, commit `5590099`). Smoke test 2% 1 epoch lolos (`0.6 min`). Training penuh 27,63 menit; checkpoint terbaik epoch 5, early stopping epoch 7.

Arsitektur identik dengan `F3_T1_asl_xattn_s44` (`SpatialCrossAttentionModel`, `kv_projection: separate`): 49 token spasial ($7\times 7$) DenseNet-121 sebagai K/V terpisah ($W_k, W_v \to 256$), embedding teks T1 sebagai query ($W_q \to 256$), 4-head attention (dropout 0,2), lalu cosine similarity $\cos(\hat{a}_c, \hat{q}_c)/\tau + b$ ($\tau=0,07$).

[Konfigurasi](../../../results/F3_T1_asl_xattn_s42/config.yaml) · [Log](../../../results/F3_T1_asl_xattn_s42/log.txt) · [Model](../../../common/model.py) · [Metrik lengkap](../../../results/F3_T1_asl_xattn_s42/metrics.json)

## Hasil utama

Interval kepercayaan 95% memakai 1.000 bootstrap resample citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.8299 | - |
| mAUROC_S | 0.7893 | [0.7846, 0.7941] |
| mAUROC_U | 0.5941 | [0.5849, 0.6039] |
| H | 0.6780 | [0.6717, 0.6846] |
| zsl_mAUROC_U | 0.5493 | - |
| mAP | 0.2113 | - |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5253 | 0.6785 | 0.6033 | 0.5693 |

## Catatan singkat

- `mAUROC_S` (0,7893) sedikit melampaui E02 Cosine s42 (0,7869) dan F2 MLP s42 (0,7740), menunjukkan atensi spasial membantu klasifikasi kelas *seen*.
- Namun `mAUROC_U` (0,5941) masih lebih rendah dari E02 Cosine s42 (0,6212), dengan Pneumonia di 0,5253 dan Fibrosis di 0,5693.
