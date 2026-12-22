# F2_T1_asl_mlp_s44

| Field | Isi |
|---|---|
| Eksperimen | F2 — DenseNet-121 · T1 · ASL · seed 44 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-22 |
| Commit | Tidak tercatat di output Kaggle |
| Config | [YAML seed 44](../../../configs/fayyazi/F2_T1_asl_mlp_s44.yaml) → [Konfigurasi aktual](../../../results/F2_T1_asl_mlp_s44/config.yaml) |
| Implementasi | [Notebook F2](../../../notebooks/fayyazi/f2-biomed.ipynb) · [Model](../../../common/model.py) |
| Lingkungan | Kaggle, CUDA, AMP. Training 110.17 menit. Epoch terbaik 7. [Log](../../../results/F2_T1_asl_mlp_s44/log.txt) |
| Checkpoint | [Bobot model](https://www.kaggle.com/datasets/akmalfayyazi/f2-t1-asl-mlp-s44) |

## Tujuan
Menguji apakah interaksi fitur citra dan teks melalui MLP membantu generalisasi ke empat kelas *unseen*. Sesuai [ADR-01 dan ADR-04](../../plan/11_adr_revisi_pasca_demo.md), F2 memakai DenseNet-121, teks T1, ASL, dan hiperparameter training yang sama dengan E02.

## Metode dan pembanding
F2 mengganti kemiripan kosinus E02 dengan MLP yang dipakai bersama untuk semua kelas. Proyeksi citra dan teks masing-masing berdimensi 256. Dua proyeksi itu, hasil kali per elemen, dan selisih absolutnya membentuk masukan 1.024 dimensi. MLP 1.024 → 256 → 1 menghasilkan satu logit per kelas. ASL hanya menghitung 10 kelas *seen*.

Training memakai 73.901 citra. Pemilihan checkpoint memakai mAUROC_S pada 7.904 citra validasi. Evaluasi akhir memakai 25.596 citra test.

## Hasil utama
Nilai dari [metrics.json](../../../results/F2_T1_asl_mlp_s44/metrics.json). Interval kepercayaan 95% dihitung dengan 1.000 pengulangan bootstrap per citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8308 | — |
| mAUROC_S | 0.7811 | [0.7762, 0.7859] |
| mAUROC_U | 0.5919 | [0.5828, 0.6024] |
| H | 0.6734 | [0.6671, 0.6807] |
| ZSL mAUROC_U | 0.5470 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2712 / 0.2743 | — |
| mAP | 0.2046 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5393 | 0.6823 | 0.5934 | 0.5525 |

## Pengamatan
- Selisih terhadap [F2 seed 42](../F2_T1_asl_mlp_s42/result.md) pada test adalah mAUROC_S +0.0073, mAUROC_U +0.0051, H +0.0060.
- Edema mencapai AUROC 0.6823, sedangkan Emphysema turun dibanding F2 seed 42. AUROC Pneumonia berubah sebesar +0.0372 dan Emphysema sebesar -0.0341.
- mAUROC_S validasi mencapai puncak pada epoch 7. Training berhenti pada epoch 9 setelah dua epoch tanpa perbaikan.

## Masalah dan keterbatasan
mAUROC_S validasi melebihi hasil test sebesar 0.0497, di atas ambang perhatian 0.03. Log tidak mencatat kegagalan training.

## Analisis tiga seed F2
Rata-rata dan simpangan baku sampel dihitung dari nilai sebelum pembulatan. H dirata-ratakan dari H setiap seed.

| Seed | mAUROC_S | mAUROC_U | H |
|---|---:|---:|---:|
| [42](../F2_T1_asl_mlp_s42/result.md) | 0.7738 | 0.5868 | 0.6674 |
| [43](../F2_T1_asl_mlp_s43/result.md) | 0.7822 | 0.6023 | 0.6805 |
| 44 | 0.7811 | 0.5919 | 0.6734 |
| **Rata-rata ± SD** | 0.7790 ± 0.0046 | 0.5936 ± 0.0079 | 0.6738 ± 0.0066 |

## Catatan untuk laporan
Variasi antar-seed lebih besar pada kelas *unseen*. Di antara empat kelas tersebut, Pneumonia memiliki rentang AUROC terlebar (0.5021–0.5720). Edema mencatat AUROC tertinggi di ketiga seed.

Untuk seed 42, H F2 lebih rendah 0.0269 daripada H E02. Perbandingan fusion lintas seed memerlukan hasil E02 seed 43 dan 44. Selisih pada satu seed belum cukup untuk menyimpulkan keunggulan salah satu metode.
