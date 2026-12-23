# F2_T1_asl_mlp_s42

| Field | Isi |
|---|---|
| Eksperimen | F2 — DenseNet-121 · T1 · ASL · seed 42 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-22 |
| Commit | Tidak tercatat di output Kaggle |
| Config | [YAML seed 42](../../../configs/fayyazi/F2_T1_asl_mlp_s42.yaml) → [Konfigurasi aktual](../../../results/F2_T1_asl_mlp_s42/config.yaml) |
| Implementasi | [Notebook F2](../../../notebooks/fayyazi/f2-biomed.ipynb) · [Model](../../../common/model.py) |
| Lingkungan | Kaggle, CUDA, AMP. Training 111.90 menit. Epoch terbaik 8. [Log](../../../results/F2_T1_asl_mlp_s42/log.txt) |
| Checkpoint | [Bobot model](https://www.kaggle.com/datasets/akmalfayyazi/f2-t1-asl-mlp-s42) |

## Tujuan
Menguji apakah interaksi fitur citra dan teks melalui MLP membantu generalisasi ke empat kelas *unseen*. Sesuai [ADR-01 dan ADR-04](../../plan/11_adr_revisi_pasca_demo.md), F2 memakai DenseNet-121, teks T1, ASL, dan hiperparameter training yang sama dengan E02.

## Metode dan pembanding
F2 mengganti kemiripan kosinus E02 dengan MLP yang dipakai bersama untuk semua kelas. Proyeksi citra dan teks masing-masing berdimensi 256. Dua proyeksi itu, hasil kali per elemen, dan selisih absolutnya membentuk masukan 1.024 dimensi. MLP 1.024 → 256 → 1 menghasilkan satu logit per kelas. ASL hanya menghitung 10 kelas *seen*.

Training memakai 73.901 citra. Pemilihan checkpoint memakai mAUROC_S pada 7.904 citra validasi. Evaluasi akhir memakai 25.596 citra test.

## Hasil utama
Nilai dari [metrics.json](../../../results/F2_T1_asl_mlp_s42/metrics.json). Interval kepercayaan 95% dihitung dengan 1.000 pengulangan bootstrap per citra test.

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8260 | — |
| mAUROC_S | 0.7738 | [0.7679, 0.7791] |
| mAUROC_U | 0.5868 | [0.5776, 0.5964] |
| H | 0.6674 | [0.6610, 0.6743] |
| ZSL mAUROC_U | 0.5442 | — |
| GZSL@k2 F1 / @k3 F1 | 0.2657 / 0.2658 | — |
| mAP | 0.2074 | — |

## AUROC per label unseen

| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5021 | 0.6573 | 0.6275 | 0.5602 |

## Pengamatan
- Selisih terhadap [E02 seed 42](../E02_T1_asl_densenet121_s42/result.md) pada test adalah mAUROC_S -0.0131, mAUROC_U -0.0344, H -0.0269.
- Dibanding E02 seed 42, AUROC Edema naik tetapi tiga label unseen lainnya turun. AUROC Pneumonia berubah sebesar -0.0412 dan Emphysema sebesar -0.0393.
- mAUROC_S validasi mencapai puncak pada epoch 8. Training berhenti pada epoch 10 setelah dua epoch tanpa perbaikan.

## Masalah dan keterbatasan
mAUROC_S validasi melebihi hasil test sebesar 0.0523, di atas ambang perhatian 0.03. Log tidak mencatat kegagalan training.

## Analisis tiga seed F2
Rata-rata dan simpangan baku sampel dihitung dari nilai sebelum pembulatan. H dirata-ratakan dari H setiap seed.

| Seed | mAUROC_S | mAUROC_U | H |
|---|---:|---:|---:|
| 42 | 0.7738 | 0.5868 | 0.6674 |
| [43](../F2_T1_asl_mlp_s43/result.md) | 0.7822 | 0.6023 | 0.6805 |
| [44](../F2_T1_asl_mlp_s44/result.md) | 0.7811 | 0.5919 | 0.6734 |
| **Rata-rata ± SD** | 0.7790 ± 0.0046 | 0.5936 ± 0.0079 | 0.6738 ± 0.0066 |

## Catatan untuk laporan
Variasi antar-seed lebih besar pada kelas *unseen*. Di antara empat kelas tersebut, Pneumonia memiliki rentang AUROC terlebar (0.5021–0.5720). Edema mencatat AUROC tertinggi di ketiga seed.

Untuk seed 42, H F2 lebih rendah 0.0269 daripada H E02. Perbandingan fusion lintas seed memerlukan hasil E02 seed 43 dan 44. Selisih pada satu seed belum cukup untuk menyimpulkan keunggulan salah satu metode.
