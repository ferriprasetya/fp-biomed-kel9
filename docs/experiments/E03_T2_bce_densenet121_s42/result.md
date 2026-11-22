# E03_T2_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E03 — DenseNet-121 · T2 · BCE · seed 42 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-11-22 |
| Commit | Belum dicatat |
| Config | `configs/fayyazi/E03_T2_bce_densenet121_s42.yaml` → `results/E03_T2_bce_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle, CUDA, AMP; train_time_min 82.09; best_epoch 8 (10 epoch dijalankan) |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e03-t2-bce-densenet121-s42 |

## Tujuan / hipotesis
Menjawab RQ1/H2: menguji apakah definisi ontologi klinis T2 memberi performa zero-shot pada penyakit unseen di atas baseline teks nama label T1. Harapan awal: mAUROC-U T2 lebih tinggi daripada T1.

## Perubahan vs run pembanding
Baseline acak E09 (seed 42): test mAUROC-S 0.5003, mAUROC-U 0.4867, H 0.4934. E03 memakai DenseNet-121, embedding T2, dan BCE; E09 tidak melatih model. Belum ada pembanding T1 penuh di berkas hasil yang tersedia.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.7698948508691837 | — |
| mAUROC_S | 0.7000812065360303 | [0.6927414363750428, 0.7067902757970681] |
| mAUROC_U | 0.5363597721774814 | [0.5260478155358868, 0.5473675948881372] |
| H | 0.607381028141102 | [0.599872562063715, 0.6149914664254202] |
| ZSL mAUROC_U | 0.5701903381992761 | — |
| GZSL@k2 F1 / @k3 F1 | 0.3208796977996826 / 0.27651581168174744 | — |
| mAP | 0.1769909359952997 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.5399061473674617 | 0.5411759073734673 | 0.5679728743934449 | 0.4963841595755518 |

## Pengamatan
- Test mAUROC-U 0.5364 lebih tinggi daripada baseline acak E09 (0.4867); CI 95% E03 [0.5260, 0.5474] juga di atas 0.5.
- AUROC unseen tertinggi adalah Emphysema (0.5680); Fibrosis (0.4964) masih sekitar acak.
- Val mAUROC-S 0.7699 dan test mAUROC-S 0.7001 berselisih 0.0698. Ini red flag generalisasi menurut ambang >0.03 di panduan analisis repo; perlu disebut saat interpretasi.
- Best epoch 8 dari maksimum 10; training berhenti pada epoch 10 karena patience 2. Tidak ada error yang tercantum pada log.

## Masalah & penyimpangan
- Run penuh mengikuti config E03. Notebook melewati pemeriksaan keberadaan semua file satu per satu (`check_files=False`) karena pemeriksaan tersebut sangat lambat pada mount Kaggle; pembacaan aktual file tetap terjadi saat DataLoader memuat citra. Smoke test sebelumnya berhasil.
- Waktu epoch pertama 25.32 menit, berikutnya sekitar 6.3 menit; log total 97.6 menit mencakup evaluasi, sementara `train_time_min` di metrics.json adalah 82.09 menit.

## Implikasi untuk eksperimen berikutnya
E03 memberi sinyal mAUROC-U di atas acak, tetapi Fibrosis belum melampauinya dan ada selisih validation–test pada seen. Jangan menyimpulkan T2 lebih baik daripada T1 sebelum E01 selesai dan perbandingan dilakukan; lanjutkan E04 sesuai rencana, lalu bandingkan eksperimen penuh.

## Catatan untuk laporan
Pada eksperimen E03, DenseNet-121 dengan definisi ontologi T2 dan BCE mencapai test mAUROC-U 0.5364 (95% CI 0.5260–0.5474), di atas baseline acak 0.4867; namun performa berbeda antarlabel dan AUROC Fibrosis 0.4964. Selisih val dan test mAUROC-S sebesar 0.0698 perlu diperhatikan.
