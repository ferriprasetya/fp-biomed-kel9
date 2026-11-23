# E04_T2_asl_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E04 — DenseNet-121 · T2 · ASL · seed 42 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-11-23 |
| Commit | Belum dicatat |
| Config | `configs/fayyazi/E04_T2_asl_densenet121_s42.yaml` → `results/E04_T2_asl_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle, CUDA, AMP; train_time_min 93.08; best_epoch 7 (early stopping pada epoch 9) |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e04-t2-asl-densenet121-s42 |

## Tujuan / hipotesis
Menjawab RQ2: menguji ASL dibanding BCE pada setting T2 yang sama. Hipotesis H3 memperkirakan ASL setidaknya menyamai BCE pada AUROC seen dan unseen.

## Perubahan vs run pembanding
Pembanding utama E03 (`E03_T2_bce_densenet121_s42`). E04 berbeda hanya pada loss (ASL menggantikan BCE); backbone DenseNet-121, teks T2, seed 42, split, dan hiperparameter lain sama.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pemilihan model) | 0.8309786506971883 | — |
| mAUROC_S | 0.7796190882986618 | [0.7735909739764587, 0.7855136620459814] |
| mAUROC_U | 0.5617787079138825 | [0.552433454309143, 0.5730234371480014] |
| H | 0.6530104721001413 | [0.6459046388252453, 0.6606960978246919] |
| ZSL mAUROC_U | 0.6186700343327846 | — |
| GZSL@k2 F1 / @k3 F1 | 0.31540724635124207 / 0.2795599699020386 | — |
| mAP | 0.21608965566553878 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.524776111829286 | 0.4845094415480699 | 0.6885551553539442 | 0.5492741229242301 |

## Pengamatan
- Dibanding E03, mAUROC_S naik 0.0795 (0.7001 → 0.7796), mAUROC_U naik 0.0254 (0.5364 → 0.5618), dan H naik 0.0456 (0.6074 → 0.6530). Perbandingan ini mengubah loss saja.
- CI 95% mAUROC_U masing-masing run tidak tumpang tindih (E03: 0.5260–0.5474; E04: 0.5524–0.5730). Paired bootstrap antarrun belum tersedia, jadi jangan menyebut selisih sebagai signifikan secara statistik.
- Di antara label unseen, Emphysema tertinggi (0.6886); Edema terendah (0.4845), sedikit di bawah acak.
- Val mAUROC_S 0.8310 dan test mAUROC_S 0.7796 berselisih 0.0514, melewati red flag >0.03 pada panduan analisis repo. Best epoch 7; training berhenti di epoch 9 karena patience 2.

## Masalah & penyimpangan
- Tidak ada error training pada `log.txt`. Pemeriksaan keberadaan seluruh file gambar satu per satu dilewati di notebook karena lambat pada mount Kaggle; citra dibuka normal oleh DataLoader.
- Log mencatat total 108.2 menit; `metrics.json` mencatat `train_time_min` 93.08 (timer training sebelum evaluasi akhir).

## Implikasi untuk eksperimen berikutnya
Pada run T2, ASL menghasilkan mAUROC seen, unseen, dan H lebih tinggi daripada BCE. Hasil ini mendukung H3 untuk perbandingan E04–E03, tetapi selisih validation–test dan belum adanya paired bootstrap harus dibahas. Gunakan hasil penuh E01–E06 sebelum menyimpulkan pilihan teks/loss untuk E10–E13.

## Catatan untuk laporan
Dengan DenseNet-121 dan definisi ontologi T2, E04 (ASL) memperoleh test mAUROC-U 0.5618 (95% CI 0.5524–0.5730), dibanding E03 (BCE) 0.5364; H meningkat dari 0.6074 menjadi 0.6530. Edema tetap sulit dikenali (AUROC 0.4845), sedangkan Emphysema tertinggi (0.6886). Perbandingan inferensial berpasangan belum dilakukan.
