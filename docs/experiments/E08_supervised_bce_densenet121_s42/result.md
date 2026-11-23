# E08_supervised_bce_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | E08 — DenseNet-121 · supervised 14 label (tanpa teks) · BCE · seed 42 |
| Pelaksana | Seifeldein Akbar |
| Tanggal | 2026-11-23 |
| Commit | `f4f8624` (clone bersih di Kaggle) |
| Config | `configs/seif/E08_supervised_bce_densenet121_s42.yaml` → `results/E08_supervised_bce_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle, GPU T4 x2 (dipakai 1), AMP; train_time_min 64.6 (log total 74.0 menit termasuk evaluasi); best_epoch 4; early stopping di epoch 6 (patience 2) |
| Checkpoint | https://www.kaggle.com/datasets/seifeldeinakbar/e08-supervised-bce-densenet121-s42 |

## Tujuan / hipotesis
Upper bound untuk RQ4 (seberapa jauh zero-shot dari supervised penuh). Model melihat label 14 kelas termasuk 4 unseen
(`train_full` / `val_full`), jadi **bukan** ZSL dan tidak ikut pemilihan config (§10.4). Hipotesis terkait H5: model
zero-shot terbaik tetap di bawah supervised penuh pada penyakit unseen.
(dicatat setelah hasil — bukan pre-registration)

## Perubahan vs run pembanding
Bukan perbandingan satu variabel. Dibandingkan dengan run ZSL di `summary.md`: E09 acak (U 0.487, H 0.493), E03
(DenseNet-121 · T2 · BCE: U 0.536, H 0.607), E04 (DenseNet-121 · T2 · ASL: U 0.562, H 0.653), E07 (ResNet50 · T1 · BCE:
U 0.540, H 0.621). Perbedaan dengan run ZSL DenseNet-121: kepala klasifikasi linear 14 kelas (bukan cosine similarity ke
embedding teks), data train/val tanpa filter unseen.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S (pada `val_full`) | 0.8400490711124917 | — |
| mAUROC_S | 0.7956647555600387 | [0.7900538286052616, 0.8010518550596085] |
| mAUROC_U | 0.813728693662581 | [0.8050969191053851, 0.8224652992626819] |
| H | 0.804595349195643 | [0.7996208408006589, 0.8096703268397303] |
| ZSL mAUROC_U | 0.7506065730983357 | — |
| GZSL@k2 F1 / @k3 F1 | 0.35693642497062683 / 0.3398069441318512 | — |
| GZSL@k2 F1 / @k3 F1 (findings) | 0.4781282842159271 / 0.47622519731521606 | — |
| mAP | 0.26140997579808245 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---:|---:|---:|---:|
| 0.7093508275868919 | 0.8406200736831843 | 0.8915165979078536 | 0.8134272754723946 |

## Pengamatan
- **H5: didukung (sementara).** mAUROC_U supervised 0.814 (CI 0.805–0.822) jauh di atas run ZSL terbaik sejauh ini di
  `summary.md`, E04 dengan U 0.562; selisih ±0.25. E01, E05, E06 belum selesai, jadi kesimpulan dikunci setelah semua ada.
- Celah terbesar ada di Emphysema (0.892) dan Fibrosis (0.813): keduanya < 0,5 di E07 dan < 0,57 di E03. Pneumonia paling
  sulit bahkan untuk supervised (0.709).
- mAUROC_S supervised 0.796 juga di atas run ZSL (E04 0.780, E07 0.732, E03 0.700), jadi kepala linear 14 kelas tidak
  mengorbankan kelas seen.
- H 0.805 menjadi batas atas; E09 (0.493) batas bawah. Posisi run ZSL: E04 0.653, E07 0.621, E03 0.607.
- Kurva training: val mAUROC_S naik sampai epoch 4 (0.8400), lalu 0.8335 dan 0.8352; lr turun ke 1e-5 di epoch 6 sebelum
  early stopping. best_epoch bukan 1 dan bukan epoch maksimum.

## Masalah & penyimpangan
- **Red flag:** selisih val–test mAUROC_S 0.8400 − 0.7957 = 0.044 (> 0,03). Pola yang sama muncul di semua run penuh
  (E03 0.070, E07 0.057, E04 0.051), sehingga kemungkinan sifat split val vs test resmi NIH, bukan khas E08.
- Val E08 dihitung pada `val_full`, berbeda dari `val` run ZSL; val mAUROC_S E08 tidak dibandingkan langsung dengan run lain.
- Output notebook Kaggle sudah tertaut ke dataset E07, jadi checkpoint E08 diunggah manual (`best.pt` + zip hasil) sebagai
  Kaggle Dataset baru. Grep `error|nan|warn` pada `log.txt`: tidak ada temuan.

## Implikasi untuk eksperimen berikutnya
- Gunakan E08 sebagai upper bound di tabel utama dan grafik per penyakit (A08); laporkan selisih U run ZSL terbaik terhadap
  E08 per label unseen.
- Selisih val–test yang konsisten di semua run perlu disebut sekali di laporan sebagai karakteristik split, bukan per run.

## Catatan untuk laporan
- Model supervised penuh (DenseNet-121, 14 label) mencapai test mAUROC pada 4 penyakit unseen 0.814 (95% CI 0.805–0.822),
  sedangkan model zero-shot terbaik sejauh ini (E04) 0.562; jarak terbesar ada pada Emphysema dan Fibrosis.
