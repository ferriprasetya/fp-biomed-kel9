# B2_hayat_s42

| Field | Isi |
|---|---|
| Eksperimen | B2 — kode resmi Hayat dkk. (CXR-ML-GZSL), DenseNet-121 + BioBERT nama label, **dilatih ulang** dengan split per pasien proyek, seed 42 |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-09 |
| Commit | Revisi aktual belum tercatat. Acuan B1 memakai nyuad-cai/CXR-ML-GZSL@01ed953 dan [patch kompatibilitas](../B1a_hayat_released/hayat_patch.diff) |
| Config | tidak ada di `configs/` (di luar pipeline training `common/`); `--pretrained --epochs 40 --lr 1e-4 --beta-rank 1 --beta-map 0.01 --beta-con 0.01 --neg-penalty 0.20`, batch 8 → `results/B2_hayat_s42/config.yaml` |
| Lingkungan | Kaggle, notebook b2-biomed, 370,54 menit termasuk persiapan dan evaluasi, 39 epoch |
| Checkpoint | [Kaggle Dataset](https://www.kaggle.com/datasets/akmalfayyazi/b2-best-checkpoint), (`best_auroc_checkpoint.pth.tar`, epoch 37) |

## Tujuan / hipotesis

(dicatat setelah hasil — bukan pre-registration.) §10.1/§10.2: menilai kemampuan model Hayat mengenali empat penyakit unseen ketika pasien train, validation, dan test dipisahkan. Sesuai §10.2, B1b menjadi acuan reproduksi dengan split penulis.

## Perubahan vs run pembanding

Pembanding: [B1b_hayat_retrain_s1002](../B1b_hayat_retrain_s1002/result.md) dan angka paper (Tabel 1–2).

Daftar citra berasal dari `splits/{train,val,test}.csv` proyek. Loader Hayat menyaring citra No Finding pada ketiga bagian. B1b memakai split acak, seed 1002 dan batch 16. Kedua run memilih checkpoint berdasarkan rata-rata AUROC seen di validation.

Optimizer Adam (weight decay 1e-5), ReduceLROnPlateau pada val loss. Loss efektif mengikuti implementasi Hayat, yaitu ranking + 0,01 × konsistensi semantik. Alignment dikalikan nol. Evaluasi memakai Resize 256 dan TenCrop 224. Skor B2 disimpan setelah sigmoid atas skor cosine rata-rata.

## Hasil utama (test dengan temuan, dari `metrics.json`)

| Metrik | B2 | CI 95% | B1b | Paper |
|---|---:|---:|---:|---:|
| val mAUROC_S | 0,7940 | — | 0,7859 | — |
| mAUROC_S | 0,7678 | 0,7612–0,7740 | 0,7888 | 0,79 |
| mAUROC_U | 0,6436 | 0,6326–0,6538 | 0,6190 | 0,66 |
| H | 0,7002 | 0,6930–0,7068 | 0,6937 | 0,72 |
| ZSL mAUROC_U | 0,6436 | — | 0,6102 | — |
| GZSL F1@2 / F1@3 | 0,4739 / 0,4635 | — | 0,4905 / 0,4668 | — |
| mAP | 0,3190 | — | 0,3230 | — |

CI persentil dari 1.000 bootstrap citra. Kolom B1b dan paper hanya acuan deskriptif karena sampel berbeda.

## AUROC per label unseen

| Run | Pneumonia | Edema | Emphysema | Fibrosis |
|---|---:|---:|---:|---:|
| B2 | 0,6578 | 0,6747 | 0,7506 | 0,4912 |
| B1b | 0,6005 | 0,5879 | 0,7136 | 0,5741 |
| Paper | 0,62 | 0,67 | 0,74 | 0,60 |

## Pengamatan

- **Per penyakit.** Emphysema memperoleh AUROC tertinggi di antara kelas unseen. Fibrosis mendekati tingkat acak.
- **Val–test S.** mAUROC seen turun 0,0262 dari validation ke test. Checkpoint terbaik di epoch 37 dari 39.
- **B2 vs B1b.** Dibanding B1b, U lebih tinggi 0,0246 dan H lebih tinggi 0,0065. Perbedaan split, seed, dan batch membatasi atribusi selisih pada satu faktor.

## Masalah & penyimpangan

- Setelah filter No Finding, validation mencakup 2.857 dari 7.904 citra dan test 15.684 dari 25.596 citra. Metrik top-k seluruh sampel dan subset findings identik.
- Skrip bawaan mengevaluasi checkpoint minimum loss dan maksimum AUROC setelah training. Notebook mengevaluasi kembali checkpoint maksimum AUROC. Ini menyimpang dari aturan satu evaluasi test. Pemilihan checkpoint tetap memakai validation seen.
- Konsistensi semantik bawaan Hayat memakai embedding seluruh kelas, termasuk unseen. Label positif unseen tidak masuk train atau validation.
- Durasi yang tersedia merupakan waktu total notebook.

## Implikasi untuk eksperimen berikutnya

Run ini dipilih sebagai hasil B2 yang dilaporkan karena keterbatasan waktu dan GPU. Penyimpangan protokol tetap berlaku. Durasi training saja tidak tersedia, angka 370,54 menit merupakan total eksekusi notebook.


- Skor tersimpan tidak sejajar dengan CSV lengkap. Keluarkan run ini dari summary.csv dan paired bootstrap pada test penuh.
- Perbandingan langsung dengan E01–E06 memerlukan evaluasi pada citra yang sama dan urutan CSV yang sama.

## Catatan untuk laporan

- “Pada 15.684 citra test dengan temuan dari split per pasien, model Hayat mencapai mAUROC seen 0,768, unseen 0,644, dan H 0,700. Angka tersebut menggambarkan kinerja pada citra dengan temuan dan tidak mewakili seluruh test resmi.”
- Kurva validation dapat digambar dari `results/B2_hayat_s42/log.txt` (baris `val AUROC mean`).
