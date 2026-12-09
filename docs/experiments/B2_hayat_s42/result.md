# B2_hayat_s42

| Field | Isi |
|---|---|
| Eksperimen | B2 — reproduksi Hayat, DenseNet-121 + BioBERT nama label, split pasien proyek |
| Pelaksana | Mohammad Akmal Fayyazi |
| Tanggal | 2026-12-09 |
| Commit | Revisi sumber aktual belum tercatat; patch kompatibilitas mengikuti B1 |
| Config | `results/B2_hayat_s42/config.yaml`; batch 16, seed 42, Adam lr 0,0001, 39 epoch |
| Lingkungan | Kaggle; training + validation 503,68 menit (sekitar 8 jam 24 menit), tidak termasuk evaluasi test akhir |
| Checkpoint | [Kaggle Dataset](https://www.kaggle.com/datasets/akmalfayyazi/b2-checkpoint); `best_auroc_checkpoint.pth.tar`, epoch 30 |

## Tujuan / hipotesis

Dicatat setelah hasil, bukan pre-registration. Menilai model Hayat pada split per pasien proyek dan memilih checkpoint hanya berdasarkan validation mAUROC seen (§10.1–10.2).

## Perubahan vs run pembanding

B1b memakai split acak Hayat dan seed 1002. B2 memakai CSV split pasien proyek, seed 42, training 28.448 citra dengan temuan, validation lengkap 7.904 citra, dan test lengkap 25.596 citra termasuk No Finding. Checkpoint dipilih dari validation seen; test dievaluasi sekali setelah training.

Loss efektif adalah ranking + 0,01 konsistensi semantik; alignment dinonaktifkan pada implementasi Hayat. Evaluasi menggunakan TenCrop; skor disimpan setelah sigmoid. Scheduler memakai loss validation pada subset dengan temuan, sedangkan pemilihan checkpoint memakai seluruh validation.

## Hasil utama

| Metrik | Nilai | CI 95% |
|---|---:|---|
| val mAUROC_S | 0.7825 | — |
| mAUROC_S | 0.7597 | 0.7541–0.7649 |
| mAUROC_U | 0.6208 | 0.6106–0.6309 |
| H | 0.6833 | 0.6768–0.6903 |
| zsl_mAUROC_U | 0.6257 | — |
| mAP | 0.2234 | — |

CI berasal dari 1.000 bootstrap citra. F1@2/F1@3 seluruh test = 0,3479/0,3268; subset dengan temuan = 0,4661/0,4580.

## AUROC per label unseen

| Penyakit | AUROC |
|---|---:|
| Pneumonia | 0.6311 |
| Edema | 0.6537 |
| Emphysema | 0.7384 |
| Fibrosis | 0.4601 |

## Pengamatan

Emphysema memiliki AUROC unseen tertinggi; Fibrosis masih di bawah 0,5. Rata-rata unseen berada di atas acak dengan CI 0,6106–0,6309. Gap validation–test seen sebesar 0,0229. Checkpoint terpilih epoch 30 dari 39.

Dibanding E02 pada test resmi yang sama, U hampir sama (0,6208 vs 0,6212), sedangkan S dan H B2 lebih rendah (0,7597/0,6833 vs 0,7869/0,6943). Ini perbandingan deskriptif; belum ada paired bootstrap B2. B1b memakai test berbeda sehingga tidak dapat dibandingkan langsung.

## Masalah & penyimpangan

- No Finding dibuang hanya saat training: 28.448 dari 73.901 citra. Data latih berbeda dari E01–E06; ini membatasi perbandingan metode yang sepenuhnya terkontrol.
- Scheduler menggunakan loss validation subset dengan temuan.
- Konsistensi semantik menggunakan embedding seluruh kelas; label positif unseen tidak masuk training/validation.
- Notebook tidak menyertakan smoke test; kelulusan smoke untuk revisi ini tidak terdokumentasi.
- Durasi mencakup training dan validation, bukan total notebook.

## Implikasi untuk eksperimen berikutnya

Run ini menggantikan B2 lama sebagai hasil yang dilaporkan. Skor val/test kini berukuran 7.904×14 dan 25.596×14. Jalankan merge_results.py untuk validasi konsistensi sebelum memperbarui summary.csv; tidak mengedit tabel CSV secara manual.

## Catatan untuk laporan

Pada test resmi penuh, B2 memperoleh S/U/H 0,7597/0,6208/0,6833. Training tetap menyaring No Finding. Hasil lama dengan test 15.684 citra tidak dipakai sebagai hasil final.
