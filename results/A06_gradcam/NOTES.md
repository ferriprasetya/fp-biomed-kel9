# A06 Grad-CAM final: E01 (T1) vs config terpilih E04 (T2) — Seif, 8 Des 2026

Analisis pada split test saja, tidak menyentuh training/pemilihan model. GPU lokal RTX 4060.

## Cara membuat ulang
```
# figur per model (5 citra positif per label unseen, seed 42, citra sama dengan uji F17 E01)
python scripts/gradcam.py --config configs/fayyazi/E04_T2_asl_densenet121_s42.yaml --ckpt <E04 best.pt> --n 5 --image_dir <images-224>
# pembanding E01 vs E04: 25 citra positif per label unseen, CAM ke-4 kelas unseen per citra
python scripts/gradcam_a06.py --image_dir <images-224> \
    --run E01=configs/fathur/E01_T1_bce_densenet121_s42.yaml:<E01 best.pt> \
    --run E04=configs/fayyazi/E04_T2_asl_densenet121_s42.yaml:<E04 best.pt> --n 25 --n_fig 3
```
Checkpoint: Kaggle Dataset `mfathuraziz/e01-t1-bce-densenet121-s42-ckpt` dan `akmalfayyazi/e04-t2-asl-densenet121-s42`.

## Isi folder
- `summary.csv`: per model × label unseen: akurasi top-1 unseen (softmax antar 4 unseen), rata-rata softmax kelas benar,
  rata-rata korelasi Pearson antar-CAM 4 kelas unseen pada citra yang sama (`cam_pair_corr`).
- `confusion_E01.csv`, `confusion_E04.csv`: label benar (baris) × prediksi top-1 unseen (kolom), 25 citra per baris.
- `cam_stats.csv`: per citra; `compare_<Label>.png`: 3 citra per label, baris = model, kolom = CAM tiap kelas unseen.
- Figur per model: `results/E04_T2_asl_densenet121_s42/gradcam/` (baru) dan `results/E01_T1_bce_densenet121_s42/gradcam/` (F17).

## Angka utama (n = 25 per label, 100 citra per model)
| Model | top-1 unseen benar | Pneumonia | Edema | Emphysema | Fibrosis | `cam_pair_corr` |
|---|---|---|---|---|---|---|
| E01 (T1, BCE) | 0,27 | 0,00 | 0,96 | 0,04 | 0,08 | 0,756 |
| E04 (T2, ASL) | 0,35 | 0,80 | 0,00 | 0,00 | 0,60 | 0,845 |

Acak = 0,25. Konteks AUROC test (metrics.json): E01 Pn 0,516 / Ed 0,670 / Em 0,556 / Fi 0,510;
E04 Pn 0,525 / Ed 0,485 / Em 0,689 / Fi 0,549; zsl_mAUROC_U E01 0,518, E04 0,619.

## Interpretasi
1. **Prediksi unseen runtuh ke satu atau dua kelas, bukan dibedakan per citra.** E01 memilih Edema pada 80/100 citra
   (temuan F17 terkonfirmasi pada sampel 5× lebih besar); E04 memilih Pneumonia (56/100) atau Fibrosis (35/100) dan
   tidak pernah memilih Emphysema. Akurasi top-1 0,27 dan 0,35 hanya sedikit di atas acak 0,25, dan softmax kelas benar
   ≈ 0,26 (hampir seragam 0,25). Kelas "favorit" berpindah ketika teks berganti (T1 → Edema, T2 → Pneumonia/Fibrosis),
   jadi yang menentukan adalah geometri embedding teks, bukan bukti visual di citra.
2. **Heatmap hampir tidak spesifik kelas.** Korelasi rata-rata antar-CAM 4 kelas pada citra yang sama 0,76 (E01) dan
   0,85 (E04): model melihat area yang sama apa pun penyakit yang ditanyakan, lalu skor kelas hanya dibedakan sedikit
   oleh arah embedding teks. E04 lebih seragam daripada E01, sejalan dengan cos antarkelas T2 (rata-rata 0,982) yang
   lebih tinggi daripada T1 (0,946) (F11/F18). Pada citra tanpa label seen lain korelasinya justru lebih tinggi
   (E01 0,79, E04 0,85), jadi keseragaman ini bukan efek penyakit penyerta.
3. **Area yang disorot umumnya parenkim paru yang abnormal** (opasitas, zona bawah/hilus), konsisten dengan model
   yang belajar "ada kelainan paru" dari label seen (Infiltration, Consolidation, Atelectasis, Effusion). Ini cocok
   untuk Pneumonia (mirip Consolidation/Infiltration), tetapi tidak untuk Emphysema (hiperinflasi, diafragma datar),
   yang seharusnya menyorot area berbeda; di E04 Emphysema justru AUROC tertinggi (0,689) meski tidak pernah top-1,
   artinya sinyalnya ada pada ranking antar-citra, bukan pada pembedaan antar-kelas di satu citra.
4. **Kasus menyimpang.** Beberapa CAM jatuh di luar paru (sudut citra, marker, tulisan "PORTABLE"/"AP", mis.
   `00002061_000.png`), tanda shortcut yang lazim di ChestX-ray14. Citra multi-label (mis. Pneumonia + Atelectasis +
   Effusion) menghasilkan heatmap yang lebih mungkin menjelaskan temuan seen daripada penyakit unseen-nya.

## Implikasi untuk laporan (R04 Diskusi / Bab Hasil)
- Grad-CAM mendukung penjelasan bahwa U ZSL rendah (0,56–0,58) karena **ruang teks terlalu rapat**: proyeksi visual
  tunggal tidak punya arah yang cukup berbeda untuk 4 kelas unseen. Ini konsisten dengan Hayat dkk., yang menaikkan U
  lewat regularizer L_con yang menjaga struktur ruang teks (Tabel 3: U 0,601 → 0,663).
- N01b (head linear few-shot) menaikkan U ke 0,720 pada k = 10 justru karena tidak bergantung pada embedding teks.
- Keterbatasan: Grad-CAM hanya pada 25 citra per label, satu seed, tanpa anotasi lokasi radiolog (BBox NIH hanya
  mencakup 8 penyakit, unseen yang ada hanya Pneumonia), jadi kesimpulan lokasi bersifat kualitatif.
