# Bab 5 Hasil — subbagian Grad-CAM (A06, Seif)

> **Usang, digantikan oleh R03 §5.6** (versi terintegrasi dengan batasan kausal dan multi-label). Jangan
> tempel file ini ke laporan; file disimpan hanya sebagai jejak draft A06.

Draft siap tempel ke Bab 5 (pemilik bab: Fathur, R03). Sumber angka: `results/A06_gradcam/summary.csv`,
`confusion_E01.csv`, `confusion_E04.csv`; interpretasi lengkap di `results/A06_gradcam/NOTES.md`.
Nomor gambar/tabel menyesuaikan bab. Sitasi `[n]` = nomor di `08_decisions_refs.md` §17.

---

### 5.x Visualisasi Grad-CAM pada penyakit unseen

Untuk melihat bagian citra yang mendasari skor penyakit unseen, kami menghitung Grad-CAM [17] pada blok
fitur terakhir DenseNet-121 dengan target logit ZSL kelas unseen (cos(v, T_c)/τ + b). Dua model dibandingkan: E01
(T1, BCE) dan E04 (T2, ASL), config terpilih sementara saat A06 dijalankan; config terpilih akhir E02 (T1, ASL)
belum dianalisis dengan Grad-CAM. Dari split test diambil 25 citra positif per penyakit unseen (acak,
seed 42, citra sama untuk kedua model). Untuk setiap citra kami menghitung peta keempat kelas unseen, lalu mencatat
(i) kelas unseen dengan softmax tertinggi dan (ii) rata-rata korelasi Pearson antar-pasangan keempat peta, yang
mengukur apakah model melihat area berbeda untuk penyakit berbeda (nilai 1 = peta identik).

**Tabel 5.x.** Prediksi unseen teratas dan kespesifikan Grad-CAM (25 citra positif per penyakit; acak = 0,25).

| Model | Top-1 unseen benar | Pneumonia | Edema | Emphysema | Fibrosis | Korelasi antar-CAM |
|---|---|---|---|---|---|---|
| E01 (T1, BCE) | 0,27 | 0,00 | 0,96 | 0,04 | 0,08 | 0,76 |
| E04 (T2, ASL) | 0,35 | 0,80 | 0,00 | 0,00 | 0,60 | 0,85 |

Kedua model tidak membedakan penyakit unseen per citra. E01 memilih Edema pada 80 dari 100 citra, sedangkan E04
memilih Pneumonia (56) atau Fibrosis (35) dan tidak pernah memilih Emphysema; akurasi top-1 hanya 0,27 dan 0,35,
sedikit di atas tebakan acak 0,25. Kelas yang "disukai" berpindah ketika sumber teks berganti, sehingga pilihan ini
lebih ditentukan oleh geometri embedding teks daripada oleh isi citra. Peta Grad-CAM keempat kelas pada citra yang
sama juga sangat mirip (korelasi 0,76 untuk E01 dan 0,85 untuk E04; Gambar 5.x): model menyorot satu area kelainan
paru yang sama, lalu skor antar-kelas hanya dibedakan sedikit oleh arah embedding teks. E04 lebih seragam, sejalan
dengan kemiripan antarkelas embedding T2 yang lebih tinggi (cosine rata-rata 0,98 vs 0,95 untuk T1).

Secara kualitatif, area yang disorot umumnya parenkim paru dengan opasitas di zona tengah–bawah, yang cocok untuk
Pneumonia (mirip temuan seen Consolidation/Infiltration) tetapi tidak untuk Emphysema. Pada beberapa citra peta jatuh
di luar paru, misalnya pada sudut citra atau marker teks ("PORTABLE", "AP"), indikasi shortcut yang lazim pada
ChestX-ray14. Sinyal Emphysema pada E04 (AUROC 0,689, tertinggi di antara unseen) tetap muncul pada ranking
antar-citra, meskipun Emphysema tidak pernah menjadi prediksi teratas di dalam satu citra.

**Gambar 5.x.** Grad-CAM E01 (baris atas) dan E04 (baris bawah) untuk citra positif Pneumonia; kolom = target
kelas unseen, tanda * = label benar. File: `results/A06_gradcam/compare_Pneumonia.png` (juga tersedia untuk Edema,
Emphysema, Fibrosis).

Keterbatasan: 25 citra per penyakit, satu seed, dan tanpa anotasi lokasi oleh radiolog (BBox NIH hanya mencakup
Pneumonia di antara penyakit unseen), sehingga kesimpulan lokasi bersifat kualitatif.

---

**Untuk Bab 6 Diskusi (R04, Fayyazi):** hasil Grad-CAM mendukung penjelasan bahwa mAUROC_U ZSL kami rendah karena
ruang teks terlalu rapat (cosine antarkelas 0,95–0,99), sehingga satu proyeksi visual tidak punya arah yang cukup
berbeda untuk empat penyakit unseen. Ini sejalan dengan Hayat dkk., yang menjaga struktur ruang teks lewat
regularizer konsistensi L_con, dan dengan N01b, yang menaikkan U ke 0,720 (k = 10) tanpa bergantung pada teks.
