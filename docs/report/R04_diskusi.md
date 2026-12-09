# R04 — Bab 6 Diskusi

Penulis: Mohammad Akmal Fayyazi · 9 Desember 2026 · status: naskah selesai, menunggu review silang R05.

Naskah berdasarkan hasil yang tersedia di repo pada 9 Desember 2026. Nomor sitasi mengikuti `docs/plan/08_decisions_refs.md` §17. Nomor tabel dan gambar menyesuaikan laporan gabungan.

## 6.1 Makna hasil utama

Eksperimen menunjukkan bahwa transfer pengetahuan melalui teks kelas dapat menghasilkan kemampuan diskriminasi penyakit unseen di atas acak, tetapi manfaatnya bergantung pada sumber teks dan fungsi loss. E02 (T1, ASL, DenseNet-121) menjadi konfigurasi terpilih berdasarkan mAUROC seen pada validation sebesar 0,833. Pada test resmi, konfigurasi ini memperoleh mAUROC seen 0,787, unseen 0,621, dan harmonic mean (H) 0,694. Interval kepercayaan 95% mAUROC unseen sebesar 0,612–0,632 berada di atas 0,5. Dengan demikian, kriteria minimum keberhasilan transfer zero-shot terpenuhi.

Hasil ini tidak mendukung anggapan bahwa deskripsi kelas yang lebih panjang selalu lebih efektif. Dengan BCE, T3 memberikan peningkatan unseen yang kecil terhadap T1, yaitu 0,0086 (paired bootstrap CI 95% 0,0003–0,0164), tetapi menurunkan seen dan H. Dengan ASL, T1 justru melampaui T2 dan T3 pada unseen. Oleh sebab itu, H1 hanya memperoleh dukungan terbatas pada BCE dan tidak didukung secara konsisten; H2 tidak didukung pada kedua loss. Target adanya satu varian teks klinis yang mengungguli T1 tercapai secara terbatas pada T3–BCE, bukan sebagai keunggulan umum teks klinis.

## 6.2 Kemiripan teks dan keterbatasan transfer semantik

Representasi kelas yang digunakan E01–E06 berasal dari PubMedBERT dengan mean pooling dan normalisasi L2. Pengetahuan linguistik biomedis belum tentu menghasilkan jarak embedding yang sesuai dengan perbedaan visual pada radiograf. Analisis kemiripan menunjukkan bahwa embedding antarkelas sangat berdekatan: rata-rata cosine sekitar 0,95 pada T1 dan 0,98 pada T2. Pada T3, kemiripan tiap kelas unseen dengan kelas seen terdekat mencapai 0,994–0,997. Kedekatan ini dapat membatasi perbedaan skor antarpenyakit ketika citra diproyeksikan ke ruang teks.

| Teks | Seen terdekat untuk Pneumonia | Cosine | Seen terdekat untuk Fibrosis | Cosine | Spearman kemiripan teks–ko-occurence |
|---|---|---:|---|---:|---:|
| T1 | Pneumothorax | 0,9760 | Mass | 0,9580 | 0,4374 |
| T2 | Atelectasis | 0,9927 | Atelectasis | 0,9880 | 0,2185 |
| T3 | Consolidation | 0,9959 | Consolidation | 0,9938 | 0,2459 |

Sumber: `results/text_similarity/unseen_nearest_seen.csv` dan `alignment_spearman.csv`. Ko-occurence merupakan hubungan label dalam data, bukan standar kebenaran klinis.

Seluruh kelas unseen pada T2 memiliki Atelectasis sebagai tetangga seen terdekat. Pada T3, Pneumonia dan Fibrosis sama-sama dekat dengan Consolidation, meskipun keduanya tidak harus memiliki pola visual yang identik. Korelasi kemiripan teks dengan ko-occurence lebih tinggi pada T1 daripada T2/T3. Temuan ini konsisten dengan keterbatasan struktur semantik untuk transfer visual, tetapi tidak membuktikan bahwa kemiripan teks menyebabkan kesalahan model. Ablasi centering embedding dan encoder alternatif dibatalkan sehingga penjelasan kausal tersebut belum diuji.

Implikasinya, kualitas teks sebaiknya dinilai dari kemampuannya membedakan ciri visual kelas, bukan hanya kelengkapan definisi. Deskripsi yang benar secara terminologis dapat tetap menghasilkan embedding yang terlalu serupa. Pengujian berikutnya dapat membandingkan deskripsi ciri radiologis yang lebih spesifik, pembentukan ruang semantik yang lebih diskriminatif, dan encoder alternatif dengan protokol pemilihan model yang tetap sama.

## 6.3 Pengaruh loss dan backbone

ASL meningkatkan kinerja dibandingkan BCE untuk ketiga sumber teks. Selisih mAUROC unseen adalah +0,0579 pada T1, +0,0254 pada T2, dan +0,0086 pada T3; seluruh CI paired bootstrap tidak memuat nol. Peningkatan H masing-masing sebesar +0,0598, +0,0456, dan +0,0299. Hasil ini mendukung H3 pada eksperimen yang tersedia. Mengingat data multi-label didominasi label negatif, hasilnya konsisten dengan tujuan ASL untuk mengurangi pengaruh negatif mudah [7], meskipun kontribusi setiap komponen loss belum diablasi.

Perbandingan backbone pada T1–BCE menunjukkan bahwa DenseNet-121 memiliki unseen lebih tinggi 0,0234 dan H lebih tinggi 0,0131 daripada ResNet50. Namun, seen DenseNet-121 lebih rendah 0,0056. Dengan demikian, H4 didukung untuk unseen dan H pada konfigurasi yang diuji, bukan sebagai keunggulan DenseNet-121 pada semua metrik. Perbandingan backbone dengan teks/loss lain belum tersedia.

## 6.4 Analisis kesalahan dan Grad-CAM

Rata-rata unseen menyembunyikan variasi antarkelas. Pada E06, AUROC Fibrosis hanya sekitar 0,380, sedangkan mAUROC unseen mencapai 0,580. AUROC di bawah 0,5 mengindikasikan kecenderungan urutan skor yang berlawanan dengan label pada kelas tersebut. Nilai ini tidak berarti seluruh prediksi salah, dan tidak membenarkan pembalikan skor berdasarkan hasil test. Penurunan Fibrosis pada T3–BCE maupun T3–ASL menunjukkan masalah yang bertahan pada kedua loss dan perlu dipertimbangkan bersama struktur embedding teks.

Analisis A06 membandingkan E01 dan E04 pada 25 citra positif untuk masing-masing dari empat kelas unseen. Proporsi prediksi unseen teratas yang cocok dengan kelas sasaran adalah 0,27 pada E01 dan 0,35 pada E04. E01 dominan memilih Edema, sedangkan E04 dominan memilih Pneumonia atau Fibrosis. Korelasi rata-rata antarpeta Grad-CAM kelas unseen pada citra yang sama sebesar 0,76 dan 0,85 menunjukkan bahwa area yang digunakan untuk memberi skor pada beberapa penyakit sering serupa.

Hal tersebut konsisten dengan dugaan bahwa model menangkap sinyal kelainan bersama, tetapi kurang memisahkan identitas penyakit. Namun, Grad-CAM tidak membuktikan penyebab prediksi atau kebenaran lokasi lesi. Sampel juga bersifat multi-label; ukuran top-1 terhadap kelas sasaran bukan evaluasi diagnosis lengkap. Catatan A06 melaporkan beberapa sorotan di luar paru atau pada marker citra, yang merupakan indikasi kemungkinan shortcut dan memerlukan pemeriksaan lebih lanjut. Analisis ini belum dilakukan pada E02, sehingga temuan E04 tidak boleh dianggap sebagai hasil visualisasi konfigurasi terpilih akhir.

Perbedaan ranking antar-citra dan antar-kelas juga penting. E04 memperoleh AUROC Emphysema sekitar 0,689 walaupun Emphysema tidak pernah menjadi prediksi unseen teratas pada sampel A06. AUROC menilai pemisahan citra positif dan negatif untuk satu kelas, sedangkan top-1 membandingkan kelas dalam citra yang sama. Keduanya mengukur aspek yang berbeda. Demikian pula, ZSL mAUROC unseen dengan kandidat hanya empat kelas dan softmax tidak identik dengan mAUROC unseen dalam setting GZSL.

## 6.5 Posisi terhadap baseline Hayat dan literatur

B1a dan B1b mereproduksi model Hayat dkk. [2] pada protokol penulis, yaitu split acak dengan test 10.505 citra tanpa No Finding. B1a memperoleh S/U/H sebesar 0,783/0,643/0,706, sedangkan B1b memperoleh 0,789/0,619/0,694. Angka paper yang menjadi acuan adalah 0,79/0,66/0,72. Reproduksi ini menunjukkan bahwa hasil seen dapat didekati, tetapi unseen tidak persis sama dengan angka paper.

E02 menghasilkan S/U/H 0,787/0,621/0,694 pada test resmi per pasien yang mencakup No Finding. Kedekatan angkanya dengan B1b hanya bersifat deskriptif karena komposisi test dan protokol berbeda. T1 proyek memakai PubMedBERT, sedangkan baseline Hayat memakai BioBERT; keduanya menggunakan nama label tetapi bukan encoder teks yang sama. Karena itu, angka tersebut belum membuktikan kesetaraan metode ataupun keunggulan protokol tertentu.

B2 terbaru memakai split pasien proyek dengan validation lengkap 7.904 citra dan test resmi penuh 25.596 citra. Dengan batch 16 dan seed 42, run ini memperoleh S/U/H 0,7597/0,6208/0,6833; CI unseen 0,6106–0,6309. Checkpoint epoch 30 dipilih berdasarkan validation seen, kemudian test dievaluasi sekali. Dibanding E02 pada test yang sama, unseen hampir sama (0,6208 vs 0,6212), tetapi seen dan H lebih rendah. Belum tersedia paired bootstrap B2 sehingga selisih ini hanya deskriptif. Training B2 tetap menyaring No Finding (28.448 dari 73.901 citra), dan scheduler memakai loss validation subset dengan temuan. Karena itu, komposisi training belum identik dengan E01–E06. Hasil ini menggantikan run lama yang menggunakan test 15.684 citra.

Model supervised E08 memberi acuan internal yang lebih sesuai karena menggunakan test resmi yang sama. mAUROC unseen E08 sebesar 0,814 melampaui E02 sebesar 0,1925 (CI selisih E02−E08 −0,2037 sampai −0,1809), mendukung H5. Studi supervised yang dirangkum dalam brief melaporkan mean AUROC sekitar 82–83% pada ChestX-ray14 [14,15]. Angka literatur itu umumnya merangkum 14 kelas dan memakai kondisi pelatihan berbeda, sehingga tidak sebanding langsung dengan rata-rata empat unseen di sini. Bobot yang telah melihat label unseen juga tidak memenuhi batasan inductive ZSL proyek.

## 6.6 Pelajaran dari eksperimen few-shot

N01 menguji manfaat tambahan contoh citra berlabel unseen dengan backbone dan proyeksi E04 yang dibekukan. Eksperimen ini menggunakan support dari pasien train dan merupakan setting few-shot, bukan zero-shot. Pada k = 10, rata-rata 20 episode mAUROC unseen head linear N01b sekitar 0,718; skor episode representatif yang tersimpan adalah 0,7205. Keduanya perlu dibedakan agar rata-rata lintas episode tidak tertukar dengan hasil satu episode.

Pada episode representatif, N01b meningkatkan unseen sebesar 0,1587 terhadap E04 (CI 95% 0,1449–0,1718). Rata-rata N01b mencapai sekitar 0,750 pada k = 50, menutup sekitar 75% celah antara E04 dan E08. Hasil tersebut menunjukkan bahwa fitur visual beku masih mengandung informasi yang dapat dimanfaatkan ketika tersedia contoh unseen berlabel. Peningkatan ini tidak boleh dinyatakan sebagai peningkatan ZSL karena sumber supervisinya berubah.

Fusi teks dan prototipe N01c juga melampaui prototipe N01a pada episode representatif k = 10, dengan ΔU 0,0113 (CI 0,0053–0,0173), tetapi tetap di bawah head linear. Jadi, teks masih dapat menambah informasi pada pendekatan prototipe, sementara head linear lebih efektif pada eksperimen ini. N01 menggunakan E04 karena dijalankan sebelum E02 selesai; hasilnya belum menunjukkan kemampuan few-shot ketika menggunakan backbone konfigurasi terpilih akhir.

## 6.7 Keterbatasan dan arah pengembangan

Pertama, eksperimen dilakukan pada satu dataset dengan label hasil ekstraksi otomatis dari laporan. Noise label dan ketimpangan kelas membatasi interpretasi, terutama pada kelas jarang seperti Hernia. Tidak tersedia validasi eksternal atau penilaian klinis yang membuktikan generalisasi di rumah sakit lain.

Kedua, run inti menggunakan satu seed. Bootstrap 1.000 resample mengukur ketidakpastian sampel test, bukan variasi akibat inisialisasi dan training. Resampling dilakukan per citra, sedangkan beberapa citra dapat berasal dari pasien yang sama; CI belum memperhitungkan pengelompokan pasien. Perbandingan berulang juga perlu ditafsirkan hati-hati karena hasil yang tersedia tidak mencantumkan koreksi multipel.

Ketiga, teks kelas dipadatkan menjadi satu embedding dengan satu encoder dan pooling. Ablasi centering, encoder alternatif, dan seed tambahan tidak terlaksana. Oleh sebab itu, kegagalan T2/T3 mengungguli T1 secara konsisten tidak dapat digeneralisasi menjadi kesimpulan bahwa ontologi atau deskripsi LLM tidak bermanfaat untuk seluruh pendekatan ZSL.

Keempat, No Finding diwakili oleh semua label nol, sementara top-k selalu mengeluarkan sejumlah penyakit. Ini membatasi makna metrik top-k pada citra tanpa temuan. AUROC yang memadai juga belum menjamin kalibrasi probabilitas atau keputusan diagnosis yang baik. Penetapan threshold unseen tidak dilakukan agar tidak menggunakan label unseen untuk tuning.

Kelima, keterbatasan GPU dan waktu menyebabkan B2 memiliki penyimpangan protokol serta N01 dan A06 tetap menggunakan E04. B2 tetap dilaporkan dengan penyaringan No Finding pada training dan penggunaan subset validation untuk scheduler. Pengembangan selanjutnya perlu memprioritaskan pembanding Hayat dengan komposisi training yang sama, variasi seed, bootstrap per pasien, dan pemeriksaan lokasi sorotan dengan anotasi yang sesuai.

Secara keseluruhan, temuan mendukung manfaat ASL dan adanya sinyal transfer zero-shot, tetapi tidak menunjukkan keunggulan konsisten deskripsi klinis yang lebih panjang. Pemisahan semantik antarkelas, kesesuaian teks dengan ciri visual, dan keseragaman protokol menjadi faktor utama yang perlu diuji lebih lanjut.

---

## Sumber internal untuk penelusuran angka

- `docs/plan/00_overview.md` — RQ1–RQ4 dan H1–H5.
- `docs/plan/07_team_schedule.md` §13.5 dan `08_decisions_refs.md` v1.6 — cakupan R04, termasuk A05/A07.
- `docs/report/R03_data_protokol_hasil.md`, `results/summary.csv`, dan `results/A04_bootstrap/paired_bootstrap.csv` — hasil dan perbandingan berpasangan.
- `results/text_similarity/` — kemiripan embedding, tetangga seen, dan korelasi ko-occurence.
- `docs/report/A06_gradcam_bab5.md` dan `results/A06_gradcam/` — analisis Grad-CAM.
- `docs/experiments/B1a_hayat_released/result.md`, `B1b_hayat_retrain_s1002/result.md`, dan `B2_hayat_s42/result.md` — hasil reproduksi dan penyimpangan protokol.
- `docs/plan/09_n01_metode_selain_zsl.md` dan laporan R03 §5.5 — rancangan dan hasil few-shot serta konteks supervised literatur.

Catatan integrasi: gunakan E02 sebagai konfigurasi terpilih akhir; pertahankan E04 sebagai sumber N01/A06. Review silang R05 belum dilakukan. R04 tidak memerlukan perubahan `results/summary.csv`.
