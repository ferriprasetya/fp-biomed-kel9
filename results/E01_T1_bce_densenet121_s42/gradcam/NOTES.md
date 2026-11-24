# Grad-CAM E01: catatan uji F17 (Ferri, 24 Nov 2026)

Uji skrip, belum interpretasi final (itu A06). 5 citra positif per unseen dari test, seed 42, CPU lokal.

- **Bias ke Edema**: prediksi unseen teratas (softmax antar 4 unseen) = Edema pada 5/5 Pneumonia, 3/5 Emphysema,
  3/5 Fibrosis; Edema sendiri 5/5 benar. Ini cocok dengan cos antarkelas T1 tinggi (mean 0,95, F11), jadi skor unseen
  didominasi satu kelas. Perlu dicek ulang di T2/T3 dan E01c (centering).
- Sigmoid unseen rendah (0,01–0,31), jadi ranking lebih bermakna daripada threshold.
- Heatmap Edema terkumpul di paru kanan bawah/area jantung; belum dicek apakah heatmap kelas lain pada citra yang
  sama identik (ide A06: overlay 4 unseen pada satu citra).
- Banyak citra punya label seen lain (Effusion, Infiltration, Atelectasis); heatmap bisa menjelaskan
  temuan seen itu, bukan penyakit unseen-nya. Lihat kolom `other_labels` di `scores.csv`.
