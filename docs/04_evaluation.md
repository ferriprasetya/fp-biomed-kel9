## 9. Evaluasi dan Pengukuran

### 9.1 Dua setting evaluasi

| Setting | Kandidat penyakit saat inferensi | Mengukur |
|---|---|---|
| **ZSL** | 4 unseen saja | Kemampuan murni mengenali penyakit unseen |
| **GZSL** | 14 (seen + unseen) | Kemampuan realistis, termasuk bias ke seen |

### 9.2 Metrik

| Metrik | Definisi | Peran |
|---|---|---|
| **AUROC per penyakit** | Area di bawah kurva ROC, per penyakit, di test set | Utama |
| **mAUROC-S** | Rata-rata AUROC 10 penyakit seen | Utama |
| **mAUROC-U** | Rata-rata AUROC 4 penyakit unseen | **Metrik kunci RQ1** |
| **H** | Harmonic mean: `2·S·U / (S + U)` | Utama untuk GZSL |
| **P@k, R@k, F1@k** (k = 2, 3) | Presisi, recall, F1 dari k prediksi teratas per citra (GZSL, 14 penyakit) | Sekunder; tidak butuh threshold; sebanding dengan Hayat dkk. |
| **mAP** | Mean average precision per penyakit | Sekunder; sensitif terhadap ketimpangan kelas |

Threshold tetap **tidak** dipakai untuk penyakit unseen, karena menentukannya butuh label unseen. P/R/F1@k dipakai sebagai pengganti.

### 9.3 Uji keandalan

- **Bootstrap 95% CI:** 1.000 resample citra test, untuk semua metrik utama.
- **Paired bootstrap** untuk membandingkan dua konfigurasi (mis. T3 vs T1): resample citra yang sama untuk kedua model, hitung selisih mAUROC-U, laporkan 95% CI selisih.
- **Seed:** konfigurasi terbaik diulang 3 seed; laporkan rata-rata ± simpangan baku.

### 9.4 Baseline wajib

| Baseline | Cara | Fungsi |
|---|---|---|
| Acak | Skor acak uniform | Lantai kinerja (AUROC ≈ 0,5) |
| T1 | Nama label | Baseline teks; pembanding utama T2/T3 |
| Supervised penuh | Bagian 7.4 | Batas atas |
| Hayat dkk. (dikutip) | Angka dari paper | Acuan kisaran, tidak dijalankan ulang |

---

## 11. Analisis Lanjutan

| Analisis | Isi | Pemilik |
|---|---|---|
| Grad-CAM | Peta perhatian pada 3–5 citra per penyakit unseen, untuk model T1 dan model terbaik | Akbar |
| Kemiripan teks | Matriks cosine 14×14 antar-embedding penyakit untuk T1, T2, T3; dibandingkan dengan co-occurrence label di dataset | Akmal |
| Analisis kesalahan | Penyakit unseen dengan AUROC terendah; contoh false positive/negative; penyakit seen yang paling sering "tertukar" | Ferri + Fathur |
| Kinerja per penyakit | Grafik AUROC per penyakit untuk semua konfigurasi | Fathur |

Pertanyaan analisis yang ingin dijawab: apakah penyakit unseen yang embedding teksnya paling mirip dengan penyakit seen tertentu (mis. Pneumonia ↔ Consolidation) cenderung mendapat AUROC lebih tinggi?

---

