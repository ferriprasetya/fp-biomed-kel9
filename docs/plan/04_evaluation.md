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
| **P@k, R@k, F1@k** (k = 2, 3) | Presisi, recall, F1 dari k prediksi teratas per citra (GZSL, 14 penyakit) | Sekunder; tidak butuh threshold; micro-average (definisi "overall" Hayat dkk.). Test resmi memuat ±39% citra No Finding (selalu 0 hit) |
| **P@k, R@k, F1@k findings** | Sama, tetapi hanya citra dengan ≥ 1 label (`gzsl_at_k_findings`) | Sekunder; pembanding kasar Hayat dkk., yang tampaknya membuang No Finding (45.742 citra, hlm. 8) |
| **zsl_mAUROC_U** | AUROC 4 unseen dengan kandidat hanya unseen (softmax atas logit antar 4 unseen) | Sekunder; tidak dilaporkan Hayat dkk., bukan pembanding literatur |
| **mAP** | Mean average precision per penyakit | Sekunder; sensitif terhadap ketimpangan kelas |

Threshold tetap **tidak** dipakai untuk penyakit unseen, karena menentukannya butuh label unseen. P/R/F1@k dipakai sebagai pengganti.

### 9.3 Uji keandalan

- **Bootstrap 95% CI:** 1.000 resample citra test, untuk semua metrik utama.
- **Paired bootstrap** untuk membandingkan dua konfigurasi (mis. T3 vs T1): resample citra yang sama untuk kedua model, hitung selisih mAUROC-U, laporkan 95% CI selisih.
- **Seed:** config terpilih (`05_experiments.md` §10.4) diulang 3 seed; laporkan rata-rata ± simpangan baku.

### 9.4 Baseline wajib

| Baseline | Cara | Fungsi |
|---|---|---|
| Acak | Skor acak uniform | Lower bound (AUROC ≈ 0,5) |
| T1 | Nama label | Baseline teks; pembanding utama T2/T3 |
| Supervised penuh | Bagian 7.4 | Upper bound |
| Hayat dkk. (dikutip) | Angka dari paper | Acuan kisaran, tidak dijalankan ulang |

---

## 11. Analisis Lanjutan

| Analisis | Isi | Pemilik |
|---|---|---|
| Grad-CAM | Attention map pada 3–5 citra per penyakit unseen, untuk model T1 dan config terpilih | Seif |
| Kemiripan teks | Matriks cosine 14×14 antar-embedding penyakit untuk T1, T2, T3; dibandingkan dengan co-occurrence label di dataset | Fayyazi |
| Analisis kesalahan | Penyakit unseen dengan AUROC terendah; contoh false positive/negative; penyakit seen yang paling sering "tertukar" | Ferri + Fathur |
| Kinerja per penyakit | Grafik AUROC per penyakit untuk semua konfigurasi | Fathur |

Pertanyaan analisis yang ingin dijawab: apakah penyakit unseen yang embedding teksnya paling mirip dengan penyakit seen tertentu (mis. Pneumonia ↔ Consolidation) cenderung mendapat AUROC lebih tinggi?

---

