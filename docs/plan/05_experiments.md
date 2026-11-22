## 10. Rencana Eksperimen

### 10.1 Matriks eksperimen

| ID | Backbone | Teks | Loss | Seed | Prioritas | Pemilik |
|---|---|---|---|---|---|---|
| E01 | DenseNet-121 | T1 | BCE | 42 | Inti | Fathur |
| E02 | DenseNet-121 | T1 | ASL | 42 | Inti | Fathur |
| E03 | DenseNet-121 | T2 | BCE | 42 | Inti | Fayyazi |
| E04 | DenseNet-121 | T2 | ASL | 42 | Inti | Fayyazi |
| E05 | DenseNet-121 | T3 | BCE | 42 | Inti | Ferri |
| E06 | DenseNet-121 | T3 | ASL | 42 | Inti | Ferri |
| E07 | ResNet50 | T1 | BCE | 42 | Pembanding | Seif |
| E08 | DenseNet-121 | — (supervised 14 label) | BCE | 42 | Upper bound | Seif |
| E09 | — | — (acak) | — | — | Lower bound | Seif |
| E01c | DenseNet-121 | T1, embedding di-center (rata-rata seen) | BCE | 42 | Ablasi (dasar: Hayat dkk. Tabel 3, hlm. 11) | Ferri |
| E10–E11 | Konfigurasi terbaik E01–E06 | | | 43, 44 | Keandalan | Pemilik konfigurasi terbaik |
| E12 | ResNet50 | Teks terbaik | Loss terbaik | 42 | Pembanding | Seif |
| E13 | DenseNet-121 | Teks terbaik, encoder CXR-BERT | Loss terbaik | 42 | Opsional | Fayyazi |

### 10.2 Urutan prioritas jika waktu atau GPU terbatas

1. E01, E03, E05 (BCE untuk ketiga teks) — menjawab RQ1.
2. E09 dan E08 — lower bound dan upper bound.
   E01c (ablasi centering) setelah E01 selesai, agar dibandingkan langsung dengan E01.
3. E02, E04, E06 (ASL) — menjawab RQ2.
4. E07, E12 — RQ3.
5. E10–E11 — keandalan.
6. E13 — opsional, dibatalkan pertama jika waktu habis.

### 10.3 Smoke test (wajib sebelum run penuh)

- Subset 2% data train/val/test, 1 epoch, teks T1.
- Lolos jika: training berjalan, `metrics.json` keluar dengan semua kunci, AUROC terhitung untuk ke-14 penyakit, dan durasi per epoch tercatat untuk memperkirakan run penuh.

---

