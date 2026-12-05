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
| ~~E01c~~ | DenseNet-121 | T1, embedding di-center (rata-rata seen) | BCE | 42 | Dibatalkan 6 Des (§16 v1.6) | Ferri |
| ~~E10–E11~~ | Config terpilih (§10.4) | | | 43, 44 | Dibatalkan 6 Des | Pemilik config terpilih |
| ~~E12~~ | ResNet50 | Teks terpilih | Loss terpilih | 42 | Dibatalkan 6 Des | Seif |
| ~~E13~~ | DenseNet-121 | Teks terpilih, encoder CXR-BERT | Loss terpilih | 42 | Dibatalkan 6 Des | Fayyazi |
| B1 | Kode resmi Hayat dkk. (DenseNet-121 + BioBERT, rank + align + con) | Nama label | Loss paper | paper | Reproduksi baseline, protokol paper (split acak, pilih dengan val H) | Seif |
| B2 | Sama dengan B1 | Nama label | Loss paper | 42 | Reproduksi baseline, protokol kita (split per pasien, pilih dengan val mAUROC_S); pembanding adil E01–E06 | Fayyazi |
| N01 | Generalized few-shot (MetaChest, ref 13); backbone config terpilih beku; N01a prototipe, N01b head linear, N01c fusi teks + prototipe (λ 0,5) | Teks config terpilih (N01c) | — (N01a/c) · BCE/ASL head (N01b) | 42 | Disepakati 6 Des (§16 v1.7); setting few-shot (k 1–50 citra unseen dari pasien train), bukan ZSL. Detail `09_n01_metode_selain_zsl.md` | Ferri |

### 10.2 Urutan prioritas jika waktu atau GPU terbatas

1. E01, E03, E05 (BCE untuk ketiga teks) — menjawab RQ1.
2. E09 dan E08 — lower bound dan upper bound.
   E01c (ablasi centering) setelah E01 selesai, agar dibandingkan langsung dengan E01.
3. E02, E04, E06 (ASL) — menjawab RQ2.
4. E07, E12 — RQ3.
5. E10–E11 — keandalan.
6. E13 — opsional, dibatalkan pertama jika waktu habis.

**Revisi 6 Des (§16 v1.6):** E01c, E10–E13 dibatalkan. Sisa urutan: E02, E06 → B2 → B1 → N01 (generalized few-shot, §16 v1.7, `09_n01_metode_selain_zsl.md`).
Interpretasi B1 vs B2: B1 ≈ paper berarti reproduksi berhasil; B1 ≫ B2 berarti angka paper terangkat protokol;
B2 vs config terpilih = perbandingan metode yang adil. Jika kode Hayat tidak jalan dalam ±setengah hari, B1/B2
ditandai gagal dan alasannya dilaporkan (fallback: loss Hayat di `common/losses.py`, wajib diumumkan).

### 10.3 Smoke test (wajib sebelum run penuh)

- Subset 2% data train/val/test, 1 epoch, teks T1.
- Lolos jika: training berjalan, `metrics.json` keluar dengan semua kunci, AUROC terhitung untuk ke-14 penyakit, dan durasi per epoch tercatat untuk memperkirakan run penuh.

### 10.4 Config terpilih (dulu ditulis "terbaik")

**Config terpilih** = run E01–E06 dengan `val mAUROC_S` tertinggi. Teks dan loss-nya dipakai di E10–E13. Peringkat sementara
boleh berganti selama E01–E06 berjalan; setelah keenamnya selesai, pilihan dikunci sekali. Nilai test tidak dipakai memilih.
Istilah ini tidak berarti paling unggul pada unseen.

| Pilihan | Alasan |
|---|---|
| Hanya `val mAUROC_S` | Satu-satunya metrik pemilihan tanpa label unseen (§8.3; prinsip Lampert dkk. hlm. 5–6). Hayat dkk. (hlm. 8) memakai H di val, yang melihat unseen |
| Kandidat hanya E01–E06 | Config sama kecuali teks dan loss. E07 beda backbone, E01c ablasi, E08 melihat unseen dan memakai `val_full`, E09 tanpa model |
| Dikunci setelah lengkap | Semua kombinasi mendapat kesempatan sama |
| E10–E11 seed 43, 44 | Mengukur variasi seed tanpa mengubah hal lain |
| E12 ResNet50 | Pembanding backbone (RQ3) |
| E13 CXR-BERT | Pembanding encoder teks |

Keterbatasan: val S tidak mengukur unseen dan selisihnya bisa sekecil variasi seed. RQ1 dan RQ2 tetap dijawab dengan semua
run E01–E06.

**Seri.** Jika val mAUROC-S sama sampai 3 desimal, pilih BCE sebelum ASL, lalu T1, T2, T3. Alasan: di bawah 0,001 selisih
jauh lebih kecil dari ketidakpastian sampling val (bootstrap E03: simpangan baku 0,006, CI 0,760–0,781), jadi pilih yang
lebih sederhana. Urutan ini konvensi yang ditetapkan sebelum E01–E06 lengkap, bukan klaim BCE/T1 lebih baik. Jika selisih
dua teratas < 0,006, pilihan tetap berlaku, tetapi laporan wajib menyebut selisihnya kecil (0,006 = patokan kasar satu model, bukan uji berpasangan).

**E01c tetap ablasi** apa pun hasilnya: default `center_emb: false` tidak diganti dan E01c tidak menjadi config terpilih.
Alasan: (1) val S tidak bisa menilai tujuan centering; di Hayat dkk. Tabel 3 (hlm. 11) seen nyaris tetap (0,790 → 0,783) saat
unseen naik (0,574 → 0,663); (2) memilih dari U test melanggar inductive ZSL; (3) mengganti default menuntut E01–E06 diulang,
termasuk E03. E01c vs E01 dilaporkan dengan paired bootstrap. Centering pada teks lain, jika dilakukan, ditandai eksploratif.

**"Model terbaik"** pada §4.2, H5, dan Grad-CAM (A06) dibaca sebagai config terpilih, agar tidak dipilih dari angka test.
Kriteria dan hipotesisnya sendiri tidak berubah.

---
