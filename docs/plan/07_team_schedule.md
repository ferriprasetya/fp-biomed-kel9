## 13. Pembagian Peran

### 13.1 Prinsip

- **Ferri mengerjakan seluruh fondasi dan persiapan**: kode, data, teks T1–T3, embedding, config tiap eksperimen, skrip analisis.
- **Fathur, Fayyazi, dan Seif hanya menjalankan eksperimen milik masing-masing** di akun GPU sendiri, memakai config yang sudah disiapkan Ferri, lalu menyerahkan hasilnya.
- Eksperimen dimulai **setelah Ferri mengumumkan "fondasi siap"** (smoke test lolos dan semua config tersedia).

### 13.2 Tugas Ferri (fondasi dan persiapan)

| Kelompok | Isi | Selesai jika |
|---|---|---|
| Repo dan data | Repo dan struktur folder; resize citra 224 → Kaggle dataset tim; `labels.py`; split per pasien + filter unseen; `data_stats.json` | 3 CSV split ada, assert tidak ada pasien bocor |
| Kode inti | `dataset.py`, `model.py` (ZSL + supervised), `losses.py` (BCE, ASL), `train.py`, `evaluate.py` (semua metrik utama dan sekunder, bootstrap, paired bootstrap) | Smoke test lolos |
| Teks dan embedding | T1 (`labels.json`); T2 (definisi DO/RadLex/MeSH + `sources.csv`); T3 (prompt LLM, `raw.json`, `validated.json`, `README.md`); `encode_text.py`; `class_emb_T1/T2/T3.pt` | Tiga file embedding 14 × 768 |
| Config | Satu YAML siap pakai untuk setiap eksperimen E01–E09 di `configs/<nama>/` | Pemilik eksperimen cukup menjalankan satu perintah |
| Skrip pendukung | `merge_results.py`, `gradcam.py`, notebook matriks kemiripan teks, baseline acak (`random_baseline.py`) | Skrip berjalan pada data contoh |
| Eksperimen sendiri | **E05, E06** (T3) | `metrics.json` di-push |
| Dukungan | Memperbaiki bug yang dilaporkan anggota lain; satu commit per perbaikan, diumumkan | — |

### 13.3 Tugas eksperimen anggota lain

Semua menjalankan perintah yang sama, hanya file config yang berbeda:

```
python -m common.train --config configs/<nama>/<run_id>.yaml
```

| Anggota | Eksperimen | Config | Pertanyaan yang dijawab | Urutan menjalankan |
|---|---|---|---|---|
| **Muhammad Fathur Aziz** | **E01** DenseNet-121 · T1 · BCE<br>**E02** DenseNet-121 · T1 · ASL | `configs/fathur/E01_T1_bce_densenet121_s42.yaml`, `E02_T1_asl_densenet121_s42.yaml` | Seberapa baik nama label saja (baseline teks) | E01 → E02 |
| **Mohammad Akmal Fayyazi** | **E03** DenseNet-121 · T2 · BCE<br>**E04** DenseNet-121 · T2 · ASL<br>*(opsional, Fase 2)* **E13** encoder CXR-BERT | `configs/fayyazi/E03_T2_bce_densenet121_s42.yaml`, `E04_T2_asl_densenet121_s42.yaml`; E13 belum dibuat | Apakah definisi ontologi klinis membantu | E03 → E04 |
| **Seifeldein Akbar** | **E09** baseline acak (tanpa training)<br>**E07** ResNet50 · T1 · BCE<br>**E08** DenseNet-121 supervised 14 label · BCE<br>*(Fase 2)* **E12** ResNet50 · teks & loss terpilih | `configs/seif/E07_T1_bce_resnet50_s42.yaml`, `E08_supervised_bce_densenet121_s42.yaml`; E12 belum dibuat; E09 lewat `scripts/random_baseline.py` | Pengaruh backbone, lower bound, dan upper bound | E09 → E07 → E08 |
| **Ferri Adi Prasetya** | **E05** DenseNet-121 · T3 · BCE<br>**E06** DenseNet-121 · T3 · ASL | `configs/ferri/E05_T3_bce_densenet121_s42.yaml`, `E06_T3_asl_densenet121_s42.yaml` | Apakah deskripsi LLM membantu | E05 → E06 |

**Tambahan setelah run selesai (tanpa training ulang):**
- **Fathur:** menjalankan `merge_results.py` setiap malam mulai Rabu dan membagikan tabel gabungan.
- **Seif:** menjalankan `gradcam.py` pada checkpoint E01 dan config terpilih (Rabu dan Fase 2).
- **Fayyazi:** menjalankan notebook matriks kemiripan teks pada embedding T1/T2/T3 (Rabu).

### 13.4 Kewajiban setiap pemilik eksperimen

1. Jalankan di sesi Kaggle "Save & Run All" (background), checkpoint disimpan per epoch.
2. Jangan mengubah isi `common/` maupun config. Jika perlu perubahan (mis. batch size karena memori), laporkan ke Ferri.
3. Jika run gagal, kirim `log.txt` ke grup; lanjutkan dari checkpoint terakhir setelah diperbaiki.
4. Setelah selesai, push `results/<run_id>/` (config, `metrics.json`, `scores_val.npy`, `scores_test.npy`, `log.txt`, `checkpoint_link.txt`).
   Checkpoint `/kaggle/working` hilang setelah sesi: simpan output kernel sebagai Kaggle Dataset private bernama `<run_id>` dan tulis URL dataset itu di `checkpoint_link.txt`.
5. Update singkat di grup: run mana yang berjalan, perkiraan selesai, dan hambatan.

### 13.5 Pembagian analisis dan laporan (Fase 2–3)

| Anggota | Analisis | Penulisan laporan |
|---|---|---|
| Ferri | Analisis kesalahan | Metode (arsitektur, training, sisi teks) |
| Fathur | Kinerja per penyakit, interpretasi bootstrap | Data, protokol evaluasi, hasil |
| Fayyazi | Interpretasi kemiripan teks | Diskusi |
| Seif | Interpretasi Grad-CAM | Pendahuluan, related work, kerangka laporan |

---

## 14. Jadwal

Tenggat akhir diperkirakan **sekitar 12 Desember 2026** (±3 minggu). Sesuaikan tanggal jika tenggat resmi berbeda.

### Fase 1 — Fondasi dan run inti (22–25 Nov) → Checkpoint 50% pada 26 Nov

| Hari | Ferri | Fathur | Fayyazi | Seif |
|---|---|---|---|---|
| **Min 22** | Repo, resize, split, kode inti, `evaluate.py` lengkap, teks T1 dan T2, embedding T1/T2, config E01–E04 dan E07–E09, `random_baseline.py`, smoke test. **Umumkan "fondasi siap" (target ±21.00)** | Siapkan akun Kaggle + akses dataset tim; jalankan smoke test dengan config E01 | Siapkan akun Kaggle; jalankan smoke test dengan config E03 | Siapkan akun Kaggle; jalankan smoke test dengan config E07 dan E08 |
| **Sen 23** | Siaga bug pagi. T3 (prompt, validasi, embedding), config E05/E06, mulai **E05** sore. `merge_results.py`, `gradcam.py`, notebook kemiripan | **Mulai E01** | **Mulai E03** | **E09**, lalu **mulai E07** |
| **Sel 24** | E05 selesai → **E06** | E01 selesai → **E02** | E03 selesai → **E04** | E07 selesai → **E08** |
| **Rab 25** | E06 selesai; mulai analisis kesalahan | E02 selesai; jalankan `merge_results.py` → **tabel gabungan E01–E09** | E04 selesai; jalankan notebook kemiripan T1/T2/T3 | E08 selesai; jalankan `gradcam.py` di checkpoint E01 |
| **Kam 26** | **Checkpoint 50%** | | | |

Satu-satunya titik tunggu adalah pengumuman **"fondasi siap" Minggu malam**. Jika molor, lihat rencana cadangan di bagian 15.

**Definisi 50% (eksperimen):** fondasi selesai; E01–E09 selesai; tabel gabungan ada; skrip Grad-CAM dan matriks kemiripan teks berjalan.

### Fase 2 — Melengkapi eksperimen dan analisis (27 Nov – 4 Des)

- E10–E11 (seed tambahan) dan E12; opsional E13.
- Bootstrap CI dan paired bootstrap untuk semua perbandingan utama.
- Grad-CAM final, analisis kesalahan, analisis kemiripan teks.
- **Feature freeze 4 Des:** tidak ada eksperimen baru setelah tanggal ini. (diganti: M05, akhir 7 Des)

### Fase 3 — Penulisan dan presentasi (5–11 Des)

- Laporan (pembagian bab di bagian 13), slide, demo, README repo.
- Review silang: setiap bab dibaca minimal satu anggota lain.
- **Pengumpulan: ±12 Des.** (diganti, lihat revisi di bawah)

### Revisi 6 Des — tenggat 9 Des 2026 23:59 WIB (§16 v1.6)

Feedback dosen 3 Des: (1) belum ada reproduksi baseline paper sehingga komparasi ambigu; (2) proyek terlalu sederhana,
disarankan eksperimen metode selain ZSL. E01c, E10–E13 dibatalkan; A05/A07 dilebur ke Diskusi.

| Hari | Ferri | Fathur | Fayyazi | Seif |
|---|---|---|---|---|
| **Sab 6** — eksperimen ZSL + reproduksi baseline | **E06**; studi literatur metode selain ZSL (N01); kunci config terpilih setelah E02/E06 | **E02**, lalu `merge_results.py` | **B2**; bantu B1 jika macet | **B1** (siapkan kode resmi Hayat) |
| **Min 7** — eksperimen selain ZSL (N01 generalized few-shot, §16 v1.7) | **N01** (X17) | A04 bootstrap + A08 per penyakit | cadangan N01 jika B2 selesai; bahan R04 | A06 Grad-CAM config terpilih |
| **Sen 8** | Review hasil, penyusunan paper/laporan | | | |
| **Sel 9** | Finalisasi paper; penyusunan PPT + demo; **kumpul sebelum 23:59 WIB** (target ±20.00) | | | |

Milestone revisi (status di `docs/tasks-checklist.md`): **M02** demo progress 50% (3 Des, done) · **M03** baseline pipeline lengkap + rencana metode selain ZSL (6 Des) · **M04** eksperimen selain ZSL selesai (7 Des) · **M05** feature freeze + analisis akhir (akhir 7 Des) · **M06** pengumpulan paper + PPT (9 Des 23:59 WIB). Pembagian bab tetap R01–R04 (§13.5).

### Ritme koordinasi

- Pagi: update singkat di grup (kemarin, hari ini, hambatan).
- Malam: push `metrics.json`.
- Rapat 2× seminggu (±30 menit).

---

## 15. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Resize citra molor di Hari 1 | Semua jalur tertahan | Sementara baca citra asli dan resize saat loading; lebih lambat tapi tidak berhenti |
| Fondasi (Ferri) belum selesai Minggu malam | Semua run penuh tertunda | Prioritaskan kode inti + T1 + config E01/E07/E08/E09 dulu agar Fathur dan Seif bisa mulai; T2 menyusul Senin pagi untuk Fayyazi |
| Beban Ferri terlalu besar (fondasi + persiapan + T3) | E05/E06 dan skrip pendukung molor | E05 paling lambat Selasa pagi, E06 Rabu; `gradcam.py` dan notebook kemiripan boleh selesai Rabu; jika tetap molor, E06 digeser ke Fase 2 (ASL prioritas 3 di 10.2) |
| Run penuh terlalu lama | Jadwal Fase 1 meleset | Ukur durasi per epoch saat smoke test; jika perlu turunkan epoch maks ke 6 atau pakai 50% train **seragam untuk semua run** |
| Kuota GPU habis | Run tertunda | Tiap orang pakai akun sendiri; jalankan BCE dulu, ASL setelahnya |
| Urutan label tidak sinkron | Hasil salah tanpa terlihat | Semua skrip impor `labels.py`; `evaluate.py` mengecek bentuk dan urutan |
| Bug di `common/` ditemukan di tengah | Hasil antar-run tidak konsisten | Pemilik file memperbaiki, diumumkan, run terdampak diulang |
| Deskripsi LLM keliru secara klinis | T3 tidak valid | Validasi terhadap ontologi (6.3); simpan versi mentah dan tervalidasi |
| Definisi T2 tidak tersedia untuk sebagian penyakit | T2 tidak lengkap | Urutan fallback DO → RadLex → MeSH; catat sumber per penyakit |
| AUROC unseen mendekati acak | Hipotesis tidak terbukti | Tetap hasil sah; fokus pada perbandingan T1/T2/T3 dan analisis penyebab |
| Waktu habis | Lingkup tidak tercapai | Ikuti urutan prioritas 10.2; E13 dan E12 dibatalkan pertama |

---

