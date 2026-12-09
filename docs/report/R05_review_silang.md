# R05 — Review silang laporan (konsistensi antarbab + validitas terhadap paper)

Reviewer: Seifeldein Akbar · 9 Des 2026 · cakupan: `R01` (Abstrak, Bab 1–2, Bab 7), `R02` (Bab 3 + Lampiran),
`R03` (Bab 4–5), `R04` (Bab 6), `A06_gradcam_bab5.md`, versi `main` commit `019a45a`.

Cara cek: (a) setiap klaim literatur dicocokkan dengan review di `docs/papers/<key>.md` (angka di sana sudah
diberi halaman/tabel dari PDF); (b) setiap angka hasil dicocokkan dengan `results/summary.csv`,
`results/A04_bootstrap/`, `results/A08_per_disease/`, `results/text_similarity/`, dan `docs/experiments/*/result.md`;
(c) istilah, config terpilih, dan rujukan antarbab dicek silang.

## Ringkasan

- **Angka hasil konsisten antarbab.** S/U/H semua run, CI, paired bootstrap, AUROC per penyakit, dan statistik split
  di R01–R04 cocok dengan file `results/`. Tidak ditemukan angka yang salah salin.
- **Klaim literatur valid** terhadap review paper, dengan beberapa koreksi kecil (Tabel A).
- **Masalah utama yang masih terbuka:** R03 belum memuat B2 dan Grad-CAM, dan nada perbandingan E02 vs B1b berbeda
  antara R03 dan R04 (B1, B2). Keputusan tim soal E02 vs E04 untuk N01/A06 masih berstatus placeholder di R03.

Prioritas: **P1** = harus diperbaiki sebelum dikumpulkan, **P2** = sebaiknya diperbaiki, **P3** = kosmetik.

---

## A. Validitas klaim literatur

| # | Klaim di laporan | Lokasi | Cek ke review paper | Status |
|---|---|---|---|---|
| A1 | Soysal: 1.258 atribut DBpedia, 836 kombinasi, precision 23,25% / 29,59% | R01 §1.2, §2.2 | `soysal2023` hlm. 5–9, Tabel 10–11 | Valid |
| A2 | Soysal, Tabel 4.3: metrik "Precision top-1" | R03 §4.7 | Paper: precision **exact match** dan **at least one label match** dari kombinasi terdekat | **P3**: ganti jadi "Precision (exact match / at least one)" |
| A3 | Hayat: S/U/H 0,79 / 0,66 / 0,72, DenseNet-121 + BioBERT, ranking + alignment + konsistensi | R01 §2.2, R03 §5.4, R04 §6.5 | `hayat2021` hlm. 6–9, Tabel 1 | Valid |
| A4 | Hayat: "split acak 70/10/20 **tanpa pemisahan pasien**" | R01 §1.2 | Paper **tidak menyebut** pemisahan pasien (hlm. 8); R01 §2.7 sudah menulis "Tidak disebut" | Diperbaiki di R01 ("tanpa menyebut pemisahan pasien") |
| A5 | Hayat: pemilihan model via H di validation | R01 §1.2, §2.7 | Benar menurut paper (hlm. 8); kode resmi memilih dari AUROC seen (B1). R03 Tabel 4.3 sudah menulis keduanya | Diperbaiki di R01 (sekarang menyebut paper + kode) |
| A6 | Hayat: test "tanpa No Finding (**10.505** citra)" | R03 Tabel 4.3, R04 §6.5 | Paper menulis test **10.510** (hlm. 8) dan **tidak menyatakan** No Finding dibuang (disimpulkan dari total 45.742). 10.505 adalah jumlah di CSV kode (B1a result.md) | **P2**: tulis "10.510 menurut paper (10.505 di CSV kode resmi); No Finding tidak ikut, disimpulkan dari jumlah citra" |
| A7 | Mahapatra: akurasi S/U/H "86–88%" | R01 §2.2 | Tabel III NIH: S 86,2–87,7, U 85,0–86,8, H 85,6–87,2 | Diperbaiki di R01 ("85–88%"). Ditambah catatan: transductive + backbone di-fine-tune pada CheXpert |
| A8 | CheXzero: 377 ribu pasangan, mean AUC 0,889 CheXpert, setara radiolog | R01 §2.3 | `tiu2022` hlm. 1400–1402, Tabel 1 | Valid |
| A9 | KAD: PubMedBERT + UMLS, zero-shot ChestX-ray14 ≈ 0,79 | R01 §2.3 | `zhang2023` Tabel 1: 0,789 | Valid |
| A10 | Xplainer: ChatGPT + filter radiolog, BioViL, ChestX-ray14 71,73 | R01 §2.3, R02 §3.2 | `pellegrini2023` Tabel 1, Tabel 4 | Valid. Catatan: Xplainer memakai test resmi 25.596 citra, sama dengan test kita (bisa disebut di Bab 6 sebagai konteks) |
| A11 | MetaChest: 479 ribu CXR, k ∈ {1, 5, 15, 30}, "BatchBased hampir selalu lebih baik" | R01 §2.4 | Tabel 5: pada 1-shot ProtoNet-ML lebih baik (HM 73,28 vs 70,32) | Diperbaiki di R01 ("kecuali 1-shot") |
| A12 | MetaChest menyebut multimodal sebagai future work | R01 §2.4, R02 §3.7 | Sesuai review | Valid |
| A13 | Medical MAE 83,0 (ViT), DenseNet-121 ImageNet 82,2; DenseNet lebih unggul untuk lokalisasi Grad-CAM | R01 §2.5 | `xiao2023` Tabel 1, 6; AP25 31,0 vs 18,0 | Valid |
| A14 | Ark 83,05; LT-ViT 81,98 | R01 §2.5, R04 §6.5 | `ma2023` Tabel 2; `marikkar2023` | Valid |
| A15 | ASL default γ+ = 0, γ− = 4, m = 0,05 (MS-COCO) | R02 §3.4 | `ridnik2021` hlm. 3 | Valid |
| A16 | PubMedBERT dilatih dari awal pada PubMed | R01 §2.6, R02 §3.2.3 | `gu2021` | Valid |
| A17 | Lampert: DAP/IAP, Animals with Attributes | R01 §2.1 | `lampert2009` | Valid |
| A18 | ChestX-ray14: 112.120 citra, 30.805 pasien **[3]** | R03 §4.1 | Paper [3] (CVPR 2017) melaporkan **ChestX-ray8** (108.948 citra, 32.717 pasien, 8 kelas); angka 14 label berasal dari rilis NIH yang diperbarui | **P3**: tambahkan "rilis NIH yang diperbarui" atau tautan dataset NIH di samping [3] |
| A19 | Jumlah referensi §17 | R01 §0 | §17 berisi **17** entri (Grad-CAM = [17], dipakai A06) | Diperbaiki di R01 |
| A20 | Ref [9] ResNet belum lengkap; CLIP (τ = 0,07) dan Fleischner tanpa sitasi | R01 §0, R02 catatan | — | **P2**: lengkapi ref [9] di §17 sebelum final (judul, halaman, DOI) — Selesai: ref [9] lengkap, dikutip di R02 §3.2 |

## B. Konsistensi antarbab

| # | Masalah | Lokasi | Pemilik | Usulan | Prioritas |
|---|---|---|---|---|---|
| B1 | §5.4 masih `[TBD: B2 …]`; Tabel 5.4 tidak memuat B2. R01 dan R04 sudah memakai B2 (S/U/H 0,760 / 0,621 / 0,683) | R03 §5.4 | Fathur | Tambah baris B2 ke Tabel 5.4 dan ganti `[TBD]` dengan 1–2 kalimat (U setara E02, S/H lebih rendah, deskriptif, training tanpa No Finding) | **P1** |
| B2 | R03 menulis E02 "sangat dekat dengan B1b … padahal protokol kita lebih ketat", seolah sebanding. R04 §6.5 menegaskan kedekatan ini hanya deskriptif (test, encoder teks BioBERT vs PubMedBERT berbeda) | R03 §5.4 vs R04 §6.5 | Fathur | Samakan dengan R04: tambahkan "deskriptif, test dan encoder berbeda; pembanding yang adil adalah B2" | **P1** |
| B3 | §5.6 Grad-CAM masih placeholder | R03 §5.6 | Fathur (isi dari Seif) | Tempel `A06_gradcam_bab5.md` §5.x (sudah diperbarui: E04 = config terpilih sementara) | **P1** |
| B4 | `[KEPUTUSAN TIM: pertahankan N01/A06 di E04 dengan catatan ini.]` masih placeholder. R02, R03, R04, dan R01 sudah konsisten memakai "E02 terpilih, N01/A06 di E04 karena kronologi" | R03 §5.1 | Tim | Sepakati (usul: pertahankan, waktu tidak cukup untuk ulang N01/A06), catat tanggal di `08_decisions_refs.md` §16, hapus placeholder | **P1** — Selesai 9 Des: pertahankan E04, dicatat v1.8 §16, placeholder R03 §5.1 dihapus |
| B5 | R02 §3.6 merujuk "B1/B2 … dijelaskan bersama protokolnya di §4.7", tetapi §4.7 tidak memuat B2 dan tidak menjelaskan protokol B2 | R03 §4.7 | Fathur | Tambah baris B2 di tabel baseline §4.7: "kode Hayat pada split per pasien kita, pemilihan val S, training tanpa No Finding" | **P2** |
| B6 | Angka N01b k = 10: R01 pakai 0,720 (episode median), R03 Tabel 5.5 pakai 0,718 (rata-rata 20 episode). R04 sudah membedakan | R01, R03 | Seif | Sudah diperbaiki di R01 (dua angka disebut). R03 aman karena sudah memberi label "rata-rata" | — |
| B7 | Augmentasi: R03 §4.1 "tanpa flip vertikal", R02 Tabel 3.4 "tanpa flip". Kode (`common/dataset.py:29`) tidak memakai flip sama sekali | R03 §4.1 | Fathur | Ganti jadi "tanpa flip" | P3 |
| B8 | A06 menyebut E04 sebagai "config terpilih" | A06 §5.x | Seif | Sudah diperbaiki | — |
| B9 | Temuan scheduler (lr baru turun di epoch early stopping, sehingga efektif lr konstan) ada di R02 §3.5 tetapi belum masuk keterbatasan Bab 6, sesuai catatan R02 | R04 §6.7 | Fayyazi | Tambah 1 kalimat di §6.7 poin kedua | P2 |
| B10 | Rentang Hernia "0,80–0,85 pada E02 dan E04"; nilai sebenarnya 0,801 / 0,855 | R03 §5.3 | Fathur | "0,80–0,86" | P3 |
| B11 | Istilah "ko-occurence" (salah eja dan campuran bahasa) | R04 §6.2 | Fayyazi | "co-occurrence" (istilah teknis tetap bahasa Inggris) | P3 |
| B12 | "Studi supervised yang dirangkum dalam brief" | R04 §6.5 | Fayyazi | Ganti "brief" dengan "Bab 2.5" | P3 |
| B13 | Catatan internal ("Catatan untuk tim", "Catatan integrasi", "Sumber internal") masih ada | R02 akhir, R04 akhir | Ferri, Fayyazi | Hapus saat penggabungan laporan | P2 (saat merge) — R02 selesai; R04 masih |
| B14 | Bab 7 Kesimpulan ada di R01 sebagai draft; kerangka menulis penulis Fayyazi / Seif | R01 | Fayyazi + Seif | Fayyazi cek kesesuaian dengan nada Bab 6 | P2 |

## C. Yang sudah konsisten (tidak perlu diubah)

- Config terpilih E02 (val mAUROC_S 0,8333 vs E04 0,8310) disebut sama di R01, R02, R03, dan R04.
- Status hipotesis sama di R01 §1.4, R03 §5.7, R04 §6.1–6.3, dan Bab 7: H1 terbatas atau tidak didukung, H2 tidak
  didukung, H3, H4 (U, H), dan H5 didukung.
- Kemiripan teks: R02 Tabel 3.3, R04 §6.2, A06, dan R01 cocok dengan `results/text_similarity/` (T3 unseen → seen
  terdekat 0,9938–0,9965).
- Statistik split (73.901 / 7.904 / 25.596; 4.283 citra dibuang) sama di R02 §3.7, R03 Tabel 4.1, dan B2.
- Setting N01 dipisahkan jelas sebagai few-shot (bukan ZSL) di R02 §3.7, R03 §4.3/§5.5, dan R04 §6.6. Ini memenuhi
  catatan kerangka R01 §0.

## D. Tindak lanjut

1. Fathur: B1–B3, B5 (P1/P2), lalu B7, B10.
2. Tim: putuskan B4 dan catat di §16.
3. Fayyazi: B9, B11, B12, B14.
4. Seif: lengkapi ref [9] (A20) bersama Ferri; perbaikan R01/A06 di Tabel A dan B sudah dilakukan dalam commit ini.

## E. Tindak lanjut naskah — 9 Desember 2026

Perbaikan A2, A6, A18, B1–B3, B5, B7, B9–B14 telah diterapkan pada naskah.
B2 ditambahkan ke protokol dan hasil; perbandingan dibatasi sebagai deskriptif. Grad-CAM
diintegrasikan dengan batasan kausal dan multi-label. Kesimpulan Bab 7 diselaraskan dengan Bab 6.
Catatan internal R04 dihapus. B4 dan A20 sudah selesai sebelumnya sesuai tabel di atas.
Ringkasan dan daftar tindak lanjut sebelumnya merekam kondisi saat review awal, bukan status terbaru.

## F. Review bab tulisan Seif oleh Ferri — 9 Desember 2026

Reviewer: Ferri Adi Prasetya · cakupan: `R01` (Abstrak, Bab 1–2, Bab 7) dan `A06_gradcam_bab5.md`, versi `main`
commit `4047857`. Cara cek sama dengan bagian A–B.

**Angka: semua cocok.** Abstrak dan §1.4 (E02 S/U/H + CI, ΔU vs E09/E08, ΔU T2/T3 vs T1, ΔU T3 − T1 BCE) cocok
dengan `results/A04_bootstrap/`; B1a/B1b/B2 cocok dengan `docs/experiments/summary.md`; Tabel A06 (top-1 0,27/0,35,
per label, korelasi 0,76/0,85) dan hitungan 80/100 (E01 → Edema), 56 + 35 (E04 → Pneumonia/Fibrosis), Emphysema 0
cocok dengan `results/A06_gradcam/summary.csv` dan `confusion_E0*.csv`; AUROC Emphysema E04 0,689 dan cosine
antarkelas 0,95/0,98/0,99 cocok. Rumus target Grad-CAM (cos/τ + b) sesuai `common/model.py:44`.

| # | Masalah | Lokasi | Pemilik | Usulan | Prioritas |
|---|---|---|---|---|---|
| F1 | Abstrak menulis Grad-CAM "**menunjukkan** bahwa model menangkap sinyal kelainan umum, bukan identitas penyakit", dan §1.4 "Grad-CAM **memberi petunjuk penyebabnya**". Ini lebih kuat dari R03 §5.6 dan Bab 7 ("konsisten dengan dugaan … belum membuktikan penyebabnya"), dan tidak menyebut bahwa Grad-CAM dijalankan pada E01/E04, bukan E02 | R01 Abstrak, §1.4 | Seif | Abstrak: "… **konsisten dengan dugaan** bahwa model lebih menangkap sinyal kelainan umum daripada identitas penyakit (Grad-CAM pada E01/E04)". §1.4: "Grad-CAM **sejalan dengan** temuan ini: …" | **P1** |
| F2 | Abstrak: "Reproduksi kode Hayat dkk. pada protokol kami memberi unseen yang setara (0,621)" tanpa catatan bahwa perbandingan ini deskriptif (B2 tidak masuk paired bootstrap A04, training tanpa No Finding). §1.4 dan Bab 7 sudah memberi catatan ini | R01 Abstrak | Seif | Tambah "(perbandingan deskriptif)" | P2 |
| F3 | H1–H5 tidak dinyatakan di laporan sebelum Bab 5. §1.3 hanya merujuk ke `00_overview.md` §3.3 (dokumen internal), padahal R03 §5.7 dan Bab 6 memakai status H1–H5 | R01 §1.3 | Seif | Salin 5 hipotesis (1 baris per hipotesis) dari `00_overview.md` §3.3 ke §1.3, lalu hapus kalimat rujukan internal | P2 |
| F4 | §2.4 menjanjikan "perbedaan protokol MetaChest … dibahas di Bab 6", tetapi R04 tidak menyebut MetaChest sama sekali | R01 §2.4 / R04 §6.6 | Seif / Fayyazi | Pilih salah satu: tambah 1 kalimat di R04 §6.6 (MetaChest memilih model dengan kelas unseen meta-validation dan AUROC digabung per episode, sehingga angkanya tidak sebanding), **atau** hapus "dibahas di Bab 6" dari R01 | P2 |
| F5 | Konten internal masih ada: baris status/"Sumber:" di header, §0 Kerangka laporan beserta catatannya (catatan ref 9 sudah usang karena A20 selesai), kalimat "tidak disalin di sini …" di §1.3 | R01 | Seif | Hapus saat penggabungan laporan (sama dengan B13) | P2 (saat merge) |
| F6 | `A06_gradcam_bab5.md` sudah usang: R03 §5.6 memakai versi yang sudah diperhalus ("konsisten dengan kemungkinan pengaruh geometri embedding teks", "belum membuktikan penyebab"), sedangkan A06 masih menulis "lebih ditentukan oleh geometri embedding teks daripada oleh isi citra" dan "model menyorot satu area kelainan paru yang sama" | `A06_gradcam_bab5.md` | Seif | Tandai di header "digantikan oleh R03 §5.6" (atau hapus file) supaya versi lama tidak ikut ditempel | P3 |
| F7 | Skala angka literatur campur: §1.1 "0,82–0,83", §2.5 "82–83", "83,0", "81,98" (persen). Bab 7 juga menulis "Grad-CAM dilakukan pada E04", padahal E01 dan E04 | R01 §1.1, §2.5, Bab 7 | Seif | Seragamkan ke satu skala (mis. 0,82–0,83 dan 0,830/0,8305/0,8198), dan ubah jadi "pada E01 dan E04" | P3 |

Yang sudah baik: posisi proyek (§2.7) konsisten dengan §1.2 dan R03 Tabel 4.3; pemisahan ZSL (k = 0) vs few-shot
(k ≥ 1) jelas; Bab 7 sudah selaras dengan nada Bab 6 (B14).

**Tindak lanjut Seif — 9 Desember 2026.** F1–F7 diterapkan: F1 Abstrak dan §1.4 diperhalus ("konsisten dengan
dugaan", "sejalan … tanpa membuktikan penyebabnya", menyebut E01/E04); F2 Abstrak menambah "perbandingan deskriptif";
F3 H1–H5 disalin ke §1.3, rujukan internal dihapus; F4 perbedaan protokol MetaChest dijelaskan langsung di §2.4
(rujukan "dibahas di Bab 6" dihapus); F5 catatan ref 9 yang usang diganti dengan penanda konten internal (§0, header)
yang dihapus saat merge; F6 `A06_gradcam_bab5.md` ditandai usang, digantikan oleh R03 §5.6; F7 angka literatur
diseragamkan ke skala 0–1 dan Bab 7 menyebut "E01 dan E04".
