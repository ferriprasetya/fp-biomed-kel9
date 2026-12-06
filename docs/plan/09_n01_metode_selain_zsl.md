# X16: Studi literatur metode selain ZSL dan usulan N01

Ferri, 6 Des 2026. Menjawab feedback dosen 3 Des (§16 v1.6 butir c). Status: **selesai; N01 disepakati tim 6 Des
(§16 v1.7)**, pemilik X17 Ferri (cadangan Fayyazi). Review lengkap tiap paper ada di `docs/papers/` (Ref §17 no. 13–16).

Isi: (1) analisis hasil sejauh ini, (2) studi literatur, (3) pilihan satu metode, (4) rencana N01,
(5) eksperimen gabungan ZSL + few-shot, (6) risiko, (7) saran untuk laporan dan future work, (8) keputusan yang perlu
disepakati, (9) langkah berikutnya, (10) keputusan implementasi X17.

## 1. Ringkasan hasil eksperimen sejauh ini (test, seed 42)

| Run | Teks/Loss | S | U | H | AUROC Pneumonia / Edema / Emphysema / Fibrosis |
|---|---|---|---|---|---|
| E01 | T1 · BCE | 0.726 | 0.563 | 0.635 | 0.516 / 0.670 / 0.556 / 0.510 |
| E03 | T2 · BCE | 0.700 | 0.536 | 0.607 | 0.540 / 0.541 / 0.568 / 0.496 |
| E04 | T2 · ASL | 0.780 | 0.562 | 0.653 | 0.525 / 0.485 / 0.689 / 0.549 |
| E05 | T3 · BCE | 0.670 | 0.572 | 0.617 | 0.659 / 0.644 / 0.516 / 0.468 |
| E07 | T1 · BCE · ResNet50 | 0.732 | 0.540 | 0.621 | 0.515 / 0.694 / 0.487 / 0.465 |
| E08 | supervised (upper bound) | 0.796 | 0.814 | 0.805 | 0.709 / 0.841 / 0.892 / 0.813 |
| E09 | acak (lower bound) | 0.500 | 0.487 | 0.493 | — |

Temuan:
1. **Kriteria minimum tercapai.** Semua run ZSL punya batas bawah CI mAUROC_U > 0,5.
2. **Celah ke supervised besar dan stabil.** U ZSL 0,536–0,572, sedangkan E08 0,814 (selisih ±0,25). Mengganti teks
   (T1/T2/T3) hanya menggeser U ±0,035, jauh lebih kecil dari celah ini.
3. **Sinyal unseen tidak merata.** Tiap run "menang" di satu kelas saja (E01/E07 Edema, E04 Emphysema, E05 Pneumonia)
   dan sering ada kelas < 0,5 (Fibrosis E05/E07, Edema E04). Grad-CAM E01 juga bias ke Edema (`gradcam/NOTES.md`).
4. **Akar masalah ada di ruang teks.** Cos antarkelas mean-pooled PubMedBERT sangat tinggi (T1 0,95, T2 0,98,
   T3 0,993; F11/F14), jadi embedding unseen hampir tidak bisa dibedakan satu sama lain. ZSL mAUROC_U (softmax antar
   4 unseen) 0,45–0,62 mengonfirmasi ini.
5. ASL membantu di T2 (E04 vs E03: S +0,080, H +0,046). Config terpilih sementara: E04 (val S 0,831), dikunci
   setelah E02/E06.
6. Gap val–test mAUROC_S 0,05–0,08 di semua run (split per pasien, test lebih sulit).

Implikasi: hambatannya **bukan backbone** (fitur citra cukup baik untuk seen, dan E08 membuktikan unseen bisa
dikenali dari citra), melainkan **representasi kelas unseen** yang hanya berasal dari teks. Metode alternatif yang
paling informatif adalah metode yang memberi kelas unseen representasi dari sedikit **citra**.

## 2. Studi literatur (2023–2026, memakai ChestX-ray14)

Kriteria: peer-reviewed di venue bereputasi, terbit 2023–2026, ChestX-ray14 dipakai di eksperimen (bukan hanya
disebut). Empat paper lolos dan sudah direview dari PDF (L1–L4). Angka di bawah diambil dari review masing-masing.

| # | Paper (review) | Venue | Pakai ChestX-ray14 | Inti | Relevan dengan tujuan (penyakit baru, label sedikit)? |
|---|---|---|---|---|---|
| L1 | MetaChest, Montalvo-Lezama & Fuentes-Pineda ([review](../papers/montalvo2026_metachest-gfsl.md)) | Vis. Comput. Ind. Biomed. Art 2026 | Ya, 1 dari 4 sumber (+ CheXpert, MIMIC, PadChest) | **Generalized few-shot learning (GFSL)**: BatchBased (backbone beku + head linear di-fine-tune per episode) vs ProtoNet-ML (prototipe embedding); AUROC seen/unseen/HM | **Tinggi**: kelas novel (termasuk Edema, Pneumonia) dikenali dari k citra |
| L2 | Medical MAE, Xiao dkk. ([review](../papers/xiao2023_mae-thorax-cxr.md)) | WACV 2023 | Ya, split resmi | Self-supervised pretraining MAE ViT/DenseNet pada CXR lalu supervised fine-tune; ViT-B MAE mAUC 83,0, DenseNet-121 ImageNet 82,2 | Rendah: supervised 14 label; pretraining memakai citra train ChestX-ray14 termasuk unseen |
| L3 | Foundation Ark, Ma dkk. ([review](../papers/ma2023_foundation-ark.md)) | MICCAI 2023 | Ya, data pretraining + evaluasi | Pretraining multi-dataset dari label heterogen, student-teacher; Ark-6 83,05 di ChestX-ray14 | Rendah: bobot dilatih dengan 14 label (termasuk unseen kita), tidak boleh dipakai |
| L4 | LT-ViT, Marikkar dkk. ([review](../papers/marikkar2023_lt-vit-cxr.md)) | IEEE ICIP 2023 | Ya, split resmi | Token label learnable yang cross-attend ke token citra di ViT; 81,98 di NIH-14 | Rendah: supervised tertutup; idenya berguna untuk future work (§7) |

Ditolak saat screening: BB-GCN (2023, arXiv saja), partial CLIP adaptation (2025, arXiv saja), NIH-CXR-LT
(DALI@MICCAI 2022, di luar rentang tahun, single-label), CXR-LT 2023/2024 (MIMIC, bukan ChestX-ray14), ACPL
(CVPR 2022) dan GCN Chen dkk. (JBHI 2020) karena sebelum 2023. Sureddi dkk. (2026, MAE segmentasi MRI otak) dan
Forecast-MAE (motion forecasting) sempat tertukar saat mencari L2 dan **bukan** paper yang dimaksud; keduanya tidak
dipakai.

Pemakaian L2–L4 di laporan: konteks upper bound supervised ChestX-ray14 (±82–83 mAUC) di Diskusi, dengan catatan
backbone/pretraining berbeda dari E08; L2 juga mendukung pilihan DenseNet-121 dan Grad-CAM (lihat review).

## 3. Pilihan satu metode: Generalized few-shot learning (L1)

| Kriteria | GFSL (L1) | MAE (L2) | Ark (L3) | LT-ViT (L4) |
|---|---|---|---|---|
| Menjawab masalah yang sama (penyakit tanpa/dengan sedikit label) | Ya | Tidak | Tidak | Tidak |
| Berbasis embedding (feedback dosen) | Ya (prototipe di ruang embedding) | Representasi, bukan klasifikasi | Sebagian | Token label |
| Pakai ulang pipeline/checkpoint kita | Ya: backbone ZSL beku, test set dan metrik S/U/H sama | Tidak (ViT baru) | Tidak | Tidak |
| Biaya di Kaggle T4, 1 hari (7 Des) | Ekstraksi fitur ±10–15 menit, head ringan | Pretraining berat | Bobot via formulir | ±1–2 jam/run, tidak menjawab RQ |
| Aman terhadap aturan protokol | Ya, dengan catatan §6 | Pretraining melihat citra unseen | Melihat label unseen | — |

**Dipilih: GFSL.** Pertanyaan baru yang dijawab: *berapa citra berlabel unseen yang setara nilainya dengan
deskripsi teks?* Hasilnya membentuk kurva E09 (acak) → ZSL (k = 0) → GFSL (k = 1…50) → E08 (supervised penuh),
yang lebih kaya untuk laporan daripada menambah varian teks.

## 4. Rencana high-level N01

### 4.1 Setting (sama untuk semua varian)
- **Backbone + proyeksi:** checkpoint config terpilih (sementara E04), **beku**. Model dipilih seperti biasa
  (val mAUROC_S), tidak ada pemilihan ulang.
- **Kelas seen:** tetap memakai embedding teks yang sudah dilatih, sehingga skor seen (dan S) sama dengan run asal.
- **Support set unseen:** k citra positif per unseen, k ∈ {1, 5, 10, 20, 50}, diambil **hanya** dari citra train yang
  dibuang filter unseen (`train_full` minus `train`, 4.283 citra, pasien train saja). Negatif (untuk head linear):
  citra `train` biasa.
- **Episode:** 20 pengambilan support acak per k (seed 42 + i). Lapor mean dan rentang persentil 2,5–97,5 antar
  episode; bootstrap CI test seperti biasa untuk episode median.
- **Evaluasi:** test set penuh yang sama, 14 label, metrik S/U/H via `evaluate.build_metrics`, sehingga langsung
  sebanding dengan E01–E09.
- **Biaya:** ekstraksi embedding `v` sekali (test 25.596 + pool support 4.283 + val), sisanya operasi matriks/head
  kecil, < 1 jam total di T4.
- **Kode:** satu skrip baru `scripts/fewshot.py` yang memakai `make_loader`, `build_model`, `build_metrics` dari
  `common/`; `common/` tidak diubah.

### 4.2 Baseline (replikasi MetaChest pada setting kita)
- **N01a ProtoNet-ML:** prototipe unseen = rata-rata embedding `v` dari k support; skor = cosine(v, prototipe).
  Karena `v` sudah di ruang 768 yang sama dengan embedding teks, prototipe langsung menggantikan `T_c` unseen.
  (Paper memakai jarak Euclidean pada embedding 128-d; kita memakai cosine agar konsisten dengan model ZSL.)
- **N01b BatchBased:** backbone beku, head linear baru untuk 4 unseen, fine-tune 100 langkah, tiap langkah 50%
  support acak, **lr head 0,005**. Alasan 0,005: paper tidak konsisten (Tabel 3 menulis 0,05, Tabel 9 hanya menguji
  0,01/0,005), dan angka Tabel 9 untuk 0,005 identik dengan hasil default Tabel 5/6.
- **Ekspektasi dari paper (Tabel 5):** ProtoNet-ML unggul di 1-shot/1-unseen (HM 73,28 vs 70,32), BatchBased unggul
  di k besar (30-shot 82,57 vs 80,47). Dugaan kita: N01a ≥ N01b pada k ≤ 5, N01b > N01a pada k ≥ 20.
- **Acuan angka hanya kisaran, tidak sebanding langsung:** MetaChest DenseNet-121 224 × 224, 30-shot: S 84,97 /
  U 83,27 / HM 83,17 (Tabel 7). Bedanya: (a) AUROC digabung per episode (semua label seen jadi satu tugas biner),
  bukan rata-rata per penyakit; (b) episode 3–5 kelas dan citra berlabel lain dibuang, sedangkan kita 14 label pada
  test penuh termasuk ±39% No Finding; (c) pemilihan model memakai kelas unseen meta-val, sedangkan kita hanya val
  seen; (d) pemisahan per pasien tidak dilaporkan. Protokol kita lebih ketat; ini poin untuk Diskusi.

### 4.3 Improvement terhadap baseline paper
| Kode | Perubahan | Alasan |
|---|---|---|
| I1 | Backbone domain CXR (ZSL kita, dilatih di 10 seen) vs ImageNet saja | MetaChest Tabel 4: pretraining berpengaruh besar (HM random 78,8 → ImageNet 84,1); kita punya backbone CXR tanpa biaya tambahan |
| I2 | **Fusi prototipe teks + citra** (N01c, §5) | MetaChest menyebut input multimodal sebagai future work; k kecil paling lemah di paper |
| I3 | ASL untuk fine-tune head (N01b) | Positif sangat sedikit vs negatif; ASL sudah membantu di E04 |

Ablasi I1 (fitur ImageNet tanpa training CXR) opsional dan dibatalkan pertama jika waktu habis.

## 5. Eksperimen gabungan ZSL + GFSL: **perlu (N01c), sebagai improvement utama**

Alasan:
1. **Hampir tanpa biaya.** Bobot kelas unseen = `L2(λ·T_c + (1−λ)·proto_c)`. k = 0 sama dengan ZSL (run asal),
   λ = 0 sama dengan N01a. Tidak ada training baru.
2. **Menghubungkan N01 ke RQ1.** Jika fusi > prototipe pada k kecil, teks klinis terbukti tetap berguna walau ada
   sedikit citra. Jika tidak, itu hasil negatif yang tetap informatif dan konsisten dengan cos antarkelas tinggi.
3. **Tanpa fusi, N01 berdiri sendiri** dan terlihat seperti proyek kedua, bukan pengembangan proyek ini.

λ dikunci sebelum run: utama **λ = 0,5**. Sweep λ ∈ {0; 0,25; 0,5; 0,75; 1} dilaporkan sebagai analisis, tidak
dipakai memilih (test tidak boleh dipakai memilih). Teks fusi mengikuti config terpilih; T1 vs T3 opsional.

## 6. Risiko
- **Aturan inductive ZSL.** N01 sengaja memakai k citra unseen, jadi **bukan** ZSL dan harus diberi label setting
  terpisah (few-shot). Yang tetap dijaga: backbone tidak pernah melihat unseen, support hanya dari pasien train,
  test tidak disentuh, pemilihan model tetap val mAUROC_S.
- **Multi-label:** citra support bisa membawa label seen lain (mis. Effusion), sehingga prototipe tercampur fitur
  seen. MetaChest membuang citra dengan kelas lain; kita lapor apa adanya (opsi: filter jika pool cukup).
- **Variansi k kecil** tinggi, jadi wajib 20 episode dan dilaporkan sebagai rentang, bukan satu angka.
- **Checkpoint** bergantung config terpilih final (setelah E02/E06). Jika belum terkunci 7 Des, pakai E04 dan catat.
- **Bobot pretrained CXR lain (Ark, Medical MAE) tidak boleh dipakai** di N01 maupun ZSL: Ark dilatih dengan label
  unseen kita, Medical MAE melihat citra train ChestX-ray14 termasuk citra unseen.

## 7. Saran untuk laporan dan future work
- **Pendahuluan/related work (R01):** posisikan GFSL (k ≥ 1, contoh citra) vs GZSL (k = 0, teks) memakai MetaChest;
  L2–L4 sebagai konteks model supervised/pretraining CXR modern.
- **Diskusi (R04):** upper bound supervised literatur ChestX-ray14 ±82–83 mAUC (Xiao dkk. Tabel 1/6, Ark Tabel 2,
  LT-ViT Tabel 1) vs E08 kita; jelaskan beda protokol (MetaChest memilih model dengan unseen, kita tidak).
- **Future work:** (a) ide LT-ViT: embedding teks kelas (T1/T2/T3) dijadikan query yang cross-attend ke fitur spasial
  citra, menggantikan global average pooling; tetap ZSL dan butuh training ulang, jadi tidak dikerjakan sekarang;
  (b) encoder teks yang lebih diskriminatif daripada mean pooling (cos antarkelas 0,95–0,99), mis. CXR-BERT (E13 yang
  dibatalkan); (c) resolusi lebih tinggi tidak diprioritaskan: MetaChest Tabel 7, DenseNet-121 224 → 512 hanya
  +0,26 HM.

## 8. Keputusan (sudah masuk §16 v1.7, 6 Des 2026)

> - 6 Des 2026 (v1.7, disepakati tim): N01 = **generalized few-shot learning** (Montalvo-Lezama & Fuentes-Pineda,
>   2026; ref 13), detail di `docs/plan/09_n01_metode_selain_zsl.md`. Varian: N01a prototipe, N01b head linear
>   (BatchBased), N01c fusi teks + prototipe (λ = 0,5 dikunci). N01 adalah setting **few-shot**, bukan ZSL: k ∈
>   {1, 5, 10, 20, 50} citra unseen per kelas diambil hanya dari pasien train (`train_full` minus `train`); backbone
>   beku dari config terpilih (tidak pernah melihat unseen); pemilihan model tetap val mAUROC_S; test tidak dipakai
>   memilih λ atau k. Bobot pretrained CXR yang melihat unseen (Ark, Medical MAE) tidak dipakai.

## 9. Langkah berikutnya
| Langkah | Siapa | Kapan |
|---|---|---|
| ~~Sepakati §8, salin ke §16, tentukan pemilik X17~~ (selesai: §16 v1.7, X17 = Ferri) | Tim | 6 Des |
| Kunci config terpilih setelah E02/E06 (atau pakai E04 dan catat) | Ferri, Fathur | 6 Des |
| ~~`plan-experiment` untuk N01a/b/c + `scripts/fewshot.py`~~ (selesai 6 Des, keputusan implementasi di §10) | Ferri | 6–7 Des |
| Run N01 (< 1 jam T4), lalu `analyze-result`; kurva E09 → ZSL → GFSL → E08 untuk A04/A08 dan R03 | Ferri (cadangan Fayyazi) | 7 Des |

## 10. Keputusan implementasi X17 (Ferri, 6 Des 2026)

Detail yang belum ditentukan di §4–5 dan dipilih sebelum run (tidak ada yang dipilih dari test). Semuanya keputusan
implementasi di dalam §16 v1.7, bukan perubahan desain. Kode: `scripts/fewshot.py`; config:
`configs/ferri/N01{a,b,c}_*.yaml`.

| # | Keputusan | Nilai | Alasan |
|---|---|---|---|
| D1 | Checkpoint sumber (`source_run`) | E04 (`E04_T2_asl_densenet121_s42`, val S 0,831), teks fusi T2 | Config terpilih per 6 Des = val mAUROC_S tertinggi di antara run selesai (E06 0,793 < E04). E02 belum selesai; jika E02 melampaui E04, N01 cukup diulang dengan `source_run` baru (±30 menit) dan dicatat |
| D2 | k utama (`k_main`) | 10 | Angka tunggal untuk `metrics.json`/`summary.md`. k = 1 terlalu bervariasi untuk satu angka, k = 50 sudah mendekati "data cukup" dan menjauh dari pertanyaan *sedikit label*; 10 ada di tengah rentang MetaChest (1–30). Semua k tetap dilaporkan sebagai kurva |
| D3 | Episode representatif | episode dengan mAUROC_U median dari 20 episode pada `k_main` | S tidak berubah oleh support (skor seen = run asal), jadi U yang menentukan; median (bukan terbaik) agar tidak optimistis. Episode ini yang di-bootstrap dan disimpan di `scores_*.npy` |
| D4 | Format `metrics.json` | format standar `build_metrics` (episode median, `k_main`) + key `fewshot`: per k mean dan p2,5–p97,5 untuk S/U/H/AUROC 4 unseen, serta `U_episodes`; N01c juga `lam_sweep` | Kontrak §12.3 tetap utuh sehingga `merge_results.py` dan `analyze-result` bisa dipakai tanpa perubahan; kurva per k tetap tersedia tanpa file tambahan |
| D5 | Input head N01b | `v` (768, output proyeksi beku, L2) | Ruang yang sama dengan N01a/N01c sehingga beda antar varian hanya cara membentuk bobot kelas; head 768 → 4 sangat ringan. Beda dari MetaChest (fitur backbone) dicatat sebagai penyimpangan kecil |
| D6 | Training head N01b | Adam, lr 0,005, 100 langkah; tiap langkah 50% support + 64 negatif acak dari pool 2.000 citra `train` (seed 42); loss ASL (γ+ 0, γ− 4, m 0,05) pada 4 kolom unseen; label support = label unseen aslinya | lr/langkah/50% mengikuti §4.2 (MetaChest). Adam = optimizer setara AdamW di `train.py` tanpa weight decay (head kecil, langkah sedikit). Negatif wajib karena tanpa negatif head hanya belajar "semua positif"; 64 = kira-kira ukuran batch training kita. ASL = I3 (§4.3), langsung dipakai di N01b, bukan varian terpisah, untuk menghemat waktu |
| D7 | Skala skor unseen N01a/N01c | `sigmoid(cos(v, w_c)/τ + b)` dengan τ dan b dari E04 | Sama dengan skor seen sehingga GZSL top-k (14 label) sebanding; AUROC per label tidak terpengaruh |
| D8 | Pengambilan support | per kelas unseen k citra positif tanpa pengembalian dari pool (`train_full` minus `train`, 4.283 citra: Pneumonia 794, Edema 1.277, Emphysema 1.279, Fibrosis 1.125), episode i seed 42 + i; support **sama** untuk N01a/b/c | Perbandingan antar varian berpasangan per episode. Citra multi-label tidak difilter (§6); pool cukup untuk k = 50 |
| D9 | Ablasi I1 (fitur ImageNet) | tidak dijalankan | Opsional di §4.3 dan dibatalkan pertama jika waktu habis; deadline 7 Des |

Uji lokal 6 Des (CPU, E04, subset 126 citra, 3 episode): selfcheck lolos; skor seen dari cache vs
`results/E04_.../scores_test.npy` max |Δ| 0,0015; `lam_sweep` λ = 0 identik dengan N01a per episode; λ = 1 U 0,553 vs E04
0,552 di subset yang sama. Angka subset tidak bermakna (pool lokal hanya 19 citra), hanya membuktikan alur.

Perintah Kaggle (repo di-clone, dataset citra dan `akmalfayyazi/e04-t2-asl-densenet121-s42` di-attach):

```bash
python scripts/fewshot.py --config configs/ferri/N01a_T2_proto_densenet121_s42.yaml \
    configs/ferri/N01b_T2_linear_densenet121_s42.yaml configs/ferri/N01c_T2_fusion_densenet121_s42.yaml \
    --set checkpoint=<path best.pt E04 di /kaggle/input>
```

Embedding diekstrak sekali untuk ketiga config; output `results/<run_id>/` (6 file standar).
