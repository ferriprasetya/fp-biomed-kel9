## 7. Arsitektur Model

### 7.1 Diagram

```
                  ┌─────────────────────── SISI TEKS (offline, sekali) ───────────────────────┐
                  │  nama / definisi / deskripsi LLM  ──►  PubMedBERT (beku)  ──►  T ∈ R^{14×768} │
                  └───────────────────────────────────────────────────────────────────────────────┘
                                                                                     │
citra 224×224 ──► Backbone (DenseNet-121, pretrained ImageNet) ──► f ∈ R^{1024}      │
                                         │                                            │
                                         ▼                                            ▼
                         Proyeksi MLP: 1024 → 512 → 768, ReLU  ──► v (dinormalisasi L2)
                                                                     │
                                         logit_c = cos(v, T_c) / τ + b   untuk tiap penyakit c
                                                                     │
                                              Training: hanya c ∈ seen (10) → BCE / ASL
                                              Inferensi: semua c (14) atau unseen (4)
```

### 7.2 Komponen

| Komponen | Spesifikasi |
|---|---|
| Backbone utama | DenseNet-121 pretrained ImageNet, lapisan klasifikasi dibuang, output 1024 |
| Backbone pembanding | ResNet50 pretrained ImageNet, output 2048 |
| Proyeksi | MLP 2 lapis: `in → 512 → 768`, ReLU, dropout 0,2 |
| Skor | Cosine similarity antara `v` dan embedding teks tiap penyakit |
| Temperatur τ | 0,07 (tetap) |
| Bias b | Skalar yang dipelajari, inisialisasi 0. Menggeser titik tengah sigmoid agar skor tidak terkunci di 0,5 saat cos = 0 |
| Probabilitas | `p_c = sigmoid(logit_c)` |
| Centering `T` (opsional) | `center_emb: false` (default). Jika `true`: `T_c ← L2(T_c − mean_seen T)` sebelum disimpan sebagai buffer; ablasi E01c (lihat `02_text_semantics.md` §6.4) |

### 7.3 Mengapa desain ini memungkinkan zero-shot

Model tidak punya neuron output per penyakit. Setiap penyakit hanya diwakili embedding teksnya. Saat inferensi, embedding penyakit unseen cukup ditambahkan ke matriks `T`, dan skor dihitung dengan cara yang sama. Pengetahuan dari penyakit seen ditransfer lewat ruang embedding teks yang dipakai bersama.

### 7.4 Upper bound supervised (pembanding)

DenseNet-121 dengan linear head 14 output + sigmoid, dilatih dengan ke-14 label dan semua citra train. Model ini **melihat** penyakit unseen, sehingga hanya berfungsi sebagai upper bound, bukan pesaing.

---

## 8. Training dan Pemilihan Model

### 8.1 Hiperparameter default

| Parameter | Nilai |
|---|---|
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-4 (backbone dan kepala) |
| Batch size | 64 (OOM: lapor Ferri, jangan diubah per run; §12.2) |
| Epoch maksimum | 10 |
| Early stopping | Patience 2 terhadap mean AUROC seen di validation |
| Scheduler | ReduceLROnPlateau, faktor 0,1, patience 1 |
| Mixed precision | Aktif (AMP) |
| Seed | 42 untuk run inti; 43 dan 44 untuk pengulangan |
| Urutan data | Loader training (`train=True`, termasuk `train_full` E08) di-shuffle; val/test berurutan sesuai CSV (urutan `scores_*.npy`) |

### 8.2 Loss

- **BCE:** rata-rata BCE atas 10 penyakit seen.
- **ASL** (Ridnik dkk., 2021): `γ+ = 0`, `γ- = 4`, clip `m = 0,05` (nilai default paper ASL).

Loss **hanya** dihitung pada penyakit seen.

### 8.3 Pemilihan model

- Checkpoint terbaik = epoch dengan **mean AUROC seen tertinggi di validation**.
- Label unseen **tidak** dipakai untuk pemilihan model, tuning hiperparameter, maupun threshold.
- Test set hanya dievaluasi **sekali** per run, setelah checkpoint dipilih.

### 8.4 Alasan setiap nilai config

Alasan ditulis 22 Nov 2026, setelah nilai dipilih dan E03 selesai. Nilai **tidak dituning** dan sama untuk E01–E06 agar
selisih antar-run berasal dari teks/loss; karena itu nilai ini tidak diklaim optimal. Kolom Dasar:
**L** = ada di paper (lokasi menurut PDF lokal), **K** = kendala/kebutuhan teknis, **P** = pilihan praktis proyek tanpa bukti
langsung. Kesamaan nilai dengan paper bukan bukti nilai itu optimal di sini. Key baru atau nilai baru wajib ditambah di tabel ini.

| Key / komponen | Nilai | Dasar | Alasan |
|---|---|---|---|
| `model` | `zsl`; `supervised` hanya E08 | K | ZSL tidak punya neuron per penyakit (§7.3); E08 = upper bound (§7.4) |
| `backbone` | `densenet121` | L | Dipakai Hayat dkk. (hlm. 8); end-to-end lebih tinggi dari frozen (Tabel 4, hlm. 11). `resnet50` hanya E07/E12 untuk RQ3 |
| `text` | T1 / T2 / T3 | — | Variabel uji RQ1; alasan tiap teks di `02_text_semantics.md` §6 dan `texts/T3/README.md` |
| `loss` | `bce` / `asl` | L | Variabel uji RQ2. BCE = baseline multi-label sederhana; ASL untuk ketimpangan positif–negatif (Ridnik dkk. hlm. 1–2) |
| ASL `γ+`, `γ-`, `m` | 0, 4, 0,05 | L | Setting MS-COCO Ridnik dkk. (Tabel 2, hlm. 6; hlm. 11). Keterbatasan: kelas dan imbalance berbeda dari CXR |
| `center_emb` | `false` | P | Default tanpa transformasi tambahan; centering diuji terpisah di E01c (§6.4 di `02_text_semantics.md`) |
| `tau` | 0,07 | P | cos hanya −1..1, perlu skala agar sigmoid tidak datar (logit ±14,3). 0,07 = titik awal yang umum dipakai CLIP (sumber sekunder; paper asli CLIP belum diperiksa). Di CLIP τ dipelajari dan dipakai dengan softmax, di sini tetap dan sigmoid |
| Bias `b` | dipelajari, awal 0 | K | Tanpa bias, cos = 0 terkunci di probabilitas 0,5 (§7.2), padahal mayoritas label negatif |
| Proyeksi | `in → 512 → 768`, ReLU | K, P | 768 = dimensi PubMedBERT, agar teks beku tanpa proyeksi. 512 = bottleneck hemat parameter (P), bukan syarat teknis. Hayat dkk. memakai 3 lapis ke 128 (hlm. 8) |
| `dropout` | 0,2 | P | Regularisasi ringan pada MLP. Huang dkk. memakai 0,2 (hlm. 5–6), tetapi di layer konvolusi dan training dari nol |
| Optimizer, `lr` | AdamW, 1e-4 | L | KAD fine-tuning: AdamW 1e-4 (Zhang dkk. hlm. 10); 1e-4 juga ada di ruang pencarian Hayat dkk. (hlm. 8) |
| `weight_decay` | 1e-4 | P | Regularisasi kecil; nilai sama di Huang dkk. (hlm. 5), tetapi dengan SGD |
| `batch_size` | 64 | L, K | Dipakai KAD (hlm. 10) dan CheXzero (hlm. 1405); muat di T4 pada smoke test dan E03 |
| `epochs` | 10 | K | Batas kuota GPU Kaggle. E03: ±6,3 menit/epoch, puncak epoch 8, berhenti oleh early stopping di epoch 10. Run dengan `best_epoch` = 10 berarti mungkin belum konvergen |
| `patience` | 2 | K | Menghemat GPU pada maksimum 10 epoch |
| `lr_factor`, `lr_patience` | 0,1, 1 | P | Menurunkan lr 10× saat val berhenti naik. Keterbatasan: lr baru turun pada epoch buruk ke-2, saat `patience: 2` juga menghentikan training, sehingga scheduler **hampir tidak berpengaruh** (terlihat di log E03). Tidak diubah agar sebanding dengan E03 |
| `amp` | `true` | K | Hemat memori dan waktu GPU |
| `seed` | 42 | P | Konvensi; yang penting sama antar-run. 43 dan 44 untuk pengulangan |
| `frac` | 1.0 | K | Run penuh; 0,02 hanya smoke test |
| `num_workers` | 2 | K | Pilihan aman di CPU Kaggle yang terbatas; tidak memengaruhi variabel uji |
| `train_split`, `val_split` | `train`, `val` | K | Inductive ZSL (§5.4). E08 memakai `*_full` karena memang melihat label unseen |
| `image_dir` | `null` | K | Path dicari otomatis, tidak terikat mesin |
| `n_boot` | 1000 | L | Sama dengan KAD (Zhang dkk. hlm. 10) |
| Resolusi | 224 × 224 | L, K | Ukuran input backbone; KAD ResNet-50 224 → 512: AUC 0,789 → 0,788 (Tabel 2, hlm. 6). Hemat komputasi |
| Split + pemilihan checkpoint | per pasien; val mAUROC-S | L | Hindari kebocoran pasien; hanya kelas training untuk memilih (Lampert dkk. hlm. 5–6). Protokol split sama dengan KAD (hlm. 7) |
| Augmentasi | rotasi ±10°, brightness/contrast 0,1 | P | Variasi posisi dan exposure yang wajar; tanpa flip karena posisi jantung asimetris |
| Encoder teks | PubMedBERT beku | L, K | Pretraining pada teks biomedis (Gu dkk. 2021). Beku agar T1/T2/T3 memakai encoder yang sama dan 14 teks tidak overfit |
| Pooling teks | mean, L2 | P | Memakai semua token; `[CLS]` mentah tanpa fine-tuning belum tentu mewakili kalimat. Gu dkk. memakai `[CLS]` yang di-fine-tune, jadi bukan bukti langsung. Keterbatasan: cos antarkelas sangat tinggi |
| Key N01 (`source_run`, `checkpoint`, `fewshot`, `shots`, `episodes`, `k_main`, `lam`, `lam_sweep`, `head_*`, `n_neg_*`, `only_existing`) | lihat config `configs/ferri/N01*` | L, P | Hanya untuk `scripts/fewshot.py` (N01, few-shot); nilai dan alasan per key di `09_n01_metode_selain_zsl.md` §10 |

---
