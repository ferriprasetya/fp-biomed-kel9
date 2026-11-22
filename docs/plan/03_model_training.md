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
| Batch size | 64 (turunkan ke 32 jika memori tidak cukup; catat di config) |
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

---

