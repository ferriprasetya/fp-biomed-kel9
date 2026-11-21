## 5. Data dan Protokol Seen/Unseen

### 5.1 Dataset

- **ChestX-ray14 (NIH Clinical Center):** 112.120 citra rontgen dada frontal dari 30.805 pasien, 14 label penyakit + "No Finding".
- Label dihasilkan otomatis dari laporan radiologi dengan NLP, sehingga mengandung noise. Ini dicatat sebagai keterbatasan.
- Dataset asli (citra 1024 × 1024, CSV label, split list resmi): https://www.kaggle.com/datasets/nih-chest-xrays/data
- Dataset resize yang dipakai tim (224 × 224): https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized

### 5.2 Daftar label (urutan baku)

Urutan ini **wajib** dipakai di semua file melalui `common/labels.py`:

| Indeks | Penyakit | Status |
|---|---|---|
| 0 | Atelectasis | seen |
| 1 | Cardiomegaly | seen |
| 2 | Effusion | seen |
| 3 | Infiltration | seen |
| 4 | Mass | seen |
| 5 | Nodule | seen |
| 6 | Pneumonia | **unseen** |
| 7 | Pneumothorax | seen |
| 8 | Consolidation | seen |
| 9 | Edema | **unseen** |
| 10 | Emphysema | **unseen** |
| 11 | Fibrosis | **unseen** |
| 12 | Pleural_Thickening | seen |
| 13 | Hernia | seen |

- **Unseen: Pneumonia, Edema, Emphysema, Fibrosis** (mengikuti Hayat dkk., 2021).
- "No Finding" bukan kelas; citra No Finding = vektor label 14 nol.

### 5.3 Split

1. Gunakan `train_val_list.txt` dan `test_list.txt` resmi NIH (terpisah per pasien).
2. Dari train_val, ambil **10% pasien** secara acak (seed 42) sebagai **validation**. Sisanya **train**.
3. Verifikasi otomatis: tidak ada `Patient ID` yang muncul di dua bagian.

### 5.4 Aturan inductive ZSL

| Bagian | Isi |
|---|---|
| **Train** | Hanya citra yang **tidak** memiliki label unseen apa pun. Label yang dipakai: 10 seen |
| **Validation** | Sama seperti train (tanpa label unseen). Dipakai untuk early stopping dan pemilihan model |
| **Test** | **Seluruh** citra test resmi, dengan ke-14 label |

Tidak ada informasi tentang penyakit unseen (citra, label, maupun teksnya) yang dipakai saat training atau pemilihan model.

### 5.5 Preprocessing

- Pakai mirror Kaggle [`khanfashee/nih-chest-x-ray-14-224x224-resized`](https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized) (sudah 224 × 224, grayscale PNG, CC0). Split list resmi diambil dari [`nih-chest-xrays/data`](https://www.kaggle.com/datasets/nih-chest-xrays/data) (disalin ke `splits/`).
- Normalisasi ImageNet (mean/std).
- Augmentasi train: rotasi acak ±10°, sedikit perubahan brightness/contrast. Tidak ada flip vertikal.
- Statistik akhir (jumlah citra train/val/test, distribusi label) dicatat di `results/data_stats.json`.

---

