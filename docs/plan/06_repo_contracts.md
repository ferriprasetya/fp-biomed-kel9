## 12. Struktur Repo, Antarmuka, dan Format Hasil

### 12.1 Struktur folder

```
fp-biomed-kel9/
├── common/                 # dibekukan setelah Hari 1; perubahan wajib diumumkan
│   ├── labels.py           # urutan 14 label, indeks seen/unseen
│   ├── dataset.py          # Dataset & DataLoader
│   ├── model.py            # backbone + proyeksi + skor cosine similarity
│   ├── losses.py           # BCE, ASL
│   ├── train.py            # loop training, early stopping, simpan output
│   ├── evaluate.py         # semua metrik + bootstrap
│   └── encode_text.py      # encoding teks → class_emb
├── splits/                 # train.csv, val.csv, test.csv (Image Index, Patient ID, 14 label)
├── texts/
│   ├── T1/labels.json
│   ├── T2/definitions.json, sources.csv
│   └── T3/raw.json, validated.json, README.md (LLM, versi, tanggal, prompt)
├── embeddings/             # class_emb_T1.pt, class_emb_T2.pt, class_emb_T3.pt
├── configs/
│   ├── base.yaml
│   └── <nama_anggota>/*.yaml
├── notebooks/<nama_anggota>/
├── results/<run_id>/       # lihat 12.3
├── scripts/
│   ├── merge_results.py
│   └── gradcam.py
└── README.md
```

### 12.2 Kontrak antarbagian

| Antarmuka | Bentuk | Pembuat → Pemakai |
|---|---|---|
| Split | CSV: `Image Index, Patient ID, <14 kolom label 0/1>` | Ferri → semua |
| Dataloader | `(tensor citra 3×224×224, tensor label 14)` | Ferri → semua |
| Teks kelas | `texts/T1`, `texts/T2`, `texts/T3` (lengkap dengan sumber dan prompt) | Ferri → semua |
| Embedding kelas | `class_emb_T1.pt`, `class_emb_T2.pt`, `class_emb_T3.pt`: tensor `14 × 768`, urutan `labels.py`, L2-normalized | Ferri → semua |
| Config run | Satu file YAML siap pakai per eksperimen: `configs/<nama>/<run_id>.yaml`, hanya berisi key yang menimpa `base.yaml`. Run yang dibandingkan hanya boleh berbeda pada variabel yang diuji: jangan mengubah hyperparameter per run atau `base.yaml` (OOM: lapor Ferri dulu, §13.4). Setiap key/nilai baru wajib disertai alasan di `03_model_training.md` §8.4. Smoke: `--set frac=0.02 epochs=1 run_id=SMOKE_<run_id>` agar hasil run penuh tidak tertimpa | Ferri → pemilik eksperimen |
| Prediksi | `scores_*.npy`: array `N × 14` probabilitas, urutan baris = urutan CSV split | `train.py` (Ferri) → semua |
| Metrik | `metrics.json` (12.3): semua metrik utama dan sekunder | `evaluate.py` (Ferri) → semua |
| Tabel gabungan | `scripts/merge_results.py` → `results/summary.csv`: satu baris per run penuh (tanpa SMOKE), kolom config, metrik + CI, AUROC 14 penyakit; hanya dibuat oleh skrip, jangan diedit manual. Urut `run_id`, bukan ranking; jangan memilih run dari kolom test (§10.4) | Ferri (skrip) → Fathur (menjalankan) |

Semua skrip **wajib** mengimpor urutan label dari `common/labels.py`.

### 12.3 Format hasil per run

```
results/<run_id>/
├── config.yaml          # salinan konfigurasi persis
├── metrics.json
├── scores_val.npy       # N_val × 14
├── scores_test.npy      # N_test × 14
├── log.txt
└── checkpoint_link.txt  # URL Kaggle Dataset private <run_id> berisi best.pt (bukan path /kaggle/working)
```

Penamaan `run_id`: `E05_T3_bce_densenet121_s42`.

Contoh `metrics.json`:

```json
{
  "run_id": "E05_T3_bce_densenet121_s42",
  "best_epoch": 6,
  "val": {"mAUROC_S": 0.781},
  "test": {
    "auroc": {"Atelectasis": 0.76, "...": 0.0, "Fibrosis": 0.61},
    "mAUROC_S": 0.78, "mAUROC_U": 0.63, "H": 0.70,
    "mAUROC_S_ci": [0.77, 0.79], "mAUROC_U_ci": [0.61, 0.65], "H_ci": [0.69, 0.71],
    "zsl_mAUROC_U": 0.64,
    "gzsl_at_k": {"k2": {"P": 0.0, "R": 0.0, "F1": 0.0}, "k3": {"P": 0.0, "R": 0.0, "F1": 0.0}},
    "gzsl_at_k_findings": {"k2": {"P": 0.0, "R": 0.0, "F1": 0.0}, "k3": {"P": 0.0, "R": 0.0, "F1": 0.0}},
    "mAP": 0.0
  },
  "train_time_min": 0
}
```

Angka di atas hanya contoh format.

---
