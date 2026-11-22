## 6. Representasi Semantik Kelas (Sisi Teks)

### 6.1 Tiga varian teks

| Kode | Isi per penyakit | Contoh (Effusion) |
|---|---|---|
| **T1** | Nama label | `"pleural effusion"` |
| **T2** | 1–2 kalimat definisi dari ontologi klinis | Definisi dari Disease Ontology; jika tidak ada, RadLex; jika tidak ada, MeSH scope note |
| **T3** | 3–5 kalimat temuan radiologis yang terlihat di rontgen dada frontal, dibangkitkan LLM lalu divalidasi | `"Blunting of the costophrenic angle."`, `"Meniscus-shaped opacity at the lung base."`, … |

Sumber setiap teks T2 dicatat per penyakit di `texts/T2/sources.csv`.

### 6.2 Prompt LLM untuk T3

LLM: **ditentukan tim**. Nama model, versi, tanggal, dan prompt dicatat di `texts/T3/README.md`.

Template prompt (bahasa Inggris, satu penyakit per panggilan):

```
You are a board-certified radiologist.
List 5 radiographic findings that are directly VISIBLE on a frontal (PA/AP)
chest X-ray and indicate {DISEASE}.
Rules:
- One short sentence per finding.
- Describe only what is visible on the image (shape, location, density, borders).
- Do not mention symptoms, causes, treatment, or other imaging modalities.
- Do not mention the disease name in the sentences.
```

Aturan larangan menyebut nama penyakit mencegah embedding hanya "menyalin" T1.

### 6.3 Validasi T3

1. Setiap kalimat dicek terhadap definisi ontologi (T2) dan referensi radiologi umum.
2. Kalimat yang keliru, tidak visual, atau terlalu umum (berlaku untuk banyak penyakit) dibuang atau diperbaiki.
3. Simpan dua versi: `texts/T3/raw.json` (keluaran LLM mentah) dan `texts/T3/validated.json` (yang dipakai).
4. Catat jumlah kalimat yang dibuang per penyakit.

### 6.4 Encoding

- **Encoder utama:** PubMedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`), dimensi 768.
- **Pooling:** mean pooling token (bukan `[CLS]`), lalu normalisasi L2.
- **Banyak kalimat per penyakit (T2/T3):** encode tiap kalimat, rata-ratakan, normalisasi ulang.
- **Output:** `embeddings/class_emb_T{1,2,3}.pt` berukuran **14 × 768**, urutan mengikuti `labels.py`.
- Embedding **dibekukan** (tidak ikut dilatih).
- **Centering (ablasi, default off):** `center_emb: true` → embedding dikurangi rata-rata 10 embedding seen lalu L2 ulang (`common/model.py`). Alasan: cos antarkelas mentah sangat tinggi (rata-rata T1 0,946, T2 0,982) sehingga skor unseen cenderung meniru skor seen; setelah centering ±0,0. Hanya memakai teks seen → tetap inductive. Diuji di E01c; jadi default hanya atas kesepakatan tim (lihat `08_decisions_refs.md` §16, catatan 22 Nov 2026).
- Opsional: CXR-BERT sebagai encoder pembanding.

---

