# <Judul paper>

| Field | Isi |
|---|---|
| Sitasi | Penulis (tahun). Judul. *Venue*, volume, halaman. |
| File | `docs/papers/pdf/<key>.pdf` |
| Ref §17 | No. di `docs/plan/08_decisions_refs.md` §17 (atau "belum terdaftar") |
| Reviewer | <nama> |
| Tanggal review | YYYY-MM-DD |
| Relevansi | Acuan utama / pembanding / metode / latar |

## Ringkasan
3–5 kalimat: masalah, ide utama, hasil utama.

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | | BCE / ASL, hanya label seen |
| Pemilihan model | | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| | ZSL / GZSL | | hlm. X, Tabel Y |

## Definisi metrik di paper
Cara paper menghitung AUROC (ZSL/GZSL), P/R/F1@k, mAP, dan threshold, dengan lokasi.

## Perbedaan protokol dengan proyek ini
- Perbedaan → dampaknya terhadap keterbandingan angka.

## Kelemahan / kejanggalan
-

## Yang kita pakai atau tiru
- Keputusan/ide yang diambil, dan di dokumen mana dipakai.
