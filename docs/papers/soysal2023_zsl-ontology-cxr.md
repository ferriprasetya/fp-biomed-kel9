# Common Thorax Diseases Recognition Using Zero-Shot Learning With Ontology in the Multi-Labeled ChestX-ray14 Data Set

| Field | Isi |
|---|---|
| Sitasi | Soysal, O. A., Guzel, M. S., Dikmen, M., & Bostanci, G. E. (2023). Common Thorax Diseases Recognition Using Zero-Shot Learning With Ontology in the Multi-Labeled ChestX-ray14 Data Set. *IEEE Access*, 11, 27883–27892. doi:10.1109/ACCESS.2023.3259062 |
| File | `docs/papers/pdf/soysal2023_zsl-ontology-cxr.pdf` |
| Ref §17 | 1 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Acuan utama (paper yang protokolnya diperbaiki proyek ini) |

## Ringkasan
Paper memakai ZSL pada ChestX-ray14 dengan atribut kelas dari ontologi DBpedia (1.258 atribut biner).
ResNet50 dilatih memprediksi vektor atribut 1.258 dimensi (sigmoid + BCE), lalu tiap citra test dicocokkan
ke "kelas" train dengan jarak Euclidean/Cosine/Hamming (hlm. 6–7). "Kelas" di sini adalah **kombinasi label**
(836 kombinasi: 669 train, 167 test), bukan penyakit individual (hlm. 6). Hasil terbaik: precision 23,25%
(exact match) dan 29,59% ("at least one label match") (hlm. 1, 8–9, Tabel 10–11). Tidak ada AUROC.

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | ChestX-ray14, split **acak 80/20 per citra** (split resmi tidak dipakai); tidak ada val terpisah, "matching information in the test data set was taken into account for validation" (hlm. 5) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | 167 kombinasi label di test yang tidak ada di train (hlm. 6); semua 14 penyakit individual tetap terlihat di train | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | ResNet50, resize 224 atau 448 (hlm. 7, Tabel 6) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Vektor atribut biner DBpedia, 1.258 atribut; matriks 836 × 1.258 (hlm. 5–6) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | BCE pada 1.258 atribut (hlm. 7) | BCE / ASL, hanya label seen |
| Pemilihan model | Tidak ada; 24 skenario × beberapa epoch dilaporkan langsung pada test, angka terbaik dipilih (Tabel 5–11) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Precision (exact match kombinasi label) | ZSL kombinasi, skenario 24 (Euclidean, bs 4, 448, HistEq), epoch 80 | 23,25% | hlm. 8, Tabel 10 |
| Precision ("at least one label match") | skenario 23 (Euclidean, bs 4, 448, brightness/contrast 0,5, HistEq) | 29,59% | hlm. 8–9, Tabel 11 |
| Precision skenario 1–21 di banyak epoch | macam-macam | banyak bernilai tetap 16,72 | hlm. 8, Tabel 7–8 |
| AUROC, mAP, F1, H | — | tidak dilaporkan | — |

## Definisi metrik di paper
- Precision = Tp / (Tp + Fp) · 100 (hlm. 8, Pers. 5). Tp = "model correctly predicts the ones in test classes";
  tidak dijelaskan apakah per citra, per kombinasi, atau micro/macro.
- Prediksi = kelas (kombinasi) train dengan jarak terkecil pada "confusion vector" (hlm. 7). Karena setiap citra
  hanya diberi satu prediksi, precision praktis = accuracy top-1 terhadap kombinasi.
- "At least one matching": benar bila minimal satu label kombinasi prediksi ada di ground truth (hlm. 8).
- Perlakuan citra No Finding tidak dijelaskan.

## Perbedaan protokol dengan proyek ini
- **Definisi unseen**: kombinasi label baru, bukan penyakit baru → semua penyakit pernah dilihat; bukan ZSL
  dalam arti standar. Angka tidak sebanding dengan AUROC unseen kita.
- **Split acak per citra**: pasien bisa bocor antara train dan test (112.120 citra dari 30.805 pasien, hlm. 4) → angka optimistis.
- **Tanpa validation set**: hiperparameter/epoch dipilih langsung dari hasil test (Tabel 7–11) → selection bias.
- **Metrik**: precision exact-match tunggal vs mAUROC seen/unseen dan H kita; tidak ada konversi yang sah.
- Semantik biner DBpedia vs embedding teks PubMedBERT; ResNet50 vs DenseNet-121; resolusi terbaik 448 vs 224 kita.

## Kelemahan / kejanggalan
- Tabel 5 menulis kolom "Learning Rate" berisi 0,25/0,5/0,75 dan "Dropout" berisi 0,0001/0,00001, sedangkan teks
  menyebut dropout 0,25 dan 0,5 serta "drop-out was 0,0001 and 0.000001" (hlm. 6–7) → kolom tampaknya tertukar; nilai 0,000001 tidak muncul di tabel.
- Teks menyebut skenario dengan Cosine/Hamming, namun hanya ada klaim Euclidean terbaik tanpa uji statistik (hlm. 9).
- Banyak skenario konstan 16,72% lintas epoch (Tabel 7–8), mengindikasikan prediksi kolaps ke satu kelas; tidak dibahas.
- Persamaan (4) menyatakan citra seen dan unseen disjoint, tetapi tidak ada penanganan pasien.
- Distribusi label (Tabel 2–4) tidak dikaitkan dengan pembentukan 836 kelas; cara memetakan kombinasi ke atribut tidak dirinci.
- Tidak ada kode; data "available from the author upon request" (hlm. 9).

## Yang kita pakai atau tiru
- Ide memakai pengetahuan eksternal (ontologi) sebagai semantik kelas → diteruskan sebagai T2 (definisi ontologi) di `02_text_semantics.md`.
- Kelemahan di atas menjadi motivasi perbaikan protokol di `00_overview.md` §2.2: unseen = penyakit, split per pasien, AUROC.
- Angka 23,25% / 29,59% hanya dikutip sebagai konteks, **bukan** pembanding langsung.
