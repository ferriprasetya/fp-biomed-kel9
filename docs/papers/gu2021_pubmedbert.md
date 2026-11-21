# Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing

| Field | Isi |
|---|---|
| Sitasi | Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. *ACM Transactions on Computing for Healthcare (HEALTH)*, 3(1), Article 2, 1–23 (2:1–2:23; diterbitkan daring Okt 2021, edisi Jan 2022). https://doi.org/10.1145/3458754 *(PDF lokal: `arXiv:2007.15779v6`, 16 Sep 2021, 24 hlm., author's version ACM; equal contribution Gu, Tinn, & Cheng)* |
| File | `docs/papers/pdf/gu2021_pubmedbert.pdf` |
| Ref §17 | 10 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Metode (encoder teks biomedis utama `PubMedBERT` untuk T1/T2/T3 di proyek ini) |

## Ringkasan
Paper menantang asumsi umum bahwa pretraining language model pada domain khusus seperti biomedis tetap diuntungkan oleh *mixed-domain / continual pretraining* yang dimulai dari model domain umum (BERT Wikipedia + BookCorpus) (hlm. 1–2, Gambar 1). Penulis memperkenalkan **PubMedBERT** (arsitektur BERT-BASE, 12 layer transformer, 100 juta parameter, uncased, WordPiece in-domain, whole-word masking 15%) yang dilatih *from scratch* murni pada abstrak PubMed (14 juta abstrak, 3,2 miliar kata, 21 GB), serta menyusun **BLURB** (*Biomedical Language Understanding & Reasoning Benchmark*) yang mencakup 13 dataset pada 6 tipe tugas NLP biomedis (hlm. 6–7, 12–13, Tabel 3 & 5). Pada benchmark BLURB, PubMedBERT mencapai skor agregat `81.16` (dan `81.50` untuk varian `PubMed + PMC` dengan training 60% lebih lama), mengungguli BioBERT (`80.34`), SciBERT uncased (`78.86`), ClinicalBERT (`77.29`), RoBERTa (`76.46`), BlueBERT (`76.27`), dan BERT uncased (`76.11`) (hlm. 14, 18, Tabel 6 & 10). Studi ablasi menunjukkan bahwa kosakata in-domain PubMed mencegah pemecahan istilah medis menjadi subword yang tidak bermakna dan memperpendek panjang token input, sementara *whole-word masking* memberi kenaikan konsisten lintas tugas (hlm. 5, 15–17, Tabel 1, 7–9).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | Pretraining: 14 juta abstrak PubMed (3,2B kata / 21 GB, abstrak <128 kata dibuang; varian tambahan + PMC full text total 16,8B kata / 107 GB). Evaluasi downstream: **BLURB** — 13 dataset publik PubMed pada 6 tipe tugas (NER: BC5-chem, BC5-disease, NCBI-disease, BC2GM, JNLPBA; PICO: EBM PICO; Relation Extraction: ChemProt, DDI, GAD; Sentence Similarity: BIOSSES; Document Classification: HoC; QA: PubMedQA, BioASQ) dengan split train/dev/test masing-masing (hlm. 7–9, 12, 16, Tabel 3) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Tidak ada (seluruh tugas BLURB adalah fine-tuning supervised tertutup) (hlm. 10–13) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | Tidak ada (murni NLP teks biomedis) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | **PubMedBERT** (BERT-BASE, 12 layer, ~100M parameter, uncased, WordPiece vocab dari PubMed, WWM 15%; pretraining 62.500 step, batch 8.192, Adam, slanted triangular LR peak $6\times 10^{-4}$, 10% warm-up / 90% cool-down, 5 hari di 1 DGX-2 16× V100). Representasi kalimat/dokumen downstream memakai token `[CLS]` dengan joint fine-tuning (hlm. 3–4, 11–13, Tabel 5) | PubMedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, 768D), mean pooling token + L2-norm, **dibekukan**; T1/T2/T3 |
| Loss | Pretraining: Masked Language Model (MLM, WWM 15%) + Next Sentence Prediction (NSP) (hlm. 3–4, 13). Fine-tuning: cross-entropy (klasifikasi) atau MSE (regresi BIOSSES), dropout 0,1, Adam (hlm. 10, 13) | BCE / ASL, hanya label seen |
| Pemilihan model | Hyperparameter fine-tuning (lr $\in \{1\text{e-}5, 3\text{e-}5, 5\text{e-}5\}$, batch $\in \{16, 32\}$, epoch 2–60) dituning pada development set memakai subset model representatif (BERT & BioBERT), lalu satu set hyperparameter bersama dipakai untuk seluruh model; hasil test dirata-ratakan dari 10 run (BIOSSES, BioASQ, PubMedQA) atau 5 run (lainnya) (hlm. 13) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| BLURB score (`PubMedBERT` uncased vs pembanding) | Fine-tuning supervised, 13 dataset (macro avg 6 tipe tugas) | PubMedBERT `81.16` vs BioBERT `80.34`, SciBERT uncased `78.86`, SciBERT cased `78.14`, ClinicalBERT `77.29`, RoBERTa `76.46`, BlueBERT `76.27`, BERT uncased `76.11`, BERT cased `75.86` | hlm. 14, Tabel 6 |
| NER entity-level F1 (`PubMedBERT` vs `BioBERT`) | BLURB test set (5 run avg) | BC5-chem `93.33` vs `92.85`; BC5-disease `85.62` vs `84.70`; NCBI-disease `87.82` vs `89.13`; BC2GM `84.52` vs `83.82`; JNLPBA `79.10` vs `78.55` | hlm. 14, Tabel 6 |
| PICO / RE / Doc Cls (`PubMedBERT` vs `BioBERT`) | BLURB test set (5 run avg) | EBM PICO `73.38` vs `73.18`; ChemProt `77.24` vs `76.14`; DDI `82.36` vs `80.88`; GAD `83.96` vs `82.36`; HoC `82.32` vs `81.54` | hlm. 14, Tabel 6 |
| Sentence Similarity Pearson (`BIOSSES`) | BLURB test set (10 run avg) | PubMedBERT `92.30` vs ClinicalBERT `91.23`, BioBERT `89.52`, SciBERT uncased `86.25`, BERT uncased `82.68` | hlm. 14, Tabel 6 |
| QA Accuracy (`PubMedQA` / `BioASQ`) | BLURB test set (10 run avg) | PubMedBERT `55.84` / `87.56` vs BioBERT `60.24` / `84.14`, BERT uncased `51.62` / `70.36` | hlm. 14, Tabel 6 |
| Ablasi vocab & WWM (BLURB score) | Pretraining PubMedBERT | Wiki+Books + WordPiece `79.16`; Wiki+Books + WWM `79.96`; PubMed + WordPiece `79.62`; PubMed + WWM `81.16` | hlm. 15, Tabel 7 |
| Pengurangan panjang input (rata-rata word pieces) | Vocab Wiki+Books vs PubMed | BC5-disease `35.9 → 28.0`; ChemProt `75.4 → 55.5`; DDI `106.0 → 75.9`; BIOSSES `80.7 → 61.6`; BioASQ `702.4 → 541.4` | hlm. 17, Tabel 8 |
| Ablasi continual vs from-scratch (BLURB score) | Sama compute (kecuali kolom 3 = setengah compute) | Wiki+Books→PubMed (vocab umum, BioBERT) `80.34`; Wiki+Books→PubMed (vocab PubMed) `80.03`; PubMed from-scratch (half time) `80.23`; PubMed from-scratch (full, PubMedBERT) `81.16` | hlm. 17, Tabel 9 |
| Efek korpus tambahan PMC full text (BLURB score) | PubMed abstracts vs + PMC (16,8B kata / 107 GB) | `PubMed` `81.16`; `PubMed + PMC` `81.01`; `PubMed + PMC (longer training, 100K steps)` `81.50` | hlm. 16, 18, Tabel 10 |
| Efek adversarial pretraining (BLURB score) | Standard vs + adversarial | `81.16` vs `80.77` (turun umum, kecuali naik di BIOSSES `92.30 → 94.11` dan DDI `82.36 → 83.62`) | hlm. 18–19, Tabel 11 |
| Ablasi fine-tuning NER & RE | Linear vs Bi-LSTM; BIO vs BIOUL vs IO | Linear setara/lebih baik dari Bi-LSTM (ChemProt `77.24` vs `75.40`); IO setara BIO/BIOUL (BC5-disease `85.63` vs `85.62` / `85.59`) | hlm. 19–20, Tabel 12–13 |
| Evaluasi zero-shot, embedding beku (frozen), mean pooling, citra medis / CXR, SD / 95% CI | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **BLURB score**: *macro average* dari skor rata-rata test pada 6 tipe tugas (NER, PICO, relation extraction, sentence similarity, document classification, question answering) agar tugas dengan banyak dataset (seperti 5 dataset NER) tidak mendominasi skor akhir (hlm. 7; hlm. 14, Tabel 6).
- **Metrik per dataset** (hlm. 7, Tabel 3; hlm. 8–9):
  - NER (5 dataset): entity-level F1.
  - EBM PICO: word-level macro F1 antar-elemen PIO (Participants, Intervention, Outcome).
  - Relation Extraction (ChemProt, DDI, GAD) & Document Classification (HoC, 10 top-level cancer hallmarks): micro F1.
  - Sentence Similarity (BIOSSES, skor 0–4): korelasi Pearson (ditampilkan dalam skala 0–100 di tabel hasil).
  - Question Answering (PubMedQA 3-kelas yes/maybe/no, BioASQ 7b yes/no): Accuracy.
- **AUROC, mAP, P/R/F1@k, cosine similarity zero-shot**: tidak digunakan di paper ini.

## Perbedaan protokol dengan proyek ini
- **Joint fine-tuning `[CLS]` vs embedding beku *mean pooling*** → paper selalu melakukan *joint fine-tuning* seluruh bobot PubMedBERT pada tugas NLP terawasi dengan representasi `[CLS]` (hlm. 10–13), sedangkan proyek kita memakai PubMedBERT **dibekukan** (*frozen*) sebagai encoder fitur statis dengan **mean pooling** seluruh token + normalisasi L2 untuk menghasilkan matriks embedding kelas 14 × 768 (`docs/plan/02_text_semantics.md` §6.4). Keunggulan PubMedBERT di BLURB tidak otomatis menjamin geometri ruang embedding beku yang optimal tanpa uji empiris di ZSL kita.
- **Varian korpus `PubMed` vs `PubMed + PMC`** → hasil utama paper (Tabel 6) memakai `PubMedBERT` berbasis abstrak PubMed saja (`81.16`), sedangkan proyek kita menggunakan checkpoint HuggingFace `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` yang sesuai dengan varian `PubMed + PMC` di Tabel 10 (`81.50` dengan training 100K step).
- **Domain literatur PubMed vs teks radiologi klinis** → paper secara eksplisit memisahkan literatur biomedis PubMed dari catatan klinis MIMIC (dan menyingkirkan tugas klinis dari BLURB) karena distribusi bahasanya berbeda (hlm. 6, 14, 22). Pada proyek kita, T1 (nama penyakit), T2 (definisi ontologi), dan T3 (deskripsi temuan radiologis frontal CXR) berada di persimpangan terminologi biomedis dan radiologi klinis.

## Kelemahan / kejanggalan
- **Inkonsistensi angka ukuran korpus PubMed**: teks §2.5 (hlm. 12) menyebut `14 million abstracts, 3.2 billion words, 21 GB`, sementara Tabel 5 (hlm. 13) menuliskan `3.1B words / 21GB`.
- **Tuning hyperparameter tidak per model**: karena biaya komputasi, tuning learning rate, batch size, dan epoch hanya dilakukan pada subset model representatif (BERT dan BioBERT), lalu satu set hyperparameter bersama dipakai untuk seluruh model di setiap dataset (hlm. 13), sehingga model lain mungkin tidak berada di konfigurasi optimal masing-masing.
- **Tanpa simpangan baku (SD), interval kepercayaan, atau uji signifikansi statistik**: meski penulis menekankan varians tinggi antar-seed pada dataset kecil (BIOSSES, BioASQ, PubMedQA) dan merata-ratakan 10 run (atau 5 run untuk dataset lain), tabel hasil hanya melaporkan rata-rata tanpa ukuran sebaran (hlm. 13–15, Tabel 6).
- **Belum mengevaluasi domain klinis maupun representasi beku (zero-shot / feature extraction)**: seluruh dataset BLURB berbasis abstrak PubMed dan diuji lewat fine-tuning; penulis mengakui evaluasi domain klinis serta BERT-LARGE ditunda ke penelitian selanjutnya (hlm. 6, 13, 22).
- **PubMedBERT tidak unggul di seluruh dataset**: PubMedBERT (abstrak) tertinggal dari BioBERT pada NCBI-disease (`87.82` vs `89.13`) dan PubMedQA (`55.84` vs `60.24`) (hlm. 14, Tabel 6).
- **Detail minor editorial di PDF lokal**: typo kurung siku liar `lid-oca-ine]` di Tabel 1 (hlm. 5), inkonsistensi presisi satu angka desimal `82.8` pada sel GAD kolom `PubMed (half time)` di Tabel 9 (hlm. 17), serta placeholder metadata ACM `Vol. 1, No. 1, Article 1 (January 2021)` karena PDF merupakan *author's version* arXiv sebelum penomoran final ACM HEALTH Vol. 3 No. 1 Article 2 (hlm. 1).

## Yang kita pakai atau tiru
- **Pemilihan `PubMedBERT` sebagai encoder teks biomedis utama** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, 768D) di `common/encode_text.py`, `docs/plan/02_text_semantics.md` §6.4, dan dikunci di `docs/plan/08_decisions_refs.md` §16 — didasarkan pada keunggulan pretraining *from scratch* dengan kosakata in-domain PubMed atas BioBERT (yang dipakai Hayat dkk. 2021) dan BERT umum (hlm. 5, 14–15, 18, Tabel 1, 6, 10).
- **Justifikasi kosakata in-domain untuk istilah medis/radiologis** (hlm. 5, Tabel 1; hlm. 17, Tabel 8): mencegah pemecahan (*shattering*) istilah penyakit dan temuan radiologis pada T1/T2/T3 menjadi subword non-biomedis seperti pada BERT/BioBERT.
- **Konteks pemilihan varian `abstract-fulltext` (`PubMed + PMC`)**: didukung Tabel 10 (hlm. 18) yang menunjukkan skor BLURB tertinggi (`81.50`) saat korpus mencakup teks penuh PMC dengan pretraining lebih panjang, sekaligus menjadi catatan diskusi bila di masa depan dibandingkan dengan encoder khusus radiologi (mis. CXR-BERT, §6.4) karena perbedaan domain literatur PubMed vs catatan radiologi klinis (hlm. 6, 14).
