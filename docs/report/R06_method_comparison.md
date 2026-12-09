# R06 — Analisis Komparasi Metode Lintas Paradigma & Paper Referensi

Dokumen ini menyusun perbandingan sistematis antara eksperimen proyek ini (E01–E09, B1/B2, N01) dengan 11 paper referensi klasifikasi *chest X-ray* (CXR) lintas empat paradigma (**Supervised**, **Vision–Language / VLM**, **Generalized Few-Shot / GFSL**, dan **Label-Only ZSL/GZSL**). Seluruh data diverifikasi dari catatan review lokal di `docs/papers/*.md` dan hasil eksperimen di `docs/report/R01`–`R04`.

---

## 1. Tabel Komparasi Lintas Paradigma (Method Comparison)

Legenda kriteria: **✓** = terpenuhi penuh · **(✓)** = terpenuhi sebagian / dengan catatan · **✗** = tidak terpenuhi · **—** = tidak relevan (*not applicable*).

| Paradigma | Metode | Backbone / Encoder | Tanpa Laporan (`No Rep.`) | Unseen Level Penyakit (`Unseen`) | Split Per Pasien CXR14 (`Pat.`) | Seleksi Induktif (`Ind.`) | Uji Sumber Teks (`Text`) | Hasil Utama (Metrik & Cakupan) |
|---|---|---|:-:|:-:|:-:|:-:|:-:|---|
| **Supervised** | Wang dkk. (2017) [3] | ResNet-50 | ✓ | ✗ | ✓ | — | ✗ | CXR8 AUC 0,56–0,81 (8 kelas) |
| **Supervised** | Xiao dkk. (2023, Med. MAE) [14] | ViT-B/16 (MAE 0,5M CXR) | ✓ | ✗ | ✓ | — | ✗ | CXR14 mAUC **0,830** (14 kelas) |
| **Supervised** | Ma dkk. (2023, Ark-6) [15] | Swin-B (multi-dataset 704K) | ✓ | ✗ | ✓ | — | ✗ | CXR14 mAUC **0,831** (14 kelas) |
| **Supervised** | Marikkar dkk. (2023, LT-ViT) [16] | ViT-S + Label Tokens | ✓ | ✗ | (✓) | — | ✗ | CXR14 mAUC **0,820** (14 kelas) |
| **VLM** | Tiu dkk. (2022, CheXzero) [4] | ViT-B/32 + CLIP (MIMIC) | ✗ | ✓ | (✓) | ✗ | ✗ | CheXpert mAUC **0,889** (5 cls; tanpa CXR14) |
| **VLM** | Zhang dkk. (2023, KAD) [5] | ResNet-50 + UMLS-PubMedBERT | ✗ | ✓ | ✓ | (✓) | ✗ | CXR14 ZS mAUC **0,789** (13S/1U) |
| **VLM** | Pellegrini dkk. (2023, Xplainer) [6] | BioViL + ChatGPT obs. | ✗ | ✓ | ✓ | (✓) | (✓) | CXR14 ZS mAUC **0,717** (14 kelas) |
| **GFSL** | Montalvo-Lezama (2026, MetaChest) [13] | MobileNetV3 / DenseNet-121 | ✓ | (✓) | ✗ | ✗ | ✗ | 4-dataset HM **0,853** (30-shot, 5-way) |
| **ZSL/GZSL** | Soysal dkk. (2023) [1] | ResNet-50 + DBpedia (1.258 atr.) | ✓ | ✗ | ✗ | ✗ | ✗ | CXR14 Prec. **23,25%** (kombinasi label) |
| **ZSL/GZSL** | Hayat dkk. (2021, CXR-ML-GZSL) [2] | DenseNet-121 + BioBERT | ✓ | ✓ | ✗ | (✓) | ✗ | CXR14 AUROC S **0,79** / U **0,66** / H **0,72** |
| **ZSL/GZSL** | Mahapatra dkk. (2025, ML-GZSL) [12] | ResNet-101 + WGAN-GP + BioBERT/MedCLIP | ✓ | (✓) | ✓ | ✗ | ✗ | CXR14 Acc. S **88,3%** / U **87,2%** / H **87,7%** (7S/7U) |
| **ZSL/GZSL** | **Proyek ini (E02 ZSL / N01b FS)** | DenseNet-121 + PubMedBERT (T1–T3) | **✓** | **✓** | **✓** | **✓** | **✓** | CXR14 AUROC ZSL: S **0,787** / U **0,621** / H **0,694** · N01b ($k$=10): U **0,718** |

---

## 2. Catatan Detail Kriteria per Paper

### A. Paradigma Supervised (Konteks *Upper Bound*)
- **Wang dkk. (2017) [3]:** Memperkenalkan dataset NIH ChestX-ray8/14 dan split resmi per pasien. Model ResNet-50 (W-CEL) pada 8 kelas mencapai AUROC per penyakit 0,56–0,81 (tidak melaporkan mAUROC 14 kelas).
- **Xiao dkk. (2023, Medical MAE) [14]:** Self-supervised MAE pada 0,5M CXR + fine-tuning supervised pada split resmi ChestX-ray14 mencapai mAUC 0,830 (ViT-B/16) dan 0,822 (DenseNet-121 ImageNet). Juga menunjukkan DenseNet-121 lebih unggul dari ViT pada lokalisasi Grad-CAM (AP25 31,0 vs. 18,0).
- **Ma dkk. (2023, Foundation Ark) [15]:** Cyclic pretraining multi-dataset (704K CXR) pada Swin-B mencapai mAUC 0,8305±0,09 pada ChestX-ray14.
- **Marikkar dkk. (2023, LT-ViT) [16]:** ViT-S dengan *auxiliary label tokens* mencapai mAUC 0,8198 pada ChestX-ray14 ("official 80/20 split", namun tidak merinci validation split maupun kriteria pemilihan checkpoint → diberi `(✓)` pada `Pat.`).
- **Hubungan dengan eksperimen kita:** Upper bound supervised internal kita (**E08**, DenseNet-121, BCE, 14 kelas) mencapai mAUROC keseluruhan **0,815** (seen 0,815 / unseen 0,814), konsisten dengan kisaran literatur supervised DenseNet-121 ImageNet (0,822). Bobot pretrained MAE/Ark tidak kami pakai karena sudah terpapar citra/label unseen ChestX-ray14.

### B. Paradigma Vision–Language (VLM Berbasis Laporan Radiologi)
- **Tiu dkk. (2022, CheXzero) [4]:** Contrastive CLIP pada 377.110 pasangan citra–laporan MIMIC-CXR. Validasi pada CheXpert val berlabel (`Ind.` = ✗), uji pada CheXpert (0,889) & PadChest (tidak diuji pada ChestX-ray14 → `Pat.` = `(✓)`).
- **Zhang dkk. (2023, KAD) [5]:** PubMedBERT di-fine-tune pada UMLS + contrastive pretraining MIMIC-CXR + Disease Query Network. Zero-shot ChestX-ray14 mencapai mAUC 0,789, namun 13 dari 14 kelas sudah pernah dilihat oleh DQN saat pretraining MIMIC-CXR (hanya *Fibrosis* yang benar-benar unseen), dan kriteria pemilihan checkpoint pretraining tidak dilaporkan (`Ind.` = `(✓)`).
- **Pellegrini dkk. (2023, Xplainer) [6]:** BioViL (pretrained MIMIC-CXR) + deskriptor observasi visual dari ChatGPT yang disaring radiolog. Pada test set resmi ChestX-ray14 (25.596 citra) mencapai mAUC 0,7173 (Pneumonia 0,708, Edema 0,815, Emphysema 0,740, Fibrosis 0,623). Ablasi desain prompt dilakukan pada CheXpert val (`Ind.` = `(✓)`), dan membandingkan prompt mentah vs. tersaring (`Text` = `(✓)`).
- **Hubungan dengan eksperimen kita:** Ketiga VLM memerlukan ratusan ribu pasangan citra–laporan radiologi, sedangkan skenario kita murni *label-only*. Hasil per kelas Xplainer pada test set NIH yang sama mengonfirmasi bahwa *Fibrosis* adalah kelas paling sulit bahkan bagi VLM berbasis laporan (0,623) dan *Edema* paling mudah (0,815).

### C. Paradigma Generalized Few-Shot Learning (GFSL)
- **Montalvo-Lezama & Fuentes-Pineda (2026, MetaChest) [13]:** GFSL multi-label pada 479.215 CXR gabungan 4 dataset; *BatchBased* mengungguli *ProtoNet-ML* hampir di semua $k$ kecuali 1-shot (HM 0,853 pada 5-way, 1-unseen, 30-shot). Namun tidak mampu $k=0$ (`Unseen` = `(✓)`), tidak melaporkan pemisahan per pasien (`Pat.` = ✗), dan early stopping memakai HM pada meta-validation yang mengandung kelas unseen (`Ind.` = ✗).
- **Hubungan dengan eksperimen kita:** Eksperimen **N01** mengadaptasi pola *BatchBased* (N01b) dan *ProtoNet-ML* (N01a) di atas backbone ZSL beku (E04) serta menguji *future work* MetaChest berupa fusi teks+prototipe (N01c). Trennya konsisten: head linear (N01b, U 0,718 pada $k=10$) jauh mengungguli prototipe (N01a 0,614; N01c 0,627), walau angka absolut tidak sebanding langsung karena MetaChest memakai evaluasi episodik 3–5 way dan AUROC pooled per episode.

### D. Paradigma Label-Only ZSL / GZSL pada ChestX-ray14 (Pembanding Langsung)
- **Soysal dkk. (2023) [1]:** ResNet-50 memprediksi 1.258 atribut biner DBpedia. Unseen didefinisikan sebagai *kombinasi label* (semua 14 penyakit individual tetap muncul di training → `Unseen` = ✗), split acak 80/20 per citra (`Pat.` = ✗), dan pemilihan skenario/epoch langsung di test set (`Ind.` = ✗). Hanya melaporkan precision exact-match 23,25% tanpa AUROC.
- **Hayat dkk. (2021, CXR-ML-GZSL) [2]:** DenseNet-121 + BioBERT (nama label) dengan $L_{\text{rank}} + L_{\text{align}} + L_{\text{con}}$ pada split 10 seen / 4 unseen yang kami adopsi. Split acak 70/10/20 tanpa pemisahan pasien (`Pat.` = ✗); paper melaporkan pemilihan model lewat val H (memakai unseen), sedangkan kode resmi memilih lewat val seen AUROC (`Ind.` = `(✓)`). Reproduksi deskriptif kami pada split test per pasien (**B2**, meski berbeda pada penghapusan `No Finding`, batch 16, epoch 30, dan BioBERT) menghasilkan U 0,621 [0,611–0,631] yang setara dengan E02 kami (0,621 [0,612–0,632]) dengan S dan H sedikit lebih rendah (0,760/0,683 vs. 0,787/0,694).
- **Mahapatra dkk. (2025, ML-GZSL) [12]:** GZSL generatif (*feature disentanglement* + WGAN-GP) pada split 7 seen / 7 unseen per pasien (`Pat.` = ✓). Namun setting-nya **transduktif** (memakai citra unseen tanpa label saat training), backbone ResNet-101 sudah di-fine-tune pada CheXpert (sehingga terpapar patologi unseen lintas dataset → `Unseen` = `(✓)`), hyperparameter $\lambda$ dipilih lewat H pada test set (`Ind.` = ✗), dan hanya melaporkan *average per-class accuracy* (85,6%–87,7%) tanpa AUROC.

---

## 3. Kesimpulan Posisi Eksperimen Kami

Dibandingkan seluruh pembanding di atas, proyek ini **tidak mengklaim angka AUROC tertinggi**, melainkan mengisi celah metodologis yang belum terpenuhi secara bersamaan oleh studi sebelumnya:
1. **Satu-satunya studi *label-only* (tanpa laporan radiologi)** yang memenuhi seluruh kriteria protokol ketat sekaligus: *unseen* di level penyakit, split resmi NIH **per pasien**, seleksi model **induktif murni** (hanya `val mAUROC seen`), dan **perbandingan terkontrol sumber teks klinis** (T1 vs. T2 vs. T3).
2. **Menghubungkan spektrum penuh $k = 0 \to k \ge 1 \to \text{supervised}$** dalam satu protokol test per pasien yang sama (E09 random → E01–E07 ZSL → N01a/b/c few-shot → E08 supervised), dilengkapi reproduksi deskriptif Hayat dkk. (B1/B2).
3. **Hasil negatif yang transparan:** Menunjukkan secara empiris bahwa pada *frozen uncentered mean-pooled PubMedBERT*, memperkaya teks klinis (T2/T3) tidak memperbaiki GZSL dibanding nama label (T1) akibat kolaps anisotropik embedding, sementara ASL dan *few-shot linear probing* memberi peningkatan yang jauh lebih besar.

