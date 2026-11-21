# Multi-Label Generalized Zero Shot Chest X-Ray Classification by Combining Image-Text Information With Feature Disentanglement

| Field | Isi |
|---|---|
| Sitasi | Mahapatra, D., Yepes, A. J., Bozorgtabar, B., Roy, S., Ge, Z., & Reyes, M. (2025). Multi-Label Generalized Zero Shot Chest X-Ray Classification by Combining Image-Text Information With Feature Disentanglement. *IEEE Transactions on Medical Imaging*, 44(1), 31–43. https://doi.org/10.1109/TMI.2024.3429471 |
| File | `docs/papers/pdf/mahapatra2025_ml-gzsl-disentangle.pdf` |
| Ref §17 | 12 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Pembanding literatur (pendekatan generative / feature-synthesis multi-label GZSL terbaru di CXR) |

> Catatan nomor halaman: seluruh acuan `hlm. X` merujuk ke nomor halaman PDF (1–13), yang bersesuaian dengan halaman jurnal 31–43 (`hlm. X` PDF = halaman jurnal `X + 30`).

## Ringkasan
Paper mengusulkan **ML-GZSL**, pendekatan generative multi-label GZSL berbasis *feature disentanglement* dan *feature synthesis* pada rontgen dada (NIH ChestX-ray14, CheXpert, PadChest) serta MedMNIST single-label (hlm. 1, 8–9, 11). Pipeline terdiri dari lima tahap: (1) dekomposisi fitur citra menjadi komponen *class-specific* dan *class-agnostic* memakai $L$ autoencoder per kelas; (2) pembangunan dua kamus kemiripan multi-label, `Dict_Spe` (graph aggregation cosine similarity fitur *class-specific* kelas seen) dan `Dict_Text` (cosine similarity embedding nama label BioBERT pasca-t-SNE); (3) clustering online SwAV untuk memperoleh centroid kelas seen dan unseen; (4) sintesis fitur multi-label lewat WGAN-GP + $L_{\text{ML-Syn}}$; dan (5) pelatihan classifier sigmoid multi-label pada gabungan fitur riil seen serta fitur sintesis seen dan unseen (hlm. 3–8). Pada NIH ChestX-ray14 (7 seen / 7 unseen, rata-rata 25 kombinasi), `ML-GZSL_BioBERT` mencapai akurasi S 86.2% / U 85.0% / H 85.6% dan varian terbaik `ML-GZSL_MedCLIP-Joint` mencapai S 88.3% / U 87.2% / H 87.7%, melampaui seluruh pembanding GZSL maupun baseline FSL (86.0 / 85.1 / 85.5) (hlm. 9, Tabel III).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | NIH ChestX-ray14 (112.120 citra, 30.805 pasien), CheXpert (224.316 citra, 65.240 pasien), PadChest (160.868 citra, 67.625 pasien); split **70/10/20 per pasien** (hlm. 8) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | **7 seen / 7 unseen** pada NIH dan CheXpert (rata-rata 25 run lintas kombinasi); proporsi PadChest tidak dirinci (hlm. 8) | Pneumonia, Edema, Emphysema, Fibrosis (10 seen / 4 unseen tetap) |
| Backbone citra | NIH: ResNet-101 pretrained yang **di-fine-tune di CheXpert** (sebaliknya untuk CheXpert di-fine-tune di NIH); FDN memakai $L$ autoencoder per kelas; varian MedCLIP memakai SwinTransformer; resolusi 224 × 224 (hlm. 3–4, 8–9) | DenseNet-121 pretrained ImageNet (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Nama label (14 penyakit + `No Finding`) di-encode dengan `biobert-v1.1` (768-d, frozen) lalu direduksi dengan **t-SNE** (seed 1367) untuk `Dict_Text`; varian lain: clinical RoBERTa, MedCLIP (BioClinicalBERT + joint visual-text) (hlm. 4–6, 9, Tabel I) | PubMedBERT mean pooling (768-d asli); variasi T1/T2/T3 |
| Loss | Bertahap: Disentanglement $L_{\text{Rec}} + \lambda_1 L_{\text{spec}} + \lambda_2 L_{\text{agn}} + \lambda_3 L_{\text{agn-spec}}$ (Pers. 1); Clustering SwAV $L(x_s, x_t) + \lambda_4 L_{\text{ML-Seen}} + \lambda_5 L_{\text{ML-All}}$ (Pers. 10); Feature synthesis $L_{\text{WGAN}} + \lambda_6 L_{\text{ML-Syn}}$ (Pers. 13); Classifier NLL sigmoid (Pers. 14) (hlm. 4, 7) | BCE / ASL, hanya label seen |
| Pemilihan model | Hyperparameter $\lambda_1 \dots \lambda_6 \in [0.4, 1.5]$ (step 0.05) dicari sekuensial berdasarkan **harmonic mean accuracy (H)** pada "a separate test set of 10,000 images" (hlm. 10, Bagian IV-E & Gambar 4) | val mAUROC seen (inductive ZSL ketat) |

## Hasil yang bisa dikutip
Seluruh angka pada Tabel III dan IV adalah **Average per-class classification accuracy (%)** dengan simpangan baku dalam kurung (rata-rata 25 run lintas kombinasi 7 seen / 7 unseen untuk NIH dan CheXpert).

| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| S / U / H (`ML-GZSL_BioBERT`) | GZSL, NIH ChestX-ray14 (7S/7U) | 86.2(3.4) / 85.0(3.6) / 85.6(3.5) | hlm. 9, Tabel III |
| S / U / H (`ML-GZSL_RoBERTa`) | GZSL, NIH ChestX-ray14 (7S/7U) | 87.0(3.5) / 85.8(3.6) / 86.4(3.6) | hlm. 9, Tabel III |
| S / U / H (`ML-GZSL_MedCLIP-Dict`) | GZSL, NIH ChestX-ray14 (7S/7U) | 87.7(2.2) / 86.8(2.3) / 87.2(2.3) | hlm. 9, Tabel III |
| S / U / H (`ML-GZSL_MedCLIP-Joint`) | GZSL, NIH ChestX-ray14 (7S/7U) | 88.3(2.3) / 87.2(2.2) / 87.7(2.2) | hlm. 9, Tabel III |
| S / U / H (`FSL (Multi Label)`, upper bound) | Supervised, NIH ChestX-ray14 | 86.0(3.2) / 85.1(3.3) / 85.5(3.3) | hlm. 9, Tabel III |
| S / U / H (`Hayat [16]`, direproduksi di protokol paper) | GZSL, NIH ChestX-ray14 (7S/7U) | 79.1(3.8) / 69.2(4.3) / 73.8(4.1) | hlm. 9, Tabel III |
| S / U / H (`Lee [26]` / `Huynh [18]` / `Mixup [56]`) | GZSL, NIH ChestX-ray14 (7S/7U) | H: 83.1(3.6) / 82.7(3.5) / 78.2(3.8) | hlm. 9, Tabel III |
| S / U / H (`ML-GZSL_BioBERT` / `MedCLIP-Joint`) | GZSL, CheXpert (7S/7U) | H: 90.5(3.0) / 92.1(2.2) | hlm. 9, Tabel III |
| S / U / H (`ML-GZSL_BioBERT` / `MedCLIP-Joint`) | GZSL, PadChest | H: 87.1(3.5) / 89.2(2.4) | hlm. 9, Tabel III |
| Ablasi NIH (`MedCLIP-Joint`): w/o $L_{\text{spec}}$ / w/o $L_{\text{agn-spec}}$ / w/o $L_{\text{agn}}$ / `pre-train` | GZSL, NIH ChestX-ray14 | H: 83.5(3.3) / 84.8(2.3) / 85.3(2.8) / 84.7(2.6) | hlm. 10, Tabel IV |
| Ablasi NIH (`MedCLIP-Joint`): w/o $L_{\text{ML-Seen}}$ / w/o $L_{\text{ML-All}}$ / w/o $L_{\text{ML-Syn}}$ | GZSL, NIH ChestX-ray14 | H: 83.9(3.4) / 83.0(3.3) / 81.8(3.6) | hlm. 10, Tabel IV |
| Penilaian realisme oleh 2 radiolog (`BioBERT` / `MedCLIP-Joint`) | 1.000 citra sintesis NIH | Both Experts: 89.0% (890) / 92.2% (922); ≥1 Expert: 94.1% (941) / 95.2% (952) | hlm. 10–11, Tabel V |
| AUROC (eksperimen utama), AUROC per penyakit, P/R/F1@k, mAP, ZSL-only | — | tidak dilaporkan (hanya disebut sepintas `AUC < 0.70` pada <5% data, hlm. 12) | — |

## Definisi metrik di paper
- **Average per-class classification accuracy (%) & Harmonic mean (H)**: dihitung untuk setting S ($Acc_S$, uji pada test set seen $S_{Te}$) dan U ($Acc_U$, uji pada test set unseen $U_{Te}$), lalu $H = \frac{2 \times Acc_U \times Acc_S}{Acc_U + Acc_S}$ (hlm. 8, Pers. 15; Tabel III–IV, VI).
- **Classifier & threshold**: Classifier akhir mengeluarkan probabilitas sigmoid $P(y|x,\theta) = \frac{\exp(\theta_y^T x)}{1 + \exp(\theta_y^T x)}$ (hlm. 7, Pers. 14). Namun, paper **tidak menjelaskan** threshold keputusan untuk mengubah skor sigmoid menjadi label biner, maupun definisi persis *per-class accuracy* pada kasus multi-label (apakah akurasi biner per kelas yang didominasi true negative atau top-k).
- **AUROC, mAP, P/R/F1@k**: tidak dilaporkan untuk eksperimen utama.

## Perbedaan protokol dengan proyek ini
- **Transductive vs Inductive ZSL**: Tahap clustering dan feature generation menggunakan **"unlabeled images of the unseen classes"** saat training (hlm. 7, Bagian III-F), sedangkan proyek kita menerapkan **inductive ZSL ketat** (tidak ada citra maupun label unseen saat training maupun pemilihan model) → **angka tidak sebanding langsung**.
- **Pre-training lintas dataset CXR (potensi kebocoran kelas unseen)**: Untuk NIH ChestX-ray14, backbone ResNet-101 **di-fine-tune terlebih dahulu pada CheXpert** (hlm. 8, Bagian IV-A.1). Karena CheXpert berbagi banyak kelas penyakit dengan NIH (seperti Pneumonia, Edema, Cardiomegaly, Consolidation, Atelectasis, Pleural Effusion, Pneumothorax), fitur kelas "unseen" di NIH sudah pernah dipelajari secara supervised pada CheXpert; hal serupa berlaku untuk MedCLIP. Backbone proyek kita hanya pretrained ImageNet → **angka paper jauh lebih diuntungkan dan tidak sebanding**.
- **Metrik evaluasi**: *Average per-class classification accuracy (%)* (rentan bias class imbalance pada multi-label) vs **mAUROC-S, mAUROC-U, H (berbasis AUROC), P/R/F1@k, mAP** di proyek kita → **tidak ada konversi langsung antar metrik**.
- **Split kelas & data**: 7 seen / 7 unseen (rata-rata 25 kombinasi) pada split pasien 70/10/20 vs 10 seen / 4 unseen tetap (Pneumonia, Edema, Emphysema, Fibrosis) pada split resmi NIH + 10% pasien val di proyek kita.
- **Pemilihan hyperparameter memakai H (melibatkan unseen) pada test set**: $\lambda_1 \dots \lambda_6$ dipilih lewat harmonic mean pada "a separate test set of 10,000 images" (hlm. 10, Bagian IV-E) vs pemilihan model kita murni memakai val mAUROC seen.
- **Paradigma metode**: Feature synthesis generatif (WGAN-GP + SwAV + $L$ autoencoder) berbasis nama label saja vs proyeksi langsung citra ke ruang embedding teks PubMedBERT dengan variasi kekayaan teks T1/T2/T3.

## Kelemahan / kejanggalan
- **Kebocoran kelas unseen lewat fine-tuning lintas dataset CXR**: Fine-tuning ResNet-101 di CheXpert untuk uji NIH (dan di NIH untuk uji CheXpert, hlm. 8) mengkompromikan definisi zero-shot karena banyak label penyakit tumpang tindih antardataset.
- **Cosine similarity dihitung di ruang hasil t-SNE**: Embedding BioBERT 768-d direduksi dengan t-SNE lalu dihitung cosine similarity-nya menjadi `Dict_Text` (hlm. 5–6, Tabel I). t-SNE tidak dirancang mempertahankan jarak global ataupun sudut antarvektor; pada Tabel I (hlm. 6) muncul pasangan klinis jauh dengan cosine similarity ekstrem (mis. Atelectasis–Hernia = `0.99`, Pneumonia–Hernia = `0.99`, Fibrosis–Pleural_Thickening = `0.99`).
- **Definisi akurasi multi-label & threshold tidak dilaporkan**: Tidak dijelaskan bagaimana *per-class classification accuracy* dihitung dari output sigmoid multi-label. Selain itu, `ML-GZSL_MedCLIP-Joint` (H 87.7%) melampaui upper bound `FSL (Multi Label)` (H 85.5%) pada Tabel III (hlm. 9) tanpa verifikasi kesetaraan backbone/pre-training.
- **Ketidakkonsistenan rumus dan detail implementasi**:
  - Pers. (7) dan (8) (hlm. 6–7) menuliskan $L_{\text{ML-Seen}}$ dan $L_{\text{ML-All}}$ sebagai selisih mentah `Dict(i,j) - Cent(i,j)` tanpa nilai mutlak atau kuadrat.
  - Caption Tabel II (hlm. 6) menyebut "From **Saliency Maps**", padahal teks Bagian III-D (hlm. 5–6) menyebut `Dict_Spe` berasal dari *class-specific features* (tampaknya sisa dari paper sebelumnya [34]).
  - Bagian III-G.2 (hlm. 8) menyebut $\lambda_{CL} = 0.6$ yang tidak didefinisikan di persamaan mana pun; tidak ada tautan kode sumber untuk reproduksi.
- **Kompleksitas komputasi tinggi**: Membutuhkan $L$ encoder-decoder terpisah (diakui sebagai keterbatasan di Bagian V-A, hlm. 11) serta ~29 jam training per konfigurasi di V100 (12 jam SwAV + 17 jam WGAN, hlm. 8).

## Yang kita pakai atau tiru
- **Tidak mengadopsi** arsitektur generative/disentanglement maupun angka akurasinya sebagai pembanding numerik langsung karena perbedaan protokol yang mendasar (transductive, fine-tuning lintas CXR, metrik accuracy vs AUROC).
- **Mendukung hipotesis pentingnya semantik teks lintas kelas**: Ablasi Tabel IV (hlm. 10) menunjukkan penghapusan `Dict_Text` ($L_{\text{ML-All}}$) menurunkan H lebih besar (87.7 → 83.0) daripada penghapusan `Dict_Spe` ($L_{\text{ML-Seen}}$, 87.7 → 83.9), sejalan dengan fokus RQ1 kita pada kualitas deskripsi teks (T1/T2/T3).
- **Bahan tinjauan pustaka & diskusi**: Menjadi pembanding paradigma (*generative feature synthesis* berbasis WGAN-GP + disentanglement, 2025) terhadap pendekatan *embedding-based inductive GZSL* kita yang jauh lebih ringan, bebas kebocoran domain CXR, dan dievaluasi ketat dengan AUROC; sekaligus menjadi pengingat agar analisis matriks kemiripan teks 14×14 (`04_evaluation.md` §11) tetap dihitung langsung pada embedding 768-d asli PubMedBERT, bukan pasca-t-SNE.

