# LT-ViT: A Vision Transformer for Multi-Label Chest X-Ray Classification

| Field | Isi |
|---|---|
| Sitasi | Marikkar, U., Atito, S., Awais, M., & Mahdi, A. (2023). LT-ViT: A Vision Transformer for Multi-Label Chest X-Ray Classification. *arXiv preprint arXiv:2311.07263v1* (13 Nov 2023, 5 hlm.). |
| File | `docs/papers/pdf/marikkar2023_lt-vit-cxr.pdf` *(diganti nama dari `LT-ViT.pdf`)* |
| Ref §17 | 16 |
| Reviewer | Ferri |
| Tanggal review | 2026-12-06 |
| Relevansi | Pembanding / metode (benchmark supervised ViT multi-label pada NIH-CXR14; inspirasi arsitektur *label-token cross-attention* untuk eksplorasi metode alternatif) |

## Ringkasan
Paper mengusulkan **LT-ViT (Label Token Vision Transformer)**, arsitektur Vision Transformer *vision-only* untuk klasifikasi multi-label Chest X-ray (CXR) yang menyisipkan *learnable auxiliary label tokens* `[LBL]` ($Y \in \mathbb{R}^{c \times D}$) langsung ke dalam $N_2$ blok terakhir backbone ViT ($N_1 + N_2 = L$, default $N_2 = 4$) tanpa memerlukan decoder tambahan (hlm. 1–3, Gambar 1, Pers. 1–2). Berbeda dari C-Tran (bi-directional attention) dan Query2Label (atensi hanya pada token akhir encoder), LT-ViT menerapkan **one-way attention** dari token citra `[IMG]` ke `[LBL]`: token `[IMG]` hanya melakukan self-attention sesama `[IMG]` agar representasi domain visual terjaga, sedangkan `[LBL]` melakukan self-attention antar-label sekaligus cross-attention ke `[IMG]` di banyak lapisan (*multi-scale*), lalu setiap token label diproyeksikan oleh linear layer $D \to 1$ dan dilatih dengan `BCELoss` (hlm. 1–3, Pers. 2). Pada `ViT-S` (21M parameter, $224^2$) yang di-pretrain dengan GMML pada NIH-CXR14, LT-ViT mencapai AUC `81.98%` di NIH-CXR14, `88.90%` di CheXpert-5, dan `77.34%` di CheXpert-13 — melampaui baseline GMML, Query2Label, maupun `POPAR` (`Swin-B`, 88M, $448^2$) (hlm. 3, Tabel 1). LT-ViT juga konsisten meningkatkan AUC pada berbagai inisialisasi (*random*, ImageNet-1k DINO, MIMIC-CXR MGCA) serta menghasilkan attention map per kelas yang lebih terlokalisasi dibandingkan `[CLS]` token tanpa Grad-CAM (hlm. 4, Tabel 2, Gambar 2).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | NIH-CXR14 (112.120 citra frontal, 30.805 pasien, "official 80/20 train/test split") dan CheXpert (224.316 citra, 65.240 pasien; test set 234 radiograf, versi 5-label & 13-label); validation split tidak dijelaskan (hlm. 3 §3.1) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Tidak ada (klasifikasi multi-label **supervised tertutup**; seluruh kelas dilihat saat fine-tuning) (hlm. 2–3) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | `ViT-S` (21M params, $224^2$, basis kode DeiT) dengan $N_2 = 4$ blok LT-ViT terakhir (dicari di `[2:2:12]`); pre-training utama GMML pada NIH-CXR14, ditambah uji inisialisasi random, DINO (ImageNet-1k), dan MGCA (MIMIC-CXR) (hlm. 2–4 §2.2, §3.1–3.2, Tabel 1–2) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Tidak ada pada LT-ViT (*vision-only*; `[LBL]` diinisialisasi acak sebagai vektor *learnable* $Y \in \mathbb{R}^{c \times D}$; hanya satu pembanding pre-training, MGCA di MIMIC-CXR, yang memakai vision-language) (hlm. 1–3 §2.2, §3.1) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | `BCELoss` per label dari $c$ linear layer $D \to 1$ ($c$ klasifikasi biner); fine-tuning Adam, batch 64, `lr = 2.5e-6` (NIH-CXR14) & `1e-5` (CheXpert); pre-training GMML AdamW, `lr = 5e-4`, `wd = 0.04` (hlm. 2–3 §2.2, §3.2) | BCE / ASL, hanya label seen |
| Pemilihan model | Tidak dilaporkan di PDF (tidak dijelaskan penggunaan validation set maupun kriteria early stopping / checkpoint selection) (hlm. 3 §3.1–3.2) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| AUC (%) `GMML + LT-ViT (ours)` (`ViT-S`, 21M, $224^2$) | Supervised, pre-train NIH-CXR14 → fine-tune NIH-14 / CheX-05 / CheX-13 | `81.98` / `88.90` / `77.34` | hlm. 3, Tabel 1 |
| AUC (%) `GMML` baseline (`ViT-S`, 21M, $224^2$) | Supervised, pre-train NIH-CXR14 → fine-tune NIH-14 / CheX-05 / CheX-13 | `81.28` / `87.36` / `73.65` | hlm. 3, Tabel 1 |
| AUC (%) `GMML + Q2L` (`ViT-S`, 26M, $224^2$) | Supervised, pre-train NIH-CXR14 → fine-tune NIH-14 / CheX-05 / CheX-13 | `81.09` / `88.12` / `77.12` | hlm. 3, Tabel 1 |
| AUC (%) pembanding `DIRA` (`Resnet50`, 23M, $224^2$) / `POPAR-3` (`ViT-B`, 86M, $224^2$) / `POPAR` (`Swin-B`, 88M, $448^2$) | Supervised, pre-train NIH-CXR14 → NIH-14 / CheX-05 | `81.12 / 87.59` · `79.58 / 87.86` · `81.81 / 88.34` | hlm. 3, Tabel 1 |
| AUC (%) `rnd` → `+ LT-ViT` (`ViT-S`, tanpa pre-train) | Supervised, NIH-CXR14 / CheXpert-5 / CheXpert-13 | `72.37 → 73.32` / `83.30 → 85.90` / `68.05 → 70.19` | hlm. 4, Tabel 2 |
| AUC (%) `DINO` → `+ LT-ViT` (`ViT-S`, pre-train ImageNet-1k) | Supervised, NIH-CXR14 / CheXpert-5 / CheXpert-13 | `80.79 → 81.11` / `87.38 → 88.44` / `73.23 → 75.43` | hlm. 4, Tabel 2 |
| AUC (%) `MGCA` → `+ LT-ViT` (`ViT-S`, pre-train MIMIC-CXR) | Supervised, NIH-CXR14 / CheXpert-5 / CheXpert-13 | `81.45 → 81.87` / `87.98 → 88.32` / `71.88 → 72.13` | hlm. 4, Tabel 2 |
| AUC (%) ablasi interaksi atensi (CheXpert-5) | Full self-attn (`[LBL][IMG]` ↔ `[LBL][IMG]`) / LT-ViT one-way + label self-attn / one-way tanpa label self-attn / baseline tanpa `[LBL]` | `88.47` / `88.90` / `88.44` / `87.36` | hlm. 4, Tabel 3 |
| AUROC per penyakit, mAP, P/R/F1@k, ZSL/GZSL, multi-seed / CI | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **AUC (%)**: dilaporkan pada seluruh tabel hasil (hlm. 3–4, Tabel 1–3) untuk NIH-CXR14 (14 kelas), CheXpert-5 (5 kelas), dan CheXpert-13 (13 kelas). Paper **tidak** mendefinisikan secara eksplisit apakah `AUC (%)` berupa macro-average AUROC per kelas, bagaimana perlakuan citra *No Finding* di NIH-CXR14, maupun bagaimana label *uncertain* di CheXpert dipetakan.
- **P/R/F1@k, mAP, threshold, AUROC ZSL/GZSL**: tidak digunakan maupun didefinisikan di paper.
- **Interpretabilitas kualitatif**: *smoothed attention maps* dari token `[LBL]` terhadap token fitur visual dibandingkan dengan `[CLS]` token dan kotak *bounding box* ground truth (hlm. 4 §4.3.1, Gambar 2), tanpa metrik kuantitatif.

## Perbedaan protokol dengan proyek ini
- **Supervised penuh vs GZSL multi-label (tidak sebanding langsung)** → LT-ViT melatih dan mengevaluasi seluruh 14 kelas NIH-CXR14 secara supervised tanpa pemisahan seen/unseen (hlm. 2–3). Angka `81.98%` (GMML) atau `81.11%` (DINO ImageNet-1k) hanya dapat diposisikan sebagai konteks literatur *upper bound* supervised, bukan pembanding GZSL.
- **Arsitektur & pre-training** → Paper memakai `ViT-S` (21M) dengan pre-training self-supervised in-domain GMML pada NIH-CXR14 (atau DINO ImageNet-1k / MGCA MIMIC-CXR) (hlm. 3–4, Tabel 1–2), sedangkan proyek kita memakai `DenseNet-121` (dan pembanding `ResNet-50`) pretrained supervised ImageNet (`docs/plan/08_decisions_refs.md` §16).
- **Tanpa representasi teks / semantik kelas** → Token `[LBL]` di LT-ViT diinisialisasi acak dan masing-masing berakhir pada linear head $D \to 1$ independen (hlm. 1–3 §2.2), sehingga tidak dapat melakukan inferensi zero-shot pada kelas unseen tanpa modifikasi arsitektur (mengganti token acak dengan embedding teks dan mengganti linear head dengan pencocokan semantik).
- **Split & pemilihan model tidak transparan** → Paper menyebut "official 80/20 train/test split" untuk NIH-CXR14 (hlm. 3 §3.1) tetapi tidak menjelaskan adanya validation set per pasien untuk memilih $N_2$ maupun checkpoint terbaik; di proyek kita, 10% pasien dari `train_val_list.txt` dipisahkan secara ketat sebagai validation set dan model dipilih hanya dari val mAUROC seen.

## Kelemahan / kejanggalan
- **Detail protokol training & evaluasi tidak lengkap**: tidak ada informasi mengenai validation split, jumlah epoch, scheduler, augmentasi data, penanganan label *uncertain* di CheXpert, maupun cara pemilihan checkpoint terbaik (hlm. 3 §3.1–3.2). Pencarian $N_2 \in [2:2:12]$ juga tidak dijelaskan dilakukan pada split mana.
- **Definisi metrik & ketiadaan statistik ketidakpastian**: tidak ada penjelasan rinci mengenai agregasi AUC, tidak ada skor per penyakit, dan tidak ada pengulangan multi-seed atau confidence interval — padahal selisih antarmetode di Tabel 1–3 cukup tipis (mis. `81.98%` vs `81.81%` di NIH-14; `88.90%` vs `88.47%` di Tabel 3).
- **Klaim lokalisasi hanya kualitatif**: bukti bahwa `[LBL]` token melokalisasi patologi lebih baik dari `[CLS]` hanya berupa 4 contoh gambar pada Gambar 2 tanpa evaluasi kuantitatif (mis. IoU / pointing game pada dataset bounding box NIH-CXR14) dan tanpa perbandingan langsung dengan Grad-CAM (hlm. 4 §4.3.1).
- **Kejanggalan/typo minor di naskah**: §2.2 merujuk skema arsitektur sebagai "Figure 2" padahal skema berada di **Fig. 1** (hlm. 2); §3.2 menulis "NIH-CXR8" untuk pre-training GMML padahal §3.1 dan Tabel 1 menyebut NIH-CXR14 (hlm. 3); label patologi di Gambar 2 tertulis `"Acalectasis"` (seharusnya *Atelectasis*, hlm. 4); serta tambahan komputasi (FLOPs/latensi) dari $c$ token label pada $N_2=4$ blok tidak dilaporkan (hanya jumlah parameter dibulatkan `21M`, hlm. 3 Tabel 1).

## Yang kita pakai atau tiru
- **Konteks literatur *upper bound* supervised NIH-CXR14 ($224^2$)**: angka supervised `ViT-S + LT-ViT` (`81.11%` dengan pre-training ImageNet-1k DINO; `81.98%` dengan pre-training in-domain GMML, hlm. 3–4 Tabel 1–2) dapat dijadikan pembanding konteks di bab Diskusi saat menafsirkan *upper bound* supervised kita (E08).
- **Inspirasi arsitektur metode alternatif (catatan v1.6 di `docs/plan/08_decisions_refs.md` §16)**: mekanisme **one-way cross-attention dari token citra ke token label** (`[LBL]` attends ke `[IMG]` dan sesama `[LBL]`, sementara `[IMG]` tetap murni visual, hlm. 2 Pers. 2 & hlm. 4 Tabel 3) dapat diadaptasi untuk eksperimen metode alternatif ZSL/GZSL — yaitu mengganti `[LBL]` yang diinisialisasi acak dengan **embedding teks kelas (T1/T2/T3)** sebagai *query* yang melakukan cross-attention ke fitur spasial citra (menggantikan global average pooling tunggal), sehingga representasi visual menjadi spesifik per penyakit (termasuk unseen) sekaligus mendukung interpretabilitas lewat attention map.
