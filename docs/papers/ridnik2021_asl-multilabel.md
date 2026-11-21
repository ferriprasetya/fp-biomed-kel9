# Asymmetric Loss For Multi-Label Classification

| Field | Isi |
|---|---|
| Sitasi | Ridnik, T., Ben-Baruch, E., Zamir, N., Noy, A., Friedman, I., Protter, M., & Zelnik-Manor, L. (2021). Asymmetric Loss For Multi-Label Classification. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 82–91. https://doi.org/10.1109/ICCV48922.2021.00015 *(PDF lokal: `arXiv:2009.14119v4`, 29 Jul 2021, 13 hlm.; equal contribution Ben-Baruch & Ridnik)* |
| File | `docs/papers/pdf/ridnik2021_asl-multilabel.pdf` |
| Ref §17 | 7 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Metode (loss pembanding utama untuk menangani positive-negative imbalance di E02, E04, E06) |

## Ringkasan
Paper mengusulkan **Asymmetric Loss (ASL)** untuk klasifikasi multi-label guna mengatasi dua masalah utama: ketimpangan ekstrem antara label negatif dan positif (*positive-negative imbalance*) serta *mislabeling* pada label negatif yang lazim di dataset multi-label (hlm. 1–2). ASL memisahkan modulasi *focusing* antara sampel positif dan negatif ($\gamma_- > \gamma_+$, *soft thresholding*) sekaligus menggeser probabilitas sampel negatif sebesar margin $m$ ($p_m = \max(p - m, 0)$, *hard thresholding*) sehingga sampel negatif yang sangat mudah diabaikan dan sampel negatif yang diduga *mislabeled* ($p > p^*$) ditekan gradiennya (hlm. 3–4, Pers. 4–8). Tanpa modifikasi arsitektur maupun informasi eksternal (seperti word embedding atau GNN), ASL mencapai 86,6% mAP pada MS-COCO (mengungguli Cross-Entropy 84,0%, Focal Loss 85,1%, serta SOTA sebelumnya sebesar +2,8%), dan konsisten unggul pada Pascal-VOC, NUS-WIDE, dan Open Images V6 (hlm. 2, 5–9, Tabel 2, 4, 6–7).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | MS-COCO (122.218 citra, 80 kelas; train 82.081 / val 40.137; rasio pos:neg 0,0376), Pascal-VOC 2007 (20 kelas; trainval 5.011 / test 4.952), NUS-WIDE (81 kelas, varian 220k citra, split 70/30), Open Images V6 (9M train / 114.648 test terunduh, ~5.400 kelas) (hlm. 7–8, 11) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Tidak ada (supervised multi-label tertutup; juga diuji di single-label Herbarium 2020 & object detection MS-COCO) (hlm. 7–9, 11–12) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | Default TResNet-L; pembanding ResNet101 & OFA-595; resolusi 448 × 448 (juga diuji 640 di MS-COCO; 224→448 di Open Images); normalisasi RGB ke [0, 1] tanpa ImageNet stats (hlm. 7–8, 11) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Tidak ada (secara eksplisit tidak memakai word embedding/NLP atau label graph) (hlm. 1–2, 7) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | ASL: $L_+ = (1-p)^{\gamma_+}\log(p)$, $L_- = (p_m)^{\gamma_-}\log(1-p_m)$, $p_m = \max(p-m, 0)$; default $\gamma_+=0, \gamma_-=4, m=0{,}05$ (Open Images $\gamma_-=7$; juga diuji *adaptive asymmetry* via $\Delta p_{\text{target}}$) (hlm. 3, 5, 11) | BCE / ASL ($\gamma_+=0, \gamma_-=4, m=0{,}05$), hanya label seen |
| Pemilihan model | Training 60 epoch, Adam + 1-cycle policy (max lr $2\times 10^{-4}$), tuning ablasi di MS-COCO val set; kriteria early stopping/checkpoint tidak dilaporkan eksplisit (hlm. 5–7, 11) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| mAP (CE vs Focal Loss) | Supervised multi-label, MS-COCO val (res 448, TResNet-L) | CE 84.0% vs FL ($\gamma=2$) 85.1% | hlm. 5, Gambar 5; hlm. 6, Tabel 2 |
| mAP ablasi asimetri | Supervised, MS-COCO val (TResNet-L): FL / FL+linear weight / Focusing ($\gamma_+=0,\gamma_-=3$) / Margin ($\gamma=2,m=0.3$) / ASL ($\gamma_+=0,\gamma_-=4,m=0.05$) | 85.1% / 85.3% / 86.3% / 86.3% / 86.6% | hlm. 6, Tabel 2 |
| mAP Adaptive Asymmetry | Supervised, MS-COCO val: $\Delta p_{\text{target}} = 0 / 0.1 / 0.2 / 0.3$ | 85.8% ($\gamma_-=1.2$) / 86.1% ($3.3$) / 86.4% ($5.2$) / 86.3% ($6.2$) | hlm. 7, Tabel 3 |
| mAP / CF1 / OF1 (`ASL ResNet101`) | Supervised, MS-COCO val (res 448, ImageNet-1K) | 85.0% / 80.3% / 82.3% | hlm. 7, Tabel 4 |
| mAP / CF1 / OF1 (`ASL TResNet-L`) | Supervised, MS-COCO val (res 448, ImageNet-1K) | 86.6% / 81.4% / 81.8% (Top-3: CF1 75.1%, OF1 77.4%) | hlm. 7, Tabel 4; hlm. 12, Tabel 8 |
| mAP (`ASL TResNet-L` pretrain & res) | MS-COCO val: IN-1K 448 / IN-21K 448 / IN-21K 640 | 86.6% / 88.4% / 89.8% | hlm. 8, Tabel 5 |
| mAP (CE / FL / ASL) | Supervised, Pascal-VOC 2007 test (ImageNet-only / +MS-COCO pretrain) | 93.2% / 93.8% / 94.6% (extra: 95.0% / 95.4% / 95.8%) | hlm. 8, Tabel 6; hlm. 12, Tabel 9 |
| mAP / CF1 / OF1 (CE / FL / ASL) | Supervised, NUS-WIDE (varian 220k, 70/30) | CE 63.1 / 61.7 / 74.6; FL 64.0 / 62.9 / 74.7; ASL 65.2 / 63.6 / 75.0 | hlm. 12, Tabel 11 |
| micro mAP / macro mAP (CE / FL / ASL) | Supervised partial-label, Open Images V6 ($\gamma_-=7, \gamma_+=0$) | CE 84.8% / 92.0%; FL 84.9% / 92.2%; ASL 86.3% / 92.8% | hlm. 9, Tabel 7; hlm. 11, Lampiran F |
| Probability gap $\Delta p$ akhir training | MS-COCO: CE / FL ($\gamma=2$) / ASL ($\gamma_+=0,\gamma_-=2,m=0.2$) | $-0.23$ / $-0.1$ / mendekati $0$ (gap hilang) | hlm. 5, Gambar 4 |
| Macro F1 (Herbarium 2020) & mAP (COCO Det) | Single-label long-tail ($\gamma_-=4,\gamma_+=0$) / Object detection FCOS ($\gamma_+=1,\gamma_-=2$) | Herbarium: FL 76.1% vs ASL 77.6%; COCO Det: FL 44.0% vs ASL 44.4% | hlm. 12, Tabel 12; hlm. 13, Tabel 13 |
| AUROC, evaluasi ZSL/GZSL, 95% CI, multi-seed | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **mAP**: mean Average Precision per kelas sebagai metrik utama pada seluruh dataset multi-label (hlm. 7); pada Open Images V6 dilaporkan *micro mAP* dan *macro mAP* (hlm. 9, Tabel 7).
- **CP, CR, CF1 & OP, OR, OF1**: *average per-class precision/recall/F1* dan *average overall precision/recall/F1*, dilaporkan untuk keseluruhan prediksi (*All*) maupun *Top-3 highest scores* mengikuti konvensi MS-COCO [31, 21] (hlm. 7; hlm. 12, Tabel 8).
- **Threshold**: di bagian *Probability Analysis* disebut keputusan biner memakai threshold probabilitas $p > p_{\text{th}}$ saat inferensi untuk mengatur trade-off precision vs recall (hlm. 5), namun nilai $p_{\text{th}}$ spesifik yang dipakai untuk menghitung CP/CR/CF1/OP/OR/OF1 di Tabel 4 dan 8 tidak dituliskan eksplisit.
- **AUROC**: tidak digunakan maupun didefinisikan di paper.

## Perbedaan protokol dengan proyek ini
- **Domain & jenis tugas (supervised citra natural vs GZSL rontgen dada)** → paper menguji ASL pada klasifikasi supervised tertutup (seluruh kelas terlihat saat training), bukan GZSL di mana fitur citra dicocokkan dengan embedding teks via cosine similarity $\cos(v, T_c)/\tau + b$. Karena itu, keunggulan mAP ASL pada MS-COCO/VOC tidak otomatis menjamin kenaikan mAUROC unseen di proyek kita (perlu dibuktikan lewat E02/E04/E06 vs E01/E03/E05).
- **Metrik evaluasi (mAP vs mAUROC)** → paper mengoptimalkan dan melaporkan mAP (serta CF1/OF1) tanpa AUROC, sedangkan metrik utama kita adalah mAUROC seen/unseen/H (ditambah mAP dan P/R/F1@k sebagai sekunder). ASL secara agresif menekan probabilitas negatif mudah, yang cenderung menguntungkan ranking top-precision (mAP) tetapi efeknya pada AUROC (ranking menyeluruh semua pasangan pos-neg) bisa berbeda.
- **Tingkat imbalance & jumlah kelas** → default $\gamma_-=4, m=0{,}05$ dituning pada MS-COCO (80 kelas, rasio pos:neg 0,0376; hlm. 6–7), sedangkan kita melatih hanya pada 10 kelas seen di ChestX-ray14 (prevalensi bervariasi dari sangat jarang seperti Hernia hingga cukup sering seperti Infiltration, plus banyak citra `No Finding`). Paper sendiri menunjukkan bahwa $\gamma_-$ optimal bergantung pada tingkat imbalance (mis. $\gamma_-=7$ di Open Images; hlm. 11).
- **Arsitektur & skala logit** → paper memakai linear classification head standar di atas TResNet-L/ResNet101 pada resolusi 448 × 448, sedangkan kita memakai DenseNet-121 (224 × 224) + proyeksi MLP ke ruang embedding teks dengan skala temperatur $\tau = 0{,}07$ dan bias $b$, yang memengaruhi dinamika probabilitas sigmoid $p$ serta interaksi dengan margin $m = 0{,}05$.

## Kelemahan / kejanggalan
- **Inkonsistensi angka OF1 pada Tabel 8**: untuk `ASL (TResNet-L)` kolom *All*, tercatat `OP = 88.2`, `OR = 79.2`, dan `OF1 = 81.8` (hlm. 12, Tabel 8), padahal harmonic mean dari 88,2 dan 79,2 adalah 83,5 (sedangkan pada metode lain di tabel yang sama, seperti ML-GCN `OP = 85.8, OR = 75.4 → OF1 = 80.3`, nilainya konsisten dengan harmonic mean).
- **Tidak ada test set terpisah di MS-COCO**: seluruh studi ablasi (Section 3, hlm. 5–7) dan perbandingan SOTA (Tabel 4 & 8) dievaluasi pada validation set MS-COCO yang sama (40.137 citra), sehingga hyperparameter default ($\gamma_+=0, \gamma_-=4, m=0{,}05$) berisiko sedikit overfit ke distribusi MS-COCO.
- **Detail hyperparameter lampiran tidak selalu lengkap**: pada Open Images (Lampiran F, hlm. 11), Herbarium 2020 (Lampiran G, hlm. 12), dan Object Detection (Lampiran H, hlm. 12), nilai $\gamma_+$ dan $\gamma_-$ dilaporkan, tetapi nilai margin $m$ tidak dinyatakan secara eksplisit.
- **Tidak ada pengukuran ketidakpastian & kalibrasi**: tidak ada multi-seed atau confidence interval pada seluruh tabel; selain itu, probability shifting secara sengaja menggeser distribusi probabilitas output sehingga probabilitas mentah tidak terkalibrasi (relevan jika dipakai untuk interpretasi klinis).
- **Kejanggalan minor di teks**: pada hlm. 7 (bagian MS-COCO) referensi untuk GCN tertulis `[38]` (ATSS) alih-alih `[6]` (ML-GCN); urutan penulis pertama pada PDF arXiv v4 adalah Ben-Baruch (equal contribution dengan Ridnik), berbeda dari prosiding resmi ICCV 2021 yang menempatkan Ridnik pertama.

## Yang kita pakai atau tiru
- **Formulasi ASL dan hyperparameter default ($\gamma_+ = 0$, $\gamma_- = 4$, $m = 0{,}05$)** (hlm. 3, Pers. 7; hlm. 6, Tabel 2; hlm. 11, Lampiran B) diadopsi langsung sebagai loss pembanding terhadap BCE pada `common/losses.py` dan eksperimen E02, E04, E06 (`docs/plan/03_model_training.md` §8.2 & `05_experiments.md` §10.1) untuk menjawab RQ2.
- **Rasional *positive-negative imbalance* dan *missing/mislabeled negatives*** (hlm. 1–4) dipakai sebagai dasar teoretis di laporan karena ChestX-ray14 juga memiliki imbalance multi-label tinggi dan pelabelan otomatis berbasis NLP yang rawan *false negatives* (seperti dicatat di Wang dkk., 2017).
- **Analisis *probability gap* ($\Delta p = p_t^+ - p_t^-$)** (hlm. 4–5, Pers. 9–10) menjadi bahan diagnostik yang berguna jika perbandingan BCE vs ASL di E01–E06 menunjukkan perbedaan tajam pada mAP, P/R/F1@k, atau mAUROC unseen.
