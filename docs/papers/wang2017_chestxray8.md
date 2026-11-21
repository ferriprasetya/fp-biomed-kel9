# ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases

| Field | Isi |
|---|---|
| Sitasi | Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-Scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. *2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 3462–3471. https://doi.org/10.1109/CVPR.2017.369 |
| File | `docs/papers/pdf/wang2017_chestxray8.pdf` (15 hlm., versi dengan Appendix A.1–A.3; nomor halaman di bawah merujuk pada PDF lokal ini) |
| Ref §17 | 3 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Sumber dataset, latar noise label NLP, & baseline supervised awal |

## Ringkasan
Paper memperkenalkan **ChestX-ray8**, basis data rontgen dada frontal skala rumah sakit yang terdiri dari 108.948 citra dari 32.717 pasien unik (dikumpulkan tahun 1992–2015 di NIH Clinical Center), dengan label multi-label untuk 8 penyakit toraks umum (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax) serta kategori "Normal" yang ditambang otomatis dari laporan radiologi menggunakan NLP (hlm. 1–3). Pipeline pelabelan menggabungkan DNorm (SNOMED-CT) dan MetaMap (UMLS) dengan aturan berbasis syntactic dependency graph untuk menghapus negasi dan ketidakpastian, mencapai precision 0,90, recall 0,91, dan F1-score 0,90 saat divalidasi pada korpus OpenI (hlm. 3–4, Tabel 2). Paper juga mengusulkan framework DCNN weakly-supervised terpadu (backbone ImageNet + transition layer + global pooling + prediction layer + weighted cross-entropy loss) untuk klasifikasi multi-label sekaligus lokalisasi patologi berbasis heatmap yang dievaluasi pada 983 citra dengan 1.600 bounding box anotasi radiolog (hlm. 5–8). Dengan ResNet-50 dan weighted cross-entropy loss (W-CEL), AUC klasifikasi tertinggi dicapai pada Cardiomegaly (0,8141) dan Pneumothorax (0,7891), sedangkan terendah pada Mass (0,5609) dan Pneumonia (0,6333) (hlm. 7–8, Tabel 3).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | ChestX-ray8 (108.948 citra, 32.717 pasien; 24.636 berpenyakit, 84.312 Normal), 8 kelas + Normal; split **acak 70/10/20** (train/val/test) tanpa penyebutan pemisahan per pasien (hlm. 1–2, 6–7) | ChestX-ray14 (112.120 citra, 30.805 pasien), split resmi NIH per pasien + 10% pasien val |
| Label unseen | Tidak ada (supervised penuh pada 8 kelas; bukan ZSL/GZSL; low-shot disebut hanya sebagai future work, hlm. 5) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | AlexNet, GoogLeNet, VGGNet-16, ResNet-50 pretrained ImageNet (Caffe) + transition layer ($S \times S \times D$, $S \in \{8,16,32\}$) + global pooling (avg/max/LSE $r=10$); citra dataset 1024 × 1024 bitmap (hlm. 4–7) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Hanya untuk text-mining label laporan radiologi (DNorm + MetaMap + aturan dependency parsing negasi/ketidakpastian); tidak ada text encoder di model klasifikasi (hlm. 3–4) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | Weighted Cross-Entropy Loss (W-CEL) dengan bobot batch $\beta_P = \frac{\|P\|+\|N\|}{\|P\|}$, $\beta_N = \frac{\|P\|+\|N\|}{\|N\|}$; dibandingkan dengan CEL tanpa bobot (hlm. 5, Pers. 1; hlm. 8, Tabel 3) | BCE / ASL, hanya label seen |
| Pemilihan model | Tidak dilaporkan metrik pemilihan model di validation; total iterasi training disesuaikan per arsitektur untuk mencegah overfitting (mis. ResNet-50 ~10.000 iterasi, `batch_size × iter_size = 80`) (hlm. 7) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Statistik ChestX-ray8 (jumlah citra & overlap) | 8 kelas + Normal, 32.717 pasien | Total 108.948 (Normal 84.312, berpenyakit 24.636); Atelectasis 5.789 (Ov. 3.286), Cardiomegaly 1.010 (475), Effusion 6.331 (4.017), Infiltration 10.317 (4.698), Mass 6.046 (3.432), Nodule 1.971 (1.041), Pneumonia 1.062 (703), Pneumothorax 2.793 (1.403) | hlm. 1, 4 (Tabel 1), 6 |
| Kualitas pelabelan NLP (P / R / F1) | Validasi OpenI (2.435 laporan), Our Method vs MetaMap | Total `0.90 / 0.91 / 0.90` (vs MetaMap `0.84 / 0.88 / 0.86`); Pneumonia `0.66 / 0.93 / 0.77`, Mass `0.75 / 0.40 / 0.52`, Nodule `0.96 / 0.62 / 0.75`, Infiltration `0.74 / 0.87 / 0.80`, Pneumothorax `0.90 / 0.82 / 0.86`, Atelectasis `0.99 / 0.85 / 0.91`, Cardiomegaly `1.00 / 0.79 / 0.88`, Effusion `0.93 / 0.82 / 0.87`, Normal `0.87 / 0.99 / 0.93` | hlm. 4, Tabel 2 |
| AUROC per penyakit — ResNet-50 (W-CEL) | Supervised 8 kelas, test set (20%) | Atelectasis `0.7069`, Cardiomegaly `0.8141`, Effusion `0.7362`, Infiltration `0.6128`, Mass `0.5609`, Nodule `0.7164`, Pneumonia `0.6333`, Pneumothorax `0.7891` | hlm. 8, Tabel 3 |
| AUROC per penyakit — ResNet-50 (CEL) | Supervised 8 kelas, test set (20%) | Atelectasis `0.7064`, Cardiomegaly `0.7262`, Effusion `0.7351`, Infiltration `0.6084`, Mass `0.5530`, Nodule `0.6545`, Pneumonia `0.5164`, Pneumothorax `0.7665` | hlm. 8, Tabel 3 |
| AUROC per penyakit — AlexNet | Supervised 8 kelas, test set (20%) | Atelectasis `0.6458`, Cardiomegaly `0.6925`, Effusion `0.6642`, Infiltration `0.6041`, Mass `0.5644`, Nodule `0.6487`, Pneumonia `0.5493`, Pneumothorax `0.7425` | hlm. 8, Tabel 3 |
| AUROC per penyakit — GoogLeNet | Supervised 8 kelas, test set (20%) | Atelectasis `0.6307`, Cardiomegaly `0.7056`, Effusion `0.6876`, Infiltration `0.6088`, Mass `0.5363`, Nodule `0.5579`, Pneumonia `0.5990`, Pneumothorax `0.7824` | hlm. 8, Tabel 3 |
| AUROC per penyakit — VGGNet-16 | Supervised 8 kelas, test set (20%) | Atelectasis `0.6281`, Cardiomegaly `0.7084`, Effusion `0.6502`, Infiltration `0.5896`, Mass `0.5103`, Nodule `0.6556`, Pneumonia `0.5100`, Pneumothorax `0.7516` | hlm. 8, Tabel 3 |
| Lokalisasi patologi (Acc. / AFP) | Weakly-supervised, 983 citra (1.600 B-Box), $T(\text{IoBB}) = 0.25$ | Atelectasis `0.5500 / 0.1666`, Cardiomegaly `0.9794 / 0.1534`, Effusion `0.5424 / 0.1189`, Infiltration `0.5772 / 0.0914`, Mass `0.2823 / 0.0975`, Nodule `0.0506 / 0.0741`, Pneumonia `0.5583 / 0.1250`, Pneumothorax `0.3469 / 0.0487` | hlm. 8, Tabel 4 |
| Lokalisasi patologi (Acc. / AFP) | Weakly-supervised, 983 citra (1.600 B-Box), $T(\text{IoU}) = 0.5$ | Atelectasis `0.0500 / 0.3384`, Cardiomegaly `0.1780 / 0.5335`, Effusion `0.1111 / 0.2510`, Infiltration `0.0650 / 0.2408`, Mass `0.0117 / 0.1483`, Nodule `0.0126 / 0.0772`, Pneumonia `0.0333 / 0.2926`, Pneumothorax `0.0306 / 0.0965` | hlm. 12, Tabel 7 |
| mAUROC (rata-rata 8 kelas), P/R/F1@k, mAP, 95% CI, ZSL/GZSL | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **Kualitas label NLP**: Precision (P), Recall (R), dan F1-score per penyakit serta Total, dievaluasi terhadap anotasi manusia pada 2.435 laporan OpenI (hlm. 4, Tabel 2).
- **Klasifikasi multi-label**: Area Under ROC Curve (AUC) per kelas pada test set untuk masing-masing dari 8 penyakit (hlm. 7–8, Gambar 5–6, Tabel 3). Tidak melaporkan rata-rata lintas kelas (mAUROC), mAP, maupun P/R/F1@k.
- **Lokalisasi patologi**: Localization Accuracy (Acc.) dan Average False Positive (AFP) pada 983 citra (1.600 ground-truth bounding box), dengan lokalisasi dianggap benar jika $\text{IoU} > T(\text{IoU})$ atau $\text{IoBB} > T(\text{IoBB})$ (Intersection over detected Bounding Box area) (hlm. 8, Tabel 4; hlm. 12, Tabel 7). Heatmap $32 \times 32$ dinormalisasi ke $[0, 255]$ lalu di-threshold pada $\{60, 180\}$ untuk menghasilkan bounding box (hlm. 6, 8).
- **Threshold klasifikasi**: tidak dipakai; evaluasi klasifikasi murni berbasis kurva ROC/AUC.

## Perbedaan protokol dengan proyek ini
- **Versi dataset & cakupan kelas**: Paper memperkenalkan **ChestX-ray8** (108.948 citra, 32.717 pasien, **8 penyakit**), sedangkan proyek ini memakai ekstensi resminya **ChestX-ray14** (112.120 citra, 30.805 pasien, **14 penyakit** — menambah Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia). Tiga dari empat kelas unseen kita (Edema, Emphysema, Fibrosis) belum ada di paper ini → angka **tidak sebanding langsung**.
- **Setting tugas (Supervised vs GZSL)**: Paper sepenuhnya **supervised multi-label** pada 8 kelas (semua kelas dilatih dengan labelnya), sedangkan proyek ini adalah **inductive ML-GZSL** (10 seen / 4 unseen). Angka AUC di paper hanya relevan sebagai konteks historis baseline supervised awal (termasuk fakta bahwa Pneumonia sudah sulit bahkan saat dilatih supervised).
- **Split acak 70/10/20 vs split resmi NIH per pasien**: Paper mengacak seluruh dataset menjadi 70/10/20 tanpa menyebutkan pemisahan per pasien (hlm. 6–7). Split resmi NIH (`train_val_list.txt` / `test_list.txt`) yang memisahkan per pasien baru hadir di rilis ChestX-ray14 berikutnya → split paper berpotensi bocor pasien dan **tidak sebanding langsung**.
- **Backbone, resolusi, & loss**: ResNet-50 + LSE pooling + W-CEL pada citra 1024 × 1024 (Caffe, tanpa text encoder) vs DenseNet-121 + proyeksi visual-teks PubMedBERT + BCE/ASL pada 224 × 224 di proyek kita.

## Kelemahan / kejanggalan
- **Potensi kebocoran pasien pada split**: Dataset diacak langsung pada level citra 70/10/20 (hlm. 6–7), padahal rata-rata tiap pasien memiliki ~3,3 citra (108.948 citra dari 32.717 pasien), sehingga citra dari pasien yang sama dapat muncul di train dan test.
- **Noise label NLP signifikan dan tidak divalidasi langsung di NIH**: Validasi pada OpenI (hlm. 4, Tabel 2) menunjukkan F1-score rendah pada Mass (`0.52`, recall hanya `0.40`), Nodule (`0.75`, recall `0.62`), dan Pneumonia (`0.77`, precision hanya `0.66`). Validasi hanya dilakukan pada korpus eksternal OpenI (2.435 laporan), bukan sampel laporan radiologi NIH ChestX-ray8 sendiri (hlm. 4).
- **Salah rujuk nomor tabel & typo di naskah**: Teks di hlm. 7 merujuk *"Table 4"* untuk nilai AUC klasifikasi multi-label dan perbandingan CEL vs W-CEL, padahal tabel AUC di hlm. 8 bernomor **Table 3** (sedangkan Table 4 adalah tabel lokalisasi). Selain itu terdapat typo `"Pneumathorax"` (hlm. 3) dan `"average looping"` (hlm. 7).
- **Detail reproduksi tidak lengkap**: Learning rate, augmentasi data, resolusi input spesifik tiap arsitektur CNN, kriteria pemilihan checkpoint di validation set, serta angka AUC eksak untuk perbandingan pooling (Gambar 6 hanya menampilkan kurva ROC tanpa tabel numerik, hlm. 7) tidak dilaporkan.
- **Tabel 5 di Appendix tidak lengkap**: Tabel pemetaan konsep SNOMED-CT (hlm. 11, Tabel 5) hanya mencantumkan 5 penyakit (Atelectasis, Cardiomegaly, Effusion, Pneumonia, Pneumothorax) dan tidak menyertakan Infiltration, Mass, serta Nodule.

## Yang kita pakai atau tiru
- **Sumber dataset & bukti keterbatasan noise label**: Dikutip di `docs/plan/01_data.md` §5.1 dan `08_decisions_refs.md` §17 (Ref. 3) sebagai asal-usul dataset NIH ChestX-ray8/14 serta dasar pencatatan noise label NLP (khususnya precision Pneumonia 0,66 dan recall Mass 0,40 di hlm. 4, Tabel 2) sebagai keterbatasan proyek.
- **Representasi multi-label vektor nol untuk "No Finding"**: Konvensi vektor all-zero untuk citra Normal/No Finding (hlm. 5) selaras dengan `docs/plan/01_data.md` §5.2.
- **Konteks kesulitan Pneumonia & ketimpangan kelas**: Temuan bahwa Pneumonia berprevalensi <1% dan hanya mencapai AUC 0,6333 (W-CEL) / 0,5164 (CEL) bahkan dalam setting supervised (hlm. 7–8, Tabel 3) menjadi konteks penting untuk memahami performa kelas unseen Pneumonia serta urgensi penanganan ketimpangan kelas (BCE/ASL).
- **Konteks pembanding ResNet-50**: ResNet-50 sebagai arsitektur terbaik di Wang dkk. (hlm. 8, Tabel 3) mendukung pemilihannya sebagai backbone pembanding di eksperimen ablasi backbone proyek kita.
