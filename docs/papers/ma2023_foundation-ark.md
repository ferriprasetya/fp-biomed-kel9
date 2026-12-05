# Foundation Ark: Accruing and Reusing Knowledge for Superior and Robust Performance

| Field | Isi |
|---|---|
| Sitasi | Ma, D., Pang, J., Gotway, M. B., & Liang, J. (2023). Foundation Ark: Accruing and Reusing Knowledge for Superior and Robust Performance. *arXiv preprint arXiv:2310.09507v1* (14 Okt 2023, 16 hlm.; format LNCS). |
| File | `docs/papers/pdf/ma2023_foundation-ark.pdf` |
| Ref §17 | 15 |
| Reviewer | Ferri |
| Tanggal review | 2026-12-06 |
| Relevansi | Latar / pembanding (foundation model CXR supervised multi-dataset; bukan ZSL, relevan sebagai referensi upper bound supervised di ChestX-ray14 dan catatan risiko label leakage bila memakai pretrained CXR foundation model) |

## Ringkasan
Paper mengusulkan **Foundation Ark** (disingkat **Ark**), kerangka *large-scale pretraining* berbasis model *student–teacher* dengan *pluggable multi-task heads* dan **cyclic pretraining** untuk mengumpulkan (*accruing*) dan memanfaatkan ulang (*reusing*) pengetahuan dari anotasi pakar yang heterogen di banyak dataset publik rontgen dada tanpa perlu menyatukan label secara manual (hlm. 1–5, Gambar 1, Algoritma 1). Dua model dilatih dengan backbone **Swin Transformer Base (Swin-B)** (88M parameter, input 224 × 224, bobot awal ImageNet): **Ark-5** pada 5 dataset (335.484 CXR) dan **Ark-6** pada 6 dataset (704.363 CXR), dengan *epoch-wise EMA* dari student ke teacher dan *consistency loss* (MSE) pada projector (hlm. 2–5, 14–16, Tabel 1 & Tabel 5 [Appendix E]). Pada evaluasi *transfer learning* (fine-tuning) di 10 tugas (5 klasifikasi, 5 segmentasi), Ark-5 dan Ark-6 melampaui model *fully-supervised* maupun *self-supervised* ImageNet dan mengungguli/menyamai model *self-supervised domain-adapted* SimMIM yang dilatih pada 926K CXR — termasuk mencapai AUC `83.05±0.09` pada `2.NIHC` (NIH ChestX-ray14) dan `89.14±0.22` pada `1.CXPT` (CheXpert) (hlm. 6–7, Tabel 2). Pada evaluasi *linear probing*, *few-shot learning* (`10.SIIM`), *false-negative rate* (FNR), dan *gender bias*, Ark-5/Ark-6 dengan backbone lebih kecil dan data lebih sedikit melampaui atau menyamai Google **CXR-FM** (EfficientNet-L2, 480M parameter, 821.544 CXR berlabel normal/abnormal) (hlm. 7–10, Gambar 2–3).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | Pretraining 5–6 dataset publik CXR (hlm. 3, Tabel 1): `1.CXPT` (223.414/-/234), `2.NIHC` NIH ChestX-ray14 (`75.312 / 11.212 / 25.596`), `3.RSNA` (21.295/2.680/2.709), `4.VINC` (15.000/-/3.000), `5.NIHS` (463/65/134), dan untuk Ark-6 ditambah `6.MMIC` (368.879/2.992/5.159). Semua data val & test dikecualikan dari pretraining (hlm. 5, 15). Evaluasi hilir juga mencakup `7.NIHM`, `8.JSRT`, `9.VINR` (segmentasi), dan `10.SIIM` (linear probing & few-shot). | ChestX-ray14, split resmi NIH per pasien + 10% pasien val (`25.596` test resmi) |
| Label unseen | Tidak ada setting zero-shot / kelas unseen. Satu-satunya istilah *unseen* di paper adalah *unseen dataset* (`10.SIIM`, citra tidak ikut pretraining) yang tetap dievaluasi dengan *linear probing* / *few-shot* supervised (hlm. 8). Pada `2.NIHC`, seluruh 14 kelas dipakai saat pretraining maupun fine-tuning/linear probing (hlm. 12, Tabel 3). | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | **Swin Transformer Base (`Swin-B`)**, 88M parameter, resolusi 224 × 224, inisialisasi ImageNet (`swin_base_patch4_window7_224_22kto1k.pth`), dilengkapi projector (output embedding `1 × 1376`) dan multi-task heads per dataset; encoder teacher ditransfer ke tugas hilir (hlm. 5, 7, 15–16, Tabel 5 [Appendix E]). Untuk segmentasi: UperNet + Swin-B (hlm. 6). | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Tidak ada (murni visual supervised multi-dataset; disebut *label-agnostic* karena tiap dataset memakai *task head* terpisah atas label aslinya, tanpa encoder teks atau prompt) (hlm. 5, 13, Tabel 4). | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | Pretraining: task-specific **BCE** (Dataset 1–2, 4–6) atau **CE** (Dataset 3) + consistency loss **MSE** antara embedding projector teacher dan student (hlm. 14–16, Algoritma 1 & Tabel 5 [Appendix E]). Optimizer student: SGD (`lr = 0.3`, Cosine scheduler, batch 200 di 4× V100 32GB, 200 rounds); teacher: stop-gradient, epoch-wise EMA momentum `0.9`. | BCE / ASL, hanya label seen |
| Pemilihan model | Tidak dilaporkan secara eksplisit untuk kriteria pemilihan checkpoint terbaik di val pada pretraining maupun fine-tuning (hlm. 15–16). Evaluasi hilir dilakukan minimal 10 trial (mean ± std) dengan *independent two-sample t-test* ($p < 0{,}05$) (hlm. 15–16). | val mAUROC seen |

## Hasil yang bisa dikutip
Seluruh angka di bawah berasal dari evaluasi **supervised** (fine-tuning atau linear probing), **bukan ZSL/GZSL**.

| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| AUC (%) `2.NIHC` (ChestX-ray14, 14 kelas) — **Ark-6** | Fine-tuning supervised (IN→CXR 704K, Swin-B, 10 trial) | `83.05±0.09` | hlm. 7, Tabel 2 |
| AUC (%) `2.NIHC` — **Ark-5** | Fine-tuning supervised (IN→CXR 335K, Swin-B, 10 trial) | `82.87±0.13` | hlm. 7, Tabel 2 |
| AUC (%) `2.NIHC` — **SimMIM (IN→CXR 926K)** | Fine-tuning supervised (SSL domain-adapted, Swin-B) | `83.04±0.15` (tidak beda signifikan vs Ark-6 di $p=0{,}05$) | hlm. 7, Tabel 2 |
| AUC (%) `2.NIHC` — **Supervised IN** / **SimMIM IN** / **Random** | Fine-tuning supervised (Swin-B) | `81.73±0.14` / `81.95±0.15` / `77.04±0.34` | hlm. 7, Tabel 2 |
| AUC (%) `1.CXPT` (CheXpert) — **Ark-6** / **Ark-5** / **SimMIM (926K)** / **Sup. IN** | Fine-tuning supervised (Swin-B) | `89.14±0.22` / `88.73±0.20` / `88.37±0.40` / `87.80±0.42` | hlm. 7, Tabel 2 |
| Accuracy (%) `3.RSNA` — **Ark-6** / **Ark-5** / **SimMIM (926K)** / **Sup. IN** | Fine-tuning supervised (multi-class, Swin-B) | `74.76±0.35` / `74.73±0.59` / `74.09±0.39` / `73.44±0.46` | hlm. 7, Tabel 2 |
| AUC (%) `4.VINC` (VinDr-CXR) — **Ark-6** / **Ark-5** / **SimMIM (926K)** / **Sup. IN** | Fine-tuning supervised (Swin-B) | `95.07±0.16` / `94.67±0.33` / `91.71±1.04` / `90.35±0.31` | hlm. 7, Tabel 2 |
| AUC (%) `5.NIHS` (Shenzhen TB) — **Ark-6** / **Ark-5** / **SimMIM (926K)** / **Sup. IN** | Fine-tuning supervised (Swin-B) | `98.99±0.16` / `98.92±0.21` / `95.76±1.79` / `93.35±0.77` | hlm. 7, Tabel 2 |
| Dice (%) segmentasi (`7.NIHM`, `8.JSRTLung/Heart/Clavicle`, `9.VINR`) — **Ark-6** | Fine-tuning supervised (UperNet + Swin-B) | `97.68±0.03`, `97.48±0.08`, `94.62±0.16`, `90.05±0.15`, `63.70±0.23` (Ark-5 di `9.VINR`: `63.96±0.30`) | hlm. 7, Tabel 2 |
| Ablasi linear probing `2.NIHC` (Ark-5, embedding `1×1376`) | Teacher (proj ✓, $\mathcal{L}_{\text{consist}}$ ✓) vs Student (✓, ✓) vs Teacher (×, ✓) vs Teacher (×, ×) | `81.39±0.02` vs `81.34±0.04` vs `81.19±0.05` vs `81.09±0.08` | hlm. 13, Tabel 5 [Appendix C] |
| Gender bias (`1.CXPT`, 12 penyakit, 40 fold male/female-only) | Linear probing Ark-6 vs Google CXR-FM | Tidak ada perbedaan signifikan (unbiased) pada 8/12 penyakit untuk Ark-6 vs 4/12 untuk CXR-FM | hlm. 9–10, Gambar 3(b) |
| ZSL / GZSL, AUROC per penyakit di ChestX-ray14, P/R/F1@k, mAP | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **AUC (Area under the ROC curve)**: dipakai untuk seluruh tugas klasifikasi biner/multi-label (`1.CXPT`, `2.NIHC`, `4.VINC`, `5.NIHS`, `10.SIIM`), dilaporkan dalam skala persen (`0–100`) sebagai rata-rata ± standar deviasi dari minimal 10 trial (hlm. 7, Tabel 2; hlm. 15–16, Tabel 5 [Appendix E]). Tidak dirinci apakah AUC per penyakit dihitung untuk seluruh 14 label `2.NIHC` termasuk/tanpa *No Finding*, maupun angka per kelasnya.
- **Accuracy (ACC)**: dipakai untuk klasifikasi multi-kelas pada `3.RSNA` (3 kelas: *Normal*, *No Lung Opacity/Not Normal*, *Lung Opacity*) (hlm. 12, Tabel 3; hlm. 15–16).
- **Dice similarity coefficient (Dice)**: dipakai untuk 5 tugas segmentasi (`7.NIHM`, `8.JSRT` paru/jantung/klavikula, `9.VINR` 20 tulang rusuk) (hlm. 7, Tabel 2; hlm. 16).
- **False-Negative Rate (FNR) & Gender Bias**: dihitung dari hasil *linear probing* pada `1.CXPT` dan `2.NIHC` per gender (hlm. 8–9, Gambar 3(a)); definisi threshold binerisasi untuk menghitung FNR **tidak dilaporkan** di teks. Untuk bias gender di `1.CXPT`, 40 linear classifier dilatih pada 20 fold khusus pria dan 20 fold khusus wanita (mengikuti repo `GenderBias_CheXNet`, mengeluarkan label *No Finding* dan *Support Device*), lalu AUC uji dibandingkan dengan *independent two-sample t-test* (hlm. 9, 15).
- **P/R/F1@k, mAP, AUROC ZSL/GZSL, harmonic mean**: tidak digunakan maupun didefinisikan di paper.

## Perbedaan protokol dengan proyek ini
- **Paradigma tugas (supervised pretraining + fine-tuning/linear probing vs inductive GZSL multi-label)** → Ark tidak melakukan zero-shot learning dan tidak memisahkan kelas seen/unseen; seluruh 14 label ChestX-ray14 dipakai penuh saat pretraining dan evaluasi hilir. **Angka AUC `83.05` (Ark-6) / `81.73` (Sup. IN) tidak sebanding langsung dengan mAUROC GZSL kita**, melainkan hanya relevan sebagai konteks *upper bound* supervised di ChestX-ray14.
- **Risiko *unseen-class label leakage* bila dipakai sebagai backbone** → Ark-5 dan Ark-6 sudah dilatih secara supervised pada `2.NIHC` (semua 14 kelas termasuk Pneumonia, Edema, Emphysema, Fibrosis) serta `1.CXPT`/`6.MMIC` (juga memuat Pneumonia & Edema). Memakai bobot pretrained Ark sebagai backbone di proyek kita akan melanggar aturan keras *inductive ZSL* (informasi label unseen sudah masuk ke encoder visual).
- **Skala data pretraining & arsitektur** → Ark memakai `Swin-B` (88M parameter) dengan pretraining 335K–704K CXR dari 5–6 institusi selama 200 round di 4× V100 32GB (hlm. 15–16), sedangkan proyek kita memakai `DenseNet-121` (~7–8M parameter, pretrained ImageNet) yang dilatih hanya pada 10 label seen dari ChestX-ray14.
- **Split `2.NIHC` (ChestX-ray14)** → Ukuran test set paper (`25.596`) sama persis dengan `test_list.txt` resmi NIH, dan total train+val (`75.312 + 11.212 = 86.524`) sama dengan `train_val_list.txt` resmi NIH (hlm. 3, Tabel 1). Namun paper tidak menyatakan secara eksplisit apakah pemisahan train/val `75.312 / 11.212` dilakukan per pasien.

## Kelemahan / kejanggalan
- **Evaluasi pada dataset yang sama dengan pretraining**: 5 dari 5 tugas klasifikasi fine-tuning di Tabel 2 (`1.CXPT`–`5.NIHS`) dan 5 dari 6 tugas linear probing di Gambar 2(a) memakai dataset yang training split-nya sudah digunakan pada pretraining Ark-5/Ark-6. Meski split val dan test dikecualikan untuk mencegah kebocoran citra uji (hlm. 5, 15), keunggulan Ark pada dataset tersebut mencerminkan *in-domain multi-dataset supervised pretraining*, bukan generalisasi ke kelas penyakit baru (hanya `7.NIHM`, `8.JSRT`, `9.VINR`, dan `10.SIIM` yang benar-benar *unseen dataset*).
- **Angka linear probing (Gambar 2) dan FNR/gender bias (Gambar 3) tidak disajikan dalam tabel**: seluruh hasil perbandingan melawan Google CXR-FM (termasuk *few-shot* pada `10.SIIM` dan FNR) hanya berupa plot tanpa nilai numerik eksplisit maupun definisi threshold FNR (hlm. 8–9). Selain itu, di teks hasil Gambar 2(a) (hlm. 8), kinerja Ark-6 pada `4.VINC` tidak disebut dalam ringkasan kalimat ("Dataset 1,2,5 and 10, and performs comparably ... on 3.RSNA").
- **Penamaan "MIMIC-II" tidak konsisten dengan referensi**: Abstrak, Tabel 1, dan footnote (hlm. 1, 3) menyebut dataset ke-6 sebagai `MIMIC-II [6]`, padahal referensi [6] (hlm. 10) adalah Johnson dkk. (2019) **MIMIC-CXR** (dan jumlah citra `368.879/2.992/5.159` = 377.030 sesuai MIMIC-CXR v2.0.0).
- **Duplikasi penomoran tabel & typo minor**: Terdapat dua **Table 5** di lampiran — Appendix C (hlm. 13, ablasi Ark-5) dan Appendix E (hlm. 16, konfigurasi eksperimen). Di hlm. 7 juga terdapat typo minor *"oragns"* dan di Tabel 4 (hlm. 13) *"CLIP-diven"*.
- **Detail protokol pemilihan checkpoint tidak lengkap**: Paper tidak merinci kriteria pemilihan model terbaik di validation set (early stopping / checkpoint selection) saat pretraining 200 round maupun fine-tuning, dan tidak melaporkan AUC per penyakit pada ChestX-ray14.

## Yang kita pakai atau tiru
- **Tidak dipakai sebagai backbone ZSL**: karena Ark-5/Ark-6 dilatih supervised pada seluruh 14 label ChestX-ray14 (termasuk 4 kelas unseen kita), bobotnya **tidak boleh** dipakai dalam eksperimen inductive GZSL kita.
- **Konteks *upper bound* supervised & latar belakang di laporan**: angka fine-tuning supervised pada test split resmi NIH ChestX-ray14 (`81.73±0.14` untuk Swin-B ImageNet dan `83.05±0.09` untuk Ark-6, hlm. 7, Tabel 2) dapat dikutip sebagai konteks *supervised upper bound* literatur (dengan catatan backbone berbeda dari DenseNet-121 kita), serta menjadi ilustrasi di bab Latar/Diskusi mengapa pendekatan *foundation model* supervised tetap bergantung pada agregasi ratusan ribu citra berlabel dan tidak langsung menyelesaikan deteksi penyakit baru tanpa anotasi (*unseen classes*).

