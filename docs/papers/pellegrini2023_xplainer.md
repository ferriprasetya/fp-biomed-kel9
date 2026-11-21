# Xplainer: From X-Ray Observations to Explainable Zero-Shot Diagnosis

| Field | Isi |
|---|---|
| Sitasi | Pellegrini, C., Keicher, M., Özsoy, E., Jiraskova, P., Braren, R., & Navab, N. (2023). Xplainer: From X-Ray Observations to Explainable Zero-Shot Diagnosis. *Medical Image Computing and Computer Assisted Intervention – MICCAI 2023* (Part V), LNCS 14224, 420–429. Springer, Cham. https://doi.org/10.1007/978-3-031-43904-9_41 (PDF lokal: arXiv:2303.13391v3, 28 Jun 2023) |
| File | `docs/papers/pdf/pellegrini2023_xplainer.pdf` |
| Ref §17 | 6 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Latar & inspirasi desain teks deskripsi LLM tervalidasi (T3) serta pembanding zero-shot VLM pada ChestX-ray14 |

## Ringkasan
Paper mengusulkan **Xplainer**, kerangka zero-shot multi-label untuk diagnosis rontgen dada yang explainable by design dengan pendekatan *classification-by-description* di atas model vision-language **BioViL** (CLIP biomedis pretrained pada pasangan citra–laporan MIMIC-CXR) (hlm. 1–2). Alih-alih memprediksi nama penyakit secara langsung, Xplainer memprediksi probabilitas kemunculan sekumpulan observasi klinis (deskriptor visual radiografi) per patologi—yang diinisialisasi menggunakan **ChatGPT** lalu diverifikasi dan disaring oleh radiolog berpengalaman—menggunakan contrastive prompting positif vs negatif bergaya laporan radiologi (`"There is/are (no) <observation> indicating <pathology>."`), lalu menggabungkannya menjadi probabilitas diagnosis (hlm. 2–4). Pada setting zero-shot out-of-domain, Xplainer mencapai mean AUROC **84.92** pada CheXpert validation, **80.58** pada CheXpert test, dan **71.73** pada test set resmi ChestX-ray14 (25.596 citra, 14 kelas), mengungguli CheXzero (74.73 pada CheXpert test) dan Seibold et al. (78.86 pada CheXpert val; 71.23 pada ChestX-ray14 test) (hlm. 4–5, Tabel 1). Ablasi menunjukkan bahwa contrastive prompting (+18,35 poin), penambahan indikasi patologi (+7,35 poin), gaya laporan (+0,57 poin), penyaringan deskriptor oleh radiolog (+0,33 s.d. +1,31 poin), serta multi-view mean aggregation semuanya meningkatkan AUROC (hlm. 5–7, Tabel 3–6).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | Evaluasi zero-shot murni (tanpa training di target): **CheXpert** (val 200 pasien, test 500 pasien; 14 kelas termasuk No Finding & Support Devices) dan **ChestX-ray14** (test set 25.596 citra, 14 patologi; sesuai split resmi NIH). Pretraining BioViL di MIMIC-CXR (hlm. 2, 4) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Seluruh 14 kelas evaluasi bersifat zero-shot pada level dataset target (tidak ada label supervisi saat inferensi; tidak ada split seen/unseen di ChestX-ray14) (hlm. 2, 4) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | Image encoder dari **BioViL** (CLIP pretrained MIMIC-CXR, frozen); resolusi & preprocessing tidak dilaporkan di teks (hlm. 2) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Text encoder dari **BioViL** (frozen); daftar observasi per patologi (4–7 deskriptor/kelas, Tabel 7) dibuat dengan ChatGPT (diakses 2023-03-08) lalu disaring radiolog, diformat contrastive `"There is/are (no) <observation> indicating <pathology>."` (hlm. 2–4, 10–12) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | Tidak ada training tambahan (pure zero-shot inference dengan cosine similarity + softmax pos vs neg + agregasi observasi); satu percobaan tambahan melatih Naive Bayes out-of-domain pada MIMIC-CXR berlabel CheXpert labeler (hlm. 2–3, 8) | BCE / ASL, hanya label seen |
| Pemilihan model | Tidak ada training/checkpoint selection pada target; desain prompt diablasikan pada CheXpert validation set (hlm. 5–6, Tabel 3–6) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Mean AUROC Xplainer | Zero-shot (pretrain MIMIC), CheXpert val / test / ChestX-ray14 test | 84.92 / 80.58 / 71.73 | hlm. 4, Tabel 1 |
| Mean AUROC CheXzero [15] | Zero-shot (pretrain MIMIC), CheXpert test | 74.73 | hlm. 4, Tabel 1 |
| Mean AUROC Seibold et al. [14] | Zero-shot (pretrain MIMIC), CheXpert val / ChestX-ray14 test | 78.86 / 71.23 | hlm. 4, Tabel 1 |
| Mean AUROC Seibold et al. [14] (in-domain) | Pretrain MIMIC + PadChest + ChestX-ray14, CheXpert val / ChestX-ray14 test | 83.24 / 78.33* | hlm. 4, Tabel 1 |
| AUROC per penyakit unseen kita pada ChestX-ray14 (Xplainer) | Zero-shot, ChestX-ray14 test (25.596 citra) | Pneumonia 70.83, Edema 81.46, Emphysema 74.02, Fibrosis 62.25 (rata-rata 4 kelas = 72.14) | hlm. 5, Tabel 2 |
| AUROC per penyakit seen kita pada ChestX-ray14 (Xplainer) | Zero-shot, ChestX-ray14 test (25.596 citra) | Cardiomegaly 79.71, Consolidation 71.87, Atelectasis 66.86, Pneumothorax 72.18, Pleural Effusion 79.11, Infiltration 68.81, Mass 70.28, Nodule 64.74, Pleural Thickening 67.44, Hernia 74.60 (rata-rata 10 kelas = 71.56) | hlm. 5, Tabel 2 |
| Ablasi gaya prompt: Pathology-based contrastive | Zero-shot, CheXpert val | 76.14 | hlm. 6, Tabel 3 |
| Ablasi gaya prompt: Observation Basic (positif saja) | Zero-shot, CheXpert val | 58.65 | hlm. 6, Tabel 3 |
| Ablasi gaya prompt: Observation Contrastive | Zero-shot, CheXpert val | 77.00 | hlm. 6, Tabel 3 |
| Ablasi gaya prompt: + Pathology Indication | Zero-shot, CheXpert val | 84.35 | hlm. 6, Tabel 3 |
| Ablasi gaya prompt: + Report Style | Zero-shot, CheXpert val | 84.92 | hlm. 6, Tabel 3 |
| Ablasi deskriptor: ChatGPT mentah vs Refined radiolog | Zero-shot, CheXpert val / test / ChestX-ray14 test | 83.61 / 79.94 / 71.40 vs 84.92 / 80.58 / 71.73 | hlm. 6, Tabel 4 |
| Ablasi kelas `No Finding`: Explicit Prompting vs Rule-based | Zero-shot, CheXpert val | 79.64 vs 88.82 | hlm. 6, Tabel 5 |
| Ablasi multi-view: Single Frontal vs Max vs Mean Aggregation | Zero-shot, CheXpert val | 84.19 vs 84.77 vs 84.92 | hlm. 6, Tabel 6 |
| Eksperimen pembobotan deskriptor (Naive Bayes di MIMIC-CXR) | Out-of-domain supervised, CheXpert test | 81.37 (naik dari 80.58) | hlm. 8 |
| mAP, P/R/F1@k, 95% CI, variasi multi-seed | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **Probabilitas observasi**: untuk setiap observasi $o_{p_i}$ ($i = 1, \dots, N$) pada patologi $p$, dihitung cosine similarity antara embedding citra dan prompt positif untuk memperoleh $P_{\text{pos}}(o_{p_i})$ serta prompt negatif untuk $P_{\text{neg}}(o_{p_i})$, lalu diambil softmax terhadap pasangan positif vs negatif untuk menghasilkan probabilitas kehadiran observasi $P(o_{p_i})$ (hlm. 2–3, Fig. 1).
- **Probabilitas patologi**: digabung sebagai $P(p) = \sum_{i=1}^N \log(P(o_{p_i})) \div N$ (hlm. 3, Pers. 1; lihat catatan kejanggalan di bawah mengenai hilangnya $\exp$ dibanding Fig. 1). Untuk pasien dengan beberapa citra, probabilitas positif dan negatif observasi dirata-ratakan antar citra terlebih dahulu sebelum menghitung $P(p)$ (hlm. 3, 6–7).
- **Kelas `No Finding`** (hanya dievaluasi pada CheXpert): dimodelkan secara rule-based sebagai ketiadaan ke-13 label lainnya (hlm. 6, Tabel 5).
- **Evaluasi**: multi-label **Area Under the ROC-curve (AUC)** per kelas (dilaporkan dalam skala persen 0–100) antara probabilitas positif patologi dan label ground truth, lalu dirata-ratakan (macro mean AUC) (hlm. 4–5). Threshold tidak digunakan saat evaluasi kuantitatif.

## Perbedaan protokol dengan proyek ini
- **Pretraining berbasis pasangan citra–laporan radiologi (MIMIC-CXR) vs klasifikasi GZSL dari label seen ChestX-ray14**: Xplainer mengandalkan BioViL yang sudah dilatih secara contrastive pada ratusan ribu laporan radiologi MIMIC-CXR (yang memuat seluruh istilah patologi dan observasinya dalam teks bebas), sedangkan proyek kita melatih visual encoder dari nol pada label seen ChestX-ray14 tanpa laporan radiologi → **angka AUROC tidak sebanding langsung** karena perbedaan sumber supervisi/pretraining.
- **Tidak ada pembagian seen/unseen di ChestX-ray14**: Xplainer mengevaluasi seluruh 14 kelas secara zero-shot murni (tanpa training di ChestX-ray14, sehingga tidak ada bias kelas seen vs unseen seperti pada GZSL). Namun, **test set ChestX-ray14 yang dipakai sama persis** (25.596 citra resmi NIH, hlm. 4), sehingga angka per kelas di Tabel 2 tetap sangat berguna sebagai referensi tingkat kesulitan relatif tiap patologi dan acuan kinerja VLM berbasis laporan.
- **Prompting per-observasi contrastive (positif vs negatif) + agregasi vs satu vektor embedding per kelas**: Xplainer menghitung cosine similarity terhadap 4–7 pasangan prompt positif/negatif per penyakit lalu mengagregasikannya, sedangkan proyek kita memakai satu embedding rata-rata (mean pooling PubMedBERT) per kelas untuk T1/T2/T3.
- **Pemilihan desain prompt di CheXpert validation**: seluruh ablasi gaya prompt dan agregasi dilakukan pada CheXpert val (hlm. 5–6), lalu diterapkan ke CheXpert test dan ChestX-ray14 test tanpa tuning tambahan di ChestX-ray14.
- **Cakupan metrik**: paper hanya melaporkan AUROC, tanpa P/R/F1@k, mAP, maupun harmonic mean seen/unseen (H).

## Kelemahan / kejanggalan
- **Inkonsistensi notasi pada Persamaan (1) vs Gambar 1**: Persamaan (1) (hlm. 3) menulis $P(p) = \sum_{i=1}^N \log(P(o_{p_i})) \div N$, yang nilainya negatif ($\le 0$), padahal Fig. 1 (hlm. 3) menampilkan `Joint Probability = 0.57` dari `[0.67, 0.64, 0.59, 0.41]`. Nilai `0.57` sebenarnya adalah geometric mean $\exp\left(\frac{1}{4}\sum \log P\right) \approx 0.5675$, artinya operator $\exp(\cdot)$ terlewat ditulis pada Pers. (1) (meski urutan ranking untuk AUROC tetap invarian secara monotonik).
- **Typo pada diskusi Qualitative Results (hlm. 7)**: teks menulis *"In the false positive case, the model misses the pacemaker but detects some implant..."*, padahal pada Fig. 2 kasus pacemaker (`Support Devices / Foreign Objects`, probabilitas `0.48`) adalah **False Negative (FN)**, bukan false positive.
- **Kontribusi observasi visual murni vs nama patologi tercampur**: pada Tabel 3 (hlm. 6), *Observation Contrastive* tanpa nama patologi hanya mencapai `77.00` (nyaris sama dengan *Pathology-based* `76.14`), sementara penambahan `+ pathology Indication` melonjakkan AUC ke `84.35` (+7,35 poin). Ini menunjukkan bahwa nama patologi dalam prompt masih memegang peran sangat besar.
- **Asumsi independensi dan bobot seragam antar deskriptor**: diakui penulis di Discussion (hlm. 8) bahwa joint probability menganggap semua deskriptor muncul bersamaan dengan bobot sama, padahal manifestasi klinis bervariasi.
- **Detail reproduksi kurang lengkap di teks**: resolusi citra, preprocessing, parameter skala/temperature softmax pada BioViL, serta cara persis memperoleh $P_{\text{pos}}$ dan $P_{\text{neg}}$ dari cosine similarity tidak dijabarkan di teks (hanya merujuk repositori GitHub, hlm. 1).
- **Evaluasi terbatas pada AUROC tanpa interval kepercayaan**: tidak ada 95% CI, uji signifikansi, maupun metrik berbasis ranking/threshold; pada CheXpert val kelas `Fracture` tidak ada (`–`, hlm. 5, Tabel 2).
- **Typo kecil di Supplementary Table 7 (hlm. 12)**: deskriptor kelas `Nodule` tertulis `"small round oral shaped spots"` (kemungkinan maksudnya *oval*).

## Yang kita pakai atau tiru
- **Alur pembuatan teks T3 (LLM + verifikasi klinis/radiologi)**: pendekatan Xplainer yang membangkitkan deskripsi temuan visual radiografi per penyakit lewat LLM (ChatGPT) lalu menyaring deskriptor yang tidak relevan/keliru dengan pengetahuan klinis—serta bukti empiris di Tabel 4 (hlm. 6) bahwa teks LLM mentah sudah kuat dan penyaringan meningkatkan performa konsisten di semua split—menjadi **inspirasi dan pembenaran metodologis** untuk sumber teks **T3** di `docs/plan/02_text_semantics.md` dan `docs/plan/00_overview.md`.
- **Daftar deskriptor visual ChestX-ray14 di Supplementary Table 7 (hlm. 10–12)**: mencakup seluruh 14 kelas ChestX-ray14 (termasuk 4 kelas unseen kita: Pneumonia, Edema, Emphysema, Fibrosis), sehingga dapat dijadikan pembanding/referensi kualitas temuan radiografi saat memvalidasi deskripsi T3.
- **Posisi latar belakang di laporan (`docs/plan/00_overview.md` §2.3)**: Xplainer (2023) bersama CheXzero (2022) dan KAD (2023) dikontraskan sebagai keluarga VLM yang bergantung pada pasangan citra–laporan (MIMIC-CXR), berbeda dengan skenario ChestX-ray14 kita yang tanpa laporan radiologi.
- **Acuan kisaran AUROC per penyakit pada test set resmi ChestX-ray14 (25.596 citra)**: mean 71,73 (unseen kita: Pneumonia 70,83, Edema 81,46, Emphysema 74,02, Fibrosis 62,25) berguna untuk diskusi bahwa **Fibrosis** secara intrinsik sulit bahkan bagi VLM berbasis laporan (62,25, terendah dari 14 kelas di Tabel 2), sedangkan **Edema** paling mudah dikenali dari deskripsi visual (81,46).
