# Knowledge-enhanced visual-language pre-training on chest radiology images

| Field | Isi |
|---|---|
| Sitasi | Zhang, X., Wu, C., Zhang, Y., Xie, W., & Wang, Y. (2023). Knowledge-enhanced visual-language pre-training on chest radiology images. *Nature Communications*, 14, 4542. https://doi.org/10.1038/s41467-023-40260-7 |
| File | `docs/papers/pdf/zhang2023_kad-cxr.pdf` |
| Ref §17 | 5 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Pembanding / latar (vision-language pre-training berbasis laporan radiologi + knowledge graph UMLS; motivasi pengayaan semantik teks di luar nama label mentah) |

## Ringkasan
Paper mengusulkan **Knowledge-enhanced Auto Diagnosis (KAD)**, kerangka vision-language pre-training dua tahap pada pasangan citra rontgen dada dan laporan radiologi (MIMIC-CXR) yang mengintegrasikan pengetahuan domain medis dari knowledge graph **Unified Medical Language System (UMLS)** (hlm. 1–2, 6–9). Pada **Stage 1**, encoder teks berbasis PubMedBERT di-fine-tune dengan contrastive learning pada pasangan *concept–definition* dan triplet *concept–relation–concept* dari UMLS sehingga konsep dengan CUI yang sama berdekatan di ruang embedding (hlm. 2, 8–9). Pada **Stage 2**, laporan radiologi diekstrak menjadi entitas klinis beserta status kehadirannya (menggunakan RadGraph, aturan heuristik UMLS, atau ChatGPT), lalu image encoder (default ResNet-50) dan **Disease Query Network (DQN)** berbasis Transformer decoder dilatih bersama dengan contrastive loss dan BCE pada entitas yang diekstrak (hlm. 2, 8–10). Pada evaluasi *cross-dataset zero-shot*, KAD mencapai rata-rata AUC 0,786 (95% CI 0,770–0,808) di ChestXray14 (hlm. 3; 0,789 di Tabel 1–2, hlm. 6), AUC 0,905 dan MCC 0,589 di CheXpert (hlm. 6, Tabel 1) — mengungguli rata-rata tiga radiolog pada 3 dari 5 patologi secara signifikan secara statistik (hlm. 1, 4) — serta AUC ≥ 0,700 pada 111 dari 177 kelas unseen di PadChest (hlm. 3).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | Pre-training pada **MIMIC-CXR** (377.110 citra, 227.835 studi, 65.379 pasien; hanya bagian *findings* & *impressions*) (hlm. 7). Evaluasi zero-shot & fine-tuning pada 4 dataset eksternal: PadChest (39.053 citra teranotasi radiolog, 193 kelas), NIH ChestXray14 (**split resmi per pasien + 10% pasien train sebagai val**), CheXpert (val 200 studi, test 500 studi, 5 tugas kompetisi), dan ChestX-Det10 (3.543 citra, split resmi) (hlm. 7–8) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Di PadChest: 177 kelas unseen dari 193 (16 kelas seen oleh DQN saat pre-training) (hlm. 3). Di ChestXray14: **hanya 1 kelas unseen ("fibrosis")** dari 14 kelas; 13 kelas lainnya muncul di laporan MIMIC-CXR (hlm. 3). Di CheXpert: zero-shot lintas dataset (5 kelas kompetisi) (hlm. 4, 7) | Pneumonia, Edema, Emphysema, Fibrosis (ke-4 tidak pernah muncul saat training) |
| Backbone citra | Default **ResNet-50** (output residual block ke-4) pada 224 × 224; ablasi ViT-16 (224) serta ResNet-50 pada 512 × 512 dan 1024 × 1024 (hlm. 6, 8–10) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | **Stage 1**: PubMedBERT di-fine-tune 100K step pada UMLS (pasangan konsep–definisi & triplet konsep–relasi–konsep, max length 256) (hlm. 8–10). **Stage 2**: ekstraksi entitas laporan via ScispaCy + RadGraph (default), heuristik UMLS, atau ChatGPT; saat inferensi query ke DQN cukup berupa nama penyakit (hlm. 2, 8–10) | PubMedBERT mean pooling (frozen); T1 (nama label) / T2 (ontologi) / T3 (deskripsi LLM) |
| Loss | Stage 1: supervised contrastive loss per CUI ($L_{\text{knowledge}}$, Pers. 2) (hlm. 8–9). Stage 2: $L_{\text{KAD}} = L_{\text{contrast}} + L_{\text{dqn}}$ (contrastive loss citra–teks dua arah + BCE keberadaan entitas $Q$ dari DQN dengan modul *Random Select* fitur citra/teks sebagai key/value) (hlm. 9, Pers. 6–7) | BCE / ASL, hanya label seen |
| Pemilihan model | Pre-training 50 epoch (warmup 5 epoch, AdamW `lr=1e-4`, batch size 64) — kriteria pemilihan checkpoint pre-training tidak dilaporkan; threshold probabilitas untuk MCC/F1/ACC dipilih dengan memaksimalkan MCC pada **validation set dataset target** (hlm. 5, 7, 10) | val mAUROC seen (tanpa threshold untuk unseen) |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Macro AUC ChestXray14 (KAD, 14 penyakit) | Zero-shot lintas dataset (MIMIC-CXR → ChestXray14, 13 seen / 1 unseen) | 0.786 (95% CI 0.770, 0.808) | hlm. 3 (merujuk Supp. Table 1) |
| ChestXray14: AUC / MCC / F1 / ACC — `w/ RadGraph (KAD)` (ResNet-50, 224) | Zero-shot, macro average 14 penyakit | 0.789 / 0.280 / 0.323 / 0.816 | hlm. 6, Tabel 1 & Tabel 2 |
| ChestXray14: AUC / MCC / F1 / ACC — `KAD w/o Stage1` (PubMedBERT tanpa UMLS) | Zero-shot, ablasi | 0.752 / 0.228 / 0.274 / 0.748 | hlm. 6, Tabel 1 |
| ChestXray14: AUC / MCC / F1 / ACC — `KAD w/o random select` | Zero-shot, ablasi | 0.751 / 0.242 / 0.290 / 0.780 | hlm. 6, Tabel 1 |
| ChestXray14: AUC / MCC / F1 / ACC — `KAD w/o DQN` | Zero-shot, ablasi | 0.672 / 0.144 / 0.109 / 0.747 | hlm. 6, Tabel 1 |
| ChestXray14: AUC / MCC / F1 / ACC — `w/ UMLS` (heuristik) vs `w/ ChatGPT` | Zero-shot, ablasi ekstraksi entitas | 0.773 / 0.268 / 0.308 / 0.833 vs 0.784 / 0.284 / 0.336 / 0.845 | hlm. 6, Tabel 1 |
| ChestXray14: AUC / MCC / F1 / ACC — `ViT-16 (224)` / `ResNet-50 (512)` / `ResNet-50 (1024)` | Zero-shot, ablasi backbone & resolusi | 0.785 / 0.276 / 0.321 / 0.807 · 0.788 / 0.278 / 0.321 / 0.817 · 0.802 / 0.306 / 0.347 / 0.828 | hlm. 6, Tabel 2 |
| CheXpert: AUC / MCC / F1 / ACC — `w/ RadGraph (KAD)` (ResNet-50, 224) | Zero-shot, macro average 5 kelas kompetisi (n = 500) | 0.905 / 0.589 / 0.647 / 0.875 | hlm. 6, Tabel 1 & Tabel 2 |
| CheXpert: F1 & MCC rata-rata KAD vs 3 radiolog (5 kelas) | Zero-shot, test set (n = 500) | F1: KAD 0.647 (95% CI 0.591, 0.702) vs Radiolog 0.619 (0.585, 0.642); MCC KAD lebih tinggi signifikan pada Atelectasis 0.613 vs 0.548, Edema 0.666 vs 0.507, Pleural Effusion 0.702 vs 0.548 | hlm. 4 |
| PadChest: jumlah kelas unseen dengan AUC ≥ 0,900 dan ≥ 0,700 | Zero-shot, 177 kelas unseen (n = 39.053) | 31 kelas ≥ 0.900; 111 kelas ≥ 0.700 | hlm. 3, Fig. 2b |
| PadChest: AUC 5 kelas seen KAD (mengungguli supervised CheXNet) | Zero-shot (n = 39.053) | Atelectasis 0.809 (0.796–0.822), Cardiomegaly 0.916 (0.913–0.919), Consolidation 0.910 (0.896–0.924), Edema 0.966 (0.958–0.974), Pneumonia 0.835 (0.829–0.842) | hlm. 3 |
| AUC per penyakit ChestXray14 (termasuk Fibrosis saja), mAP, P/R/F1@k | — | tidak dilaporkan di PDF utama (detail per penyakit di Supplementary Tables 1–4) | hlm. 3–6 |

## Definisi metrik di paper
- **AUC (AUROC)**: dihitung langsung dari probabilitas prediksi model per penyakit; angka di Tabel 1–2 dan Fig. 3 adalah **macro average** di seluruh penyakit pada dataset target (hlm. 4, 6, 10).
- **MCC, F1, dan ACC**: probabilitas prediksi diubah menjadi prediksi biner positif/negatif menggunakan **threshold per kelas yang dicari dengan memaksimalkan MCC pada validation set dataset target**; threshold yang sama dipakai untuk menghitung MCC, F1, dan ACC, lalu dirata-rata secara makro di seluruh penyakit (hlm. 6, 10).
- **Confidence Interval (95% CI)**: non-parametric bootstrap 1.000 kali resampling dengan pengembalian berukuran $n$ (sama dengan ukuran dataset uji), mengambil persentil ke-2,5 dan ke-97,5 ($\alpha = 0{,}05$) (hlm. 10).
- **Pointing Game (zero-shot grounding, ChestX-Det10)**: titik respons maksimum pada rata-rata cross-attention map di layer Transformer DQN; dianggap positif jika jatuh di dalam bounding box ground-truth radiolog, lalu dihitung akurasinya (hlm. 4, 10).

## Perbedaan protokol dengan proyek ini
- **Sumber supervisi (pasangan citra–laporan MIMIC-CXR + UMLS + RadGraph vs label-only ChestX-ray14)** → KAD dilatih pada 377.110 citra beserta laporan radiologi bebas dari MIMIC-CXR dan knowledge graph UMLS (hlm. 7–9), sedangkan proyek kita murni **label-only** pada 10 label seen ChestX-ray14 tanpa laporan radiologi. Angka AUC ChestXray14 KAD (0,786–0,789) **tidak sebanding langsung** dengan GZSL label-only kita.
- **Definisi "zero-shot" dan jumlah kelas unseen di ChestXray14** → di KAD, "zero-shot" berarti *cross-dataset transfer* (tidak pernah melihat citra ChestXray14 saat pre-training), tetapi **13 dari 14 penyakit ChestXray14 sudah muncul di laporan training MIMIC-CXR** dan hanya 1 kelas ("fibrosis") yang benar-benar unseen (hlm. 3). Proyek kita memisahkan 10 seen / 4 unseen (Pneumonia, Edema, Emphysema, Fibrosis) secara ketat pada dataset yang sama.
- **Penggunaan validation set target untuk threshold** → KAD mencari threshold optimal (memaksimalkan MCC) pada validation set dataset target untuk menghitung MCC, F1, dan ACC (hlm. 5, 7, 10). Proyek kita menjaga inductive ZSL ketat (tidak memakai label unseen di validation set untuk memilih model maupun threshold; evaluasi ranking menggunakan AUROC dan P/R/F1@k).
- **Arsitektur pencocokan & encoder teks** → KAD melakukan fine-tuning PubMedBERT di UMLS (Stage 1) dan memakai **Disease Query Network (DQN)** berbasis Transformer decoder + *Random Select* (hlm. 8–9), sementara proyek kita memakai PubMedBERT frozen (mean pooling) dengan proyeksi visual dan cosine similarity langsung. Menariknya, ablasi `KAD w/o Stage1` (PubMedBERT mentah) turun dari 0,789 → 0,752 dan `KAD w/o DQN` turun drastis ke 0,672 di ChestXray14 (hlm. 6, Tabel 1).
- **Backbone & split ChestXray14** → KAD memakai ResNet-50 (default 224 × 224) sementara backbone utama kita DenseNet-121 (ResNet-50 sebagai pembanding). Namun, protokol split ChestXray14 keduanya **identik**: split resmi NIH per pasien + 10% pasien train sebagai validation set (hlm. 7).

## Kelemahan / kejanggalan
- **Ketidakkonsistenan minor angka dan tabel di teks utama**:
  - Teks Results (hlm. 3) dan teks Ablation (hlm. 10) menyebut rata-rata AUC KAD di ChestXray14 sebesar `0.786` (dan CheXpert `0.906` di hlm. 10), sedangkan Tabel 1 dan Tabel 2 (hlm. 6) melaporkan `0.789` untuk ChestXray14 dan `0.905` untuk CheXpert.
  - Subbagian *"Cross-modal contrastive learning without entity extraction"* (hlm. 10) merujuk baris `"KAD w/o entity extraction"` di tabel (0,772 → 0,786 di ChestXray14; 0,897 → 0,906 di CheXpert), tetapi baris tersebut **tidak ada di Tabel 1** (hlm. 6).
  - Keterangan Tabel 1 dan Tabel 2 (hlm. 6) menyatakan *"Numbers within parentheses indicate 95% CI. The best results are bold."*, namun **tidak ada satu pun angka 95% CI dalam tanda kurung** di kedua tabel tersebut. Selain itu, pada Tabel 1 kolom CheXpert F1, `w/ RadGraph (KAD)` (`0.647`) dicetak tebal sebagai yang terbaik padahal `KAD w/o random select` lebih tinggi (`0.671`).
  - Baris `w/ UMLS` di Tabel 1 disebut sebagai `w/ heuristic rule` di catatan kaki tabel (hlm. 6).
- **Detail arsitektur & reproduksi yang hilang di PDF utama**: jumlah entitas $Q$ pada entity set DQN (hanya `finding_list` 40 temuan yang terlihat di prompt ChatGPT, hlm. 9), dimensi embedding $d$, jumlah layer/head DQN, nilai temperature $\tau$, dan kriteria pemilihan checkpoint pre-training tidak ditulis di teks utama (kode tersedia di GitHub, hlm. 10).
- **Ketergantungan pada relasi di knowledge base dan validation set**: diakui di bagian Limitations (hlm. 5) bahwa KAD tetap butuh validation set untuk menentukan threshold probabilitas per penyakit, serta tidak dapat memprediksi penyakit yang terisolasi di UMLS dan tidak pernah muncul di laporan (contoh: *pectum carinatum*).
- **Sebagian besar angka per kelas berada di Supplementary Information**: hasil per penyakit ChestXray14 (termasuk kinerja pada satu-satunya kelas unseen "fibrosis"), CheXpert, dan ChestX-Det10 tidak tercantum di PDF utama (hanya grafik dan referensi ke Supplementary Tables 1–4, hlm. 3–6).

## Yang kita pakai atau tiru
- **Posisi & motivasi celah riset (`docs/plan/00_overview.md` §2.4)**: KAD dikutip bersama CheXzero dan Xplainer sebagai perwakilan model vision-language pre-training berbasis pasangan citra–laporan (MIMIC-CXR) yang kuat tetapi membutuhkan laporan radiologi — menegaskan posisi proyek kita pada setting **label-only** tanpa laporan.
- **Motivasi eksperimen sumber teks T2/T3 vs T1 & analisis kemiripan teks (`docs/plan/04_evaluation.md` §11)**: temuan ablasi `KAD w/o Stage1` (hlm. 6, Tabel 1; hlm. 10) bahwa PubMedBERT mentah mengkodekan nama penyakit yang berbeda hampir identik (*anisotropy* / kurang diskriminatif) dan kalah 0,037 AUC dari encoder yang diperkaya definisi/relasi UMLS menjadi landasan kuat untuk menguji apakah definisi ontologi (T2) dan deskripsi radiologis LLM (T3) mampu memisahkan embedding kelas jauh lebih baik daripada nama label saja (T1).
- **Validasi protokol split ChestXray14 & bootstrap CI (`docs/plan/01_data.md`, `04_evaluation.md` §9.3)**: penggunaan split resmi NIH per pasien + 10% pasien train sebagai validation set (hlm. 7) serta non-parametric bootstrap 1.000 resample untuk 95% CI ($\alpha = 0{,}05$, hlm. 10) sejalan penuh dengan desain evaluasi kita.
- **Validasi pilihan resolusi 224 × 224 (`docs/plan/08_decisions_refs.md` §16)**: Tabel 2 (hlm. 6) dan pembahasan hlm. 10 menunjukkan bahwa menaikkan resolusi dari 224 ke 512 hampir tidak mengubah AUC klasifikasi ChestXray14 (`0.789` vs `0.788`), sedangkan peningkatan resolusi lebih berdampak pada lokalisasi/grounding — mendukung efisiensi keputusan resolusi 224 × 224 di proyek kita.
