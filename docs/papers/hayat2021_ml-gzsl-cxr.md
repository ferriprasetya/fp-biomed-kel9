# Multi-Label Generalized Zero Shot Learning for the Classification of Disease in Chest Radiographs

| Field | Isi |
|---|---|
| Sitasi | Hayat, N., Lashen, H., & Shamout, F. E. (2021). Multi-Label Generalized Zero Shot Learning for the Classification of Disease in Chest Radiographs. *Proceedings of Machine Learning Research (MLHC)*, 149:1–16 (PMLR vol. 149, 461–477). |
| File | `docs/papers/pdf/hayat2021_ml-gzsl-cxr.pdf` |
| Ref §17 | 2 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Acuan utama protokol seen/unseen & pembanding kisaran literatur |

## Ringkasan
Paper mengusulkan **CXR-ML-GZSL** (`OUR_e2e`), jaringan end-to-end untuk Generalized Zero-Shot Learning (GZSL) multi-label pada ChestX-ray14 dengan 10 kelas seen dan 4 kelas unseen (Edema, Pneumonia, Emphysema, Fibrosis) (hlm. 1, 8). Fitur visual dari DenseNet-121 dan embedding nama kelas dari BioBERT masing-masing diproyeksikan lewat 3-layer MLP ke ruang laten bersama 128 dimensi, lalu dicocokkan dengan cosine similarity (hlm. 5–8). Model dilatih dengan gabungan ranking loss ($L_{\text{rank}}$), visual-semantic alignment loss ($L_{\text{align}}$), dan semantic inter-class consistency regularizer ($L_{\text{con}}$) (hlm. 6–7). Pada test set ChestX-ray14, model mencapai AUROC seen 0,79, unseen 0,66, harmonic mean 0,72, serta F1@2 0,32 dan F1@3 0,34, mengungguli LESA (2020) dan MLZSL (2018) (hlm. 9, Tabel 1).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | ChestX-ray14, split **acak 70/10/20** (train 30.758, val 4.474, test 10.510; total 45.742 citra dari 112.120); tidak disebut pemisahan per pasien (hlm. 8) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Edema, Pneumonia, Emphysema, Fibrosis (acak dari 14 kelas; citra berlabel unseen dibuang dari train) (hlm. 8) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | DenseNet-121 end-to-end ($f^v \in \mathbb{R}^{1024}$) + visual MLP `1024→512→256→128` (ReLU); resolusi & augmentasi tidak dilaporkan (hlm. 8) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Nama label dari penultimate layer BioBERT (fixed) + semantic MLP simetris ke $\mathbb{R}^{128}$ (hlm. 6, 8) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | $L_{\text{rank}} + \gamma_1 L_{\text{align}} + \gamma_2 L_{\text{con}}$ ($\delta = 0{,}5$), hanya label seen (hlm. 6–8) | BCE / ASL, hanya label seen |
| Pemilihan model | Random search ($\gamma_{1,2} \in \{0{,}1, 0{,}01, 0{,}05\}$, lr $\in \{10^{-4}, 5\times 10^{-5}, 10^{-5}\}$), dipilih lewat **harmonic mean AUROC di validation set** (hlm. 8) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| AUROC Seen / Unseen / H (`OUR_e2e`) | GZSL, test set | 0.79 / 0.66 / 0.72 | hlm. 9, Tabel 1 |
| r@2 / p@2 / f1@2 (`OUR_e2e`) | GZSL, test set, k = 2 | 0.36 / 0.33 / 0.32 | hlm. 9, Tabel 1 |
| r@3 / p@3 / f1@3 (`OUR_e2e`) | GZSL, test set, k = 3 | 0.47 / 0.28 / 0.34 | hlm. 9, Tabel 1 |
| AUROC Seen / Unseen / H (`MLZSL (2018)`) | GZSL, test set | 0.72 / 0.54 / 0.62 | hlm. 9, Tabel 1 |
| AUROC Seen / Unseen / H (`LESA (2020)`) | GZSL, test set | 0.51 / 0.50 / 0.50 | hlm. 9, Tabel 1 |
| AUROC per penyakit unseen (`OUR_e2e`) | GZSL, test set | Pneumonia 0.62, Edema 0.67, Emphysema 0.74, Fibrosis 0.60 | hlm. 9, Tabel 2 |
| AUROC per penyakit seen (`OUR_e2e`) | GZSL, test set | Atelectasis 0.76, Cardiomegaly 0.90, Effusion 0.83, Infiltration 0.70, Mass 0.80, Nodule 0.75, Pneumothorax 0.83, Consolidation 0.69, Pleural Thickening 0.72, Hernia 0.90 | hlm. 9, Tabel 2 |
| Ablasi loss: $L_{\text{rank}}$ saja | GZSL, val set ($\text{lr}=10^{-4}, \gamma_{1,2}=0{,}01$) | S 0.790 / U 0.574 / H 0.665 | hlm. 11, Tabel 3 |
| Ablasi loss: $L_{\text{rank}} + L_{\text{align}}$ | GZSL, val set | S 0.791 / U 0.601 / H 0.683 | hlm. 11, Tabel 3 |
| Ablasi loss: $L_{\text{rank}} + L_{\text{align}} + L_{\text{con}}$ | GZSL, val set | S 0.783 / U 0.663 / H 0.718 | hlm. 11, Tabel 3 |
| Ablasi visual encoder: frozen ImageNet / frozen NIH / end-to-end | GZSL, val set | H 0.660 (U 0.608) / H 0.681 (U 0.609) / H 0.718 (U 0.663) | hlm. 11, Tabel 4 |
| mAP, 95% CI, variasi multi-seed, ZSL-only (4 kelas) | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **Skor inferensi**: cosine similarity $P_x^C = \langle \psi(\rho(x)), \phi(W^C) \rangle$ terhadap seluruh $C = 14$ kelas (seen + unseen) (hlm. 7, Pers. 8).
- **AUROC**: rata-rata AUROC per kelas untuk 10 kelas seen (S) dan 4 kelas unseen (U), serta harmonic mean (H) keduanya (hlm. 9). Hanya setting GZSL yang dilaporkan.
- **r@k, p@k, f1@k ($k \in \{2, 3\}$)**: disebut "overall precision, recall and f1 scores for the top k predictions" pada GZSL, merujuk Lee et al. (2018) dan Huynh & Elhamifar (2020) (hlm. 9). Rumus eksplisit (micro/overall vs rata-rata per citra) tidak ditulis di paper.
- **Threshold**: tidak dipakai saat evaluasi; untuk deployment klinis disarankan urutan ranking atau penentuan threshold lewat analisis sensitivitas/spesifisitas (hlm. 12).

## Perbedaan protokol dengan proyek ini
- **Split acak 70/10/20 tanpa pemisahan pasien** (hlm. 8) vs split resmi NIH per pasien + 10% pasien val kita → pasien yang sama bisa muncul di train dan test, membuat angka paper berpotensi optimistis dan **tidak sebanding langsung**.
- **Ukuran dataset & perlakuan citra `No Finding`**: total citra train + val + test hanya 45.742 (30.758 / 4.474 / 10.510) dari 112.120 citra ChestX-ray14 (hlm. 8), mengindikasikan citra `No Finding` (~60 ribu citra) tidak dimasukkan (meski tidak dinyatakan eksplisit). Test set kita mencakup seluruh citra test resmi NIH termasuk `No Finding` → **sangat memengaruhi P/R/F1@k** (citra tanpa penyakit selalu menghasilkan 0 TP di top-k) dan mengubah prevalensi untuk AUROC.
- **Pemilihan model memakai label unseen di validation**: hyperparameter dan model terbaik dipilih berdasarkan harmonic mean AUROC di validation set (hlm. 8; Tabel 3–4, hlm. 11). Proyek kita menjaga inductive ZSL ketat (pemilihan model hanya dari val mAUROC seen), sehingga angka paper lebih diuntungkan.
- **Sisi teks & loss**: BioBERT (nama label saja) + dual MLP + $L_{\text{rank}} + \gamma_1 L_{\text{align}} + \gamma_2 L_{\text{con}}$ vs PubMedBERT (T1/T2/T3) + proyeksi visual + BCE/ASL kita.
- **Resolusi & preprocessing**: tidak dilaporkan di paper vs 224 × 224 baku di proyek kita.

## Kelemahan / kejanggalan
- **Inkonsistensi angka LESA unseen**: Tabel 1 melaporkan AUROC unseen LESA = `0.50` (H = `0.50`), sedangkan Tabel 2 melaporkan `unseen mean = 0.52` (rata-rata 4 kelas unseen LESA di Tabel 2: `(0.50 + 0.54 + 0.50 + 0.53)/4 = 0.5175 ≈ 0.52`) (hlm. 9, Tabel 1–2).
- **Citra yang hilang tidak dijelaskan**: teks menyebut ChestX-ray14 memiliki 112.120 citra, lalu langsung melaporkan 30.758 train / 4.474 val / 10.510 test tanpa menjelaskan apakah citra `No Finding` dibuang (hlm. 8).
- **Inductive ZSL terkompromi di validation**: paper menegaskan tidak memakai informasi unseen saat training (hlm. 8, 12), tetapi pemilihan model dan ablasi menggunakan harmonic mean AUROC di validation set yang bergantung pada label unseen (hlm. 8, 11).
- **Detail reproduksi kurang lengkap di teks**: resolusi citra, augmentasi, batch size, dimensi input BioBERT, strategi pooling token multi-kata, serta nilai hyperparameter final terpilih untuk Tabel 1–2 tidak ditulis di paper (kode tersedia di GitHub, hlm. 1).
- **Typo notasi Pers. (6)**: $L_{\text{align}} = \frac{1}{N}(1 - \sum_{\forall x \in X^s} \langle \psi(\rho(x)), \phi(w_x) \rangle)$ menempatkan $1$ di luar sumasi alih-alih per citra (hlm. 7).
- Evaluasi hanya pada satu split acak seen/unseen tanpa interval kepercayaan atau multi-seed (sebagian diakui di bagian Limitations, hlm. 12).

## Yang kita pakai atau tiru
- **Split 10 seen / 4 unseen** (Pneumonia, Edema, Emphysema, Fibrosis) diadopsi langsung di `docs/plan/01_data.md` §5.2 dan dikunci di `08_decisions_refs.md` §16.
- **Backbone DenseNet-121 end-to-end** (didukung Tabel 4, hlm. 11: end-to-end jauh mengungguli frozen ImageNet/NIH pada unseen) dipakai sebagai backbone utama di `03_model_training.md` dan `08_decisions_refs.md` §16.
- **Metrik mAUROC-S, mAUROC-U, H, dan P/R/F1@k ($k=2,3$)** diadopsi di `04_evaluation.md` §9.2.
- **Angka 0,79 / 0,66 / 0,72** (dan AUROC per penyakit unseen: Pneumonia 0,62, Edema 0,67, Emphysema 0,74, Fibrosis 0,60) dikutip sebagai **acuan kisaran**, bukan pembanding langsung, di `00_overview.md` §2.4 & §4.2 serta `04_evaluation.md` §9.4.
- Temuan Tabel 3 (kontribusi besar $L_{\text{con}}$ dari U 0,601 → 0,663) menjadi bahan diskusi penting jika proyeksi tunggal kita kalah jauh pada unseen.

