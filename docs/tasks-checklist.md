# Tasks Checklist

Status task saja. Detail (isi, kriteria "selesai jika", alasan) ada di `docs/plan/` sesuai kolom **Ref**
(§13–§15 = `07_team_schedule.md`, §10 = `05_experiments.md`). Jangan menyalin detail ke sini.

- **Status:** `todo` · `doing` · `blocked` · `done` · `dropped`.
- **Notes:** progres parsial (apa yang sudah/belum), penyebab blocked, `run_id`, atau link `result.md`.
- **Aturan edit:** satu task satu baris; ubah hanya kolom Status/Notes baris yang kamu kerjakan; jangan
  merapikan ulang tabel (menghindari conflict). Task baru ditambahkan di akhir kelompoknya.
- **Prefix ID:** F = fondasi, X = eksperimen, A = analisis, R = laporan, M = milestone.

## Fondasi (Ferri)
| ID | Task | Assignee | Fase/target | Status | Notes | Ref |
|---|---|---|---|---|---|---|
| F01 | Repo + struktur folder | Ferri | F1 · 22 Nov | done | | §13.2 |
| F02 | Resize citra 224 → Kaggle dataset tim | Ferri | F1 · 22 Nov | done | pakai mirror resize, tidak resize sendiri | §13.2 |
| F03 | `labels.py` | Ferri | F1 · 22 Nov | done | LABELS, SEEN/UNSEEN(_IDX), NUM_LABELS | §13.2 |
| F04 | Split per pasien + filter unseen + `data_stats.json` | Ferri | F1 · 22 Nov | done | `scripts/make_splits.py`; train 73.901 / val 7.904 / test 25.596 citra, assert pasien bocor lolos | §13.2 |
| F05 | `dataset.py` | Ferri | F1 · 22 Nov | done | `CXRDataset`/`make_loader`, `frac` untuk smoke; diuji di kernel Kaggle: semua 107.401 file ada, batch 64×3×224×224 | §13.2 |
| F06 | `model.py` (ZSL + supervised) | Ferri | F1 · 22 Nov | done | `ZSLModel` (DenseNet-121/ResNet50, τ 0.07, bias), `SupervisedModel`, `build_model`; forward 2×14 diuji di Kaggle | §13.2 |
| F07 | `losses.py` (BCE, ASL) | Ferri | F1 · 22 Nov | done | `BCELoss`, `AsymmetricLoss`, `build_loss`; hanya kolom seen, gradien unseen = 0 (diuji di Kaggle) | §13.2 |
| F08 | `train.py` | Ferri | F1 · 22 Nov | done | `python -m common.train --config ... --set k=v`; AdamW, AMP, ReduceLROnPlateau, early stop val mAUROC_S, test sekali; uji CPU Kaggle (ZSL + supervised) lolos | §13.2 |
| F09 | `evaluate.py` (metrik, bootstrap, paired bootstrap) | Ferri | F1 · 22 Nov | done | `build_metrics` (schema §12.3), `bootstrap_ci`, `paired_bootstrap`; zsl_mAUROC_U = softmax antar 4 unseen; self-check sintetis lolos | §13.2 |
| F10 | Teks T1 + T2 (`sources.csv`) | Ferri | F1 · 22 Nov | done | T2: DO 5, MeSH 5, NCIt 3, HPO 1 (RadLex tidak tersedia via OLS); verbatim, perlu review tim | §13.2 |
| F11 | `encode_text.py` + embedding T1/T2 | Ferri | F1 · 22 Nov | done | 14×768 L2; cos antarkelas tinggi (T1 mean 0.95, T2 mean 0.98), sifat mean pooling BERT, pantau di A03 | §13.2 |
| F12 | Config E01–E04, E07–E09 + `base.yaml` | Ferri | F1 · 22 Nov | done | `configs/<nama>/<run_id>.yaml`; E08 pakai `train_full`/`val_full`; E09 via `scripts/random_baseline.py`; smoke: `--set frac=0.02 epochs=1` | §13.2 |
| F13 | `random_baseline.py` | Ferri | F1 · 22 Nov | done | `scripts/random_baseline.py` → `results/E09_random_s42/` (+ `evaluate.save_run`); uji lokal: test S 0.500 U 0.487 H 0.493, ±85 s | §13.2 |
| F14 | Teks T3 (prompt, raw, validated, README) + embedding T3 | Ferri | F1 · 23 Nov | done | Claude Opus 5.5; raw 70 → validated 63 kalimat; embedding 14×768, cos antarkelas mean 0,993; T3 dibekukan; tanpa validasi radiolog, lihat `texts/T3/README.md` | §13.2 |
| F15 | Config E05/E06 | Ferri | F1 · 23 Nov | done | `configs/ferri/E05_T3_bce_densenet121_s42.yaml` dan `E06_T3_asl_densenet121_s42.yaml`; beda dari E01/E03 (E05) dan E02/E04 (E06) hanya `text`; `common/`, `base.yaml`, dan config lain tidak berubah; nama file config = `<run_id>.yaml` (docs + skill disamakan, aturan di §12.2); forward/backward CPU lolos, GPU belum | §13.2 |
| F16 | `merge_results.py` | Ferri | F1 · 23 Nov | done | `scripts/merge_results.py` → `results/summary.csv`; self-check lolos, diuji pada E03 + E09 (cara pakai di README); tabel lengkap = A01; alasan config di §8.4, config terpilih di §10.4 | §13.2 |
| F17 | `gradcam.py` | Ferri | F1 · 23–25 Nov | done | `scripts/gradcam.py`; target = logit ZSL kelas unseen, layer fitur terakhir (DenseNet `features`, ResNet `layer4`); diuji lokal CPU pada checkpoint E01 (20 citra test, `results/E01_T1_bce_densenet121_s42/gradcam/`); temuan awal (bias ke Edema) di `gradcam/NOTES.md`; A06 (Seif) tinggal menjalankan | §13.2 |
| F18 | Notebook matriks kemiripan teks | Ferri | F1 · 23–25 Nov | done | `notebooks/ferri/F18_text_similarity.ipynb` → `results/text_similarity/`; co-occurrence dari Data_Entry penuh; bagian AUROC melewati run yang belum ada (E05) | §13.2 |
| F19 | Smoke test lolos (Ferri) | Ferri | F1 · 22 Nov | done | `SMOKE_E01_T1_bce_densenet121_s42`, [result.md](experiments/SMOKE_E01_T1_bce_densenet121_s42/result.md); T4 0,61 menit/epoch (2%); re-smoke E01/E01c/E08 lolos setelah P1–P3 (`7910e04`, `50d5fc0`, `1cfca0c`) | §10.3, §13.2 |

## Persiapan anggota
| ID | Task | Assignee | Fase/target | Status | Notes | Ref |
|---|---|---|---|---|---|---|
| P01 | Akun Kaggle + akses dataset tim; smoke test config E01 | Fathur | F1 · 22 Nov | done | Smoke E01 lolos 23 Nov di Kaggle T4: S 0,523 / U 0,545 / H 0,534 (identik dengan smoke Ferri), 1,7 menit; kode via Kaggle Dataset private `fp-biomed-kel9-code` (repo GitHub private) | §14 |
| P02 | Akun Kaggle; smoke test config E03 | Fayyazi | F1 · 22 Nov | done | Smoke E03 lolos: `SMOKE_E03_T2_bce_densenet121_s42` | §14 |
| P03 | Akun Kaggle; smoke test config E07 dan E08 | Seif | F1 · 22 Nov | done | Smoke lolos 23 Nov (2%, 1 epoch, T4): E07 val S 0.535, test H 0.510, 0,57 menit/epoch; E08 val S 0.573, test H 0.562, 0,55 menit/epoch. Angka dari output notebook Kaggle; folder `results/SMOKE_*` tidak diunduh | §14 |

## Eksperimen
| ID | Task | Assignee | Fase/target | Status | Notes | Ref |
|---|---|---|---|---|---|---|
| X01 | E01 DenseNet-121 · T1 · BCE | Fathur | F1 · 23–24 Nov | done | `E01_T1_bce_densenet121_s42` → [result.md](experiments/E01_T1_bce_densenet121_s42/result.md); S 0,726 / U 0,563 / H 0,635; checkpoint: Kaggle Dataset `mfathuraziz/e01-t1-bce-densenet121-s42-ckpt` | §13.3 |
| X02 | E02 DenseNet-121 · T1 · ASL | Fathur | F1 · 24–25 Nov | done | `E02_T1_asl_densenet121_s42` → [result.md](experiments/E02_T1_asl_densenet121_s42/result.md); 9 Des: S 0,787 / U 0,621 / H 0,694, val S 0,833 > E04 sehingga config terpilih §10.4 = E02 (N01/A06 di E04, keputusan tim); checkpoint: Kaggle Dataset `mfathuraziz/e02-t1-asl-densenet121-s42-ckpt` | §13.3 |
| X03 | E03 DenseNet-121 · T2 · BCE | Fayyazi | F1 · 23–24 Nov | done | `E03_T2_bce_densenet121_s42`; [result.md](experiments/E03_T2_bce_densenet121_s42/result.md) | §13.3 |
| X04 | E04 DenseNet-121 · T2 · ASL | Fayyazi | F1 · 24–25 Nov | done | `E04_T2_asl_densenet121_s42`; [result.md](experiments/E04_T2_asl_densenet121_s42/result.md) | §13.3 |
| X05 | E05 DenseNet-121 · T3 · BCE | Ferri | F1 · 23–24 Nov | done | `E05_T3_bce_densenet121_s42` → [result.md](experiments/E05_T3_bce_densenet121_s42/result.md); S 0,670 / U 0,572 / H 0,617; checkpoint: Kaggle Dataset `prasetyaferri/e05-t3-bce-densenet121-s42` | §13.3 |
| X06 | E06 DenseNet-121 · T3 · ASL | Ferri | F1 · 24–25 Nov | done | `E06_T3_asl_densenet121_s42` → [result.md](experiments/E06_T3_asl_densenet121_s42/result.md); S 0,731 / U 0,580 / H 0,647; val S 0,793 (config terpilih tetap E04); checkpoint: Kaggle Dataset `prasetyaferri/e06-t3-asl-densenet121-s42` | §13.3 |
| X07 | E07 ResNet50 · T1 · BCE | Seif | F1 · 23–24 Nov | done | `E07_T1_bce_resnet50_s42`; [result.md](experiments/E07_T1_bce_resnet50_s42/result.md) | §13.3 |
| X08 | E08 supervised 14 label (upper bound) | Seif | F1 · 24–25 Nov | done | `E08_supervised_bce_densenet121_s42`; [result.md](experiments/E08_supervised_bce_densenet121_s42/result.md) | §13.3 |
| X09 | E09 baseline acak (lower bound) | Seif | F1 · 23 Nov | done | `E09_random_s42`; [result.md](experiments/E09_random_s42/result.md) | §13.3 |
| X01c | E01c ablasi centering embedding (T1, `center_emb: true`) | Ferri | F1 · 24–25 Nov | dropped | dibatalkan 6 Des (§16 v1.6); config `configs/ferri/E01c_T1_bce_densenet121_center_s42.yaml` | §13.3 |
| X10 | E10–E11 seed 43, 44 config terbaik | Pemilik config terbaik | F2 · 27 Nov–4 Des | dropped | dibatalkan 6 Des (§16 v1.6); variasi seed masuk Keterbatasan | §14 |
| X12 | E12 ResNet50 · teks & loss terbaik | Seif | F2 · 27 Nov–4 Des | dropped | dibatalkan 6 Des (§16 v1.6); H4 dijawab E07 vs E01 | §13.3 |
| X13 | E13 encoder CXR-BERT (opsional) | Fayyazi | F2 · 27 Nov–4 Des | dropped | dibatalkan 6 Des (§16 v1.6) | §13.3 |
| X14 | B1 reproduksi Hayat dkk., kode & protokol paper | Seif | 6 Des | done | 8 Des, GPU lokal: B1a bobot rilis → [result.md](experiments/B1a_hayat_released/result.md) S 0,783 / U 0,643 / H 0,706; B1b training ulang → [result.md](experiments/B1b_hayat_retrain_s1002/result.md) S 0,789 / U 0,619 / H 0,694 (paper 0,79 / 0,66 / 0,72: seen tereproduksi, unseen tidak penuh); kode resmi menonaktifkan L_align dan memilih checkpoint dari AUROC seen; `scripts/hayat_b1.py` + patch siap untuk B2; checkpoint B1b: Kaggle Dataset `seifeldeinakbar/b1b-hayat-retrain-s1002` | §10.1, §10.2 |
| X15 | B2 reproduksi Hayat dkk., split & pemilihan model kita | Fayyazi | 6 Des | done | Hasil terbaru: batch 16, val 7.904/test 25.596, test sekali; S/U/H 0,7597/0,6208/0,6833. Training tanpa No Finding (28.448); [result.md](experiments/B2_hayat_s42/result.md). | §10.1, §10.2 |
| X16 | Studi literatur metode selain ZSL | Ferri | 6 Des | done | [09_n01_metode_selain_zsl.md](plan/09_n01_metode_selain_zsl.md): 4 paper direview (ref §17 no. 13–16); N01 = generalized few-shot (MetaChest) + fusi teks–prototipe, disepakati tim 6 Des (§16 v1.7) | §14 revisi |
| X17 | N01 eksperimen selain ZSL | Ferri | 7 Des | done | `N01a_T2_proto_densenet121_s42` → [result.md](experiments/N01a_T2_proto_densenet121_s42/result.md), `N01b_T2_linear_densenet121_s42` → [result.md](experiments/N01b_T2_linear_densenet121_s42/result.md), `N01c_T2_fusion_densenet121_s42` → [result.md](experiments/N01c_T2_fusion_densenet121_s42/result.md); k = 10: U 0,620 / 0,720 / 0,631 (E04 ZSL 0,562), N01b terbaik di semua k; `scripts/fewshot.py`, keputusan implementasi §10 `09_n01`; Kaggle T4 25 menit (kernel `prasetyaferri/n01-fewshot-e04`) | §10.1 |
| X18 | E04 DenseNet-121 · T2 · ASL · seed 43 | Fayyazi | Revisi · 19 Des | done | 22 Des · [E04_T2_asl_densenet121_s43](experiments/E04_T2_asl_densenet121_s43/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X19 | E04 DenseNet-121 · T2 · ASL · seed 44 | Fayyazi | Revisi · 19 Des | done | 22 Des · [E04_T2_asl_densenet121_s44](experiments/E04_T2_asl_densenet121_s44/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X20 | F2 · MLP Fusion · seed 42 | Fayyazi | Revisi · 19 Des | done | 22 Des · [F2_T1_asl_mlp_s42](experiments/F2_T1_asl_mlp_s42/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X21 | F2 · MLP Fusion · seed 43 | Fayyazi | Revisi · 20 Des | done | 22 Des · [F2_T1_asl_mlp_s43](experiments/F2_T1_asl_mlp_s43/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X22 | F2 · MLP Fusion · seed 44 | Fayyazi | Revisi · 20 Des | done | 22 Des · [F2_T1_asl_mlp_s44](experiments/F2_T1_asl_mlp_s44/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X23 | P01 · Inferensi BioViL/Xplainer | Fayyazi | Revisi · 20 Des | done | 22 Des · [P01_biovil_xplainer_test](experiments/P01_biovil_xplainer_test/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X24 | E06 DenseNet-121 · T3 · ASL · seed 43 | Ferri | Revisi · 19 Des | done | 18 Des · [E06_T3_asl_densenet121_s43](experiments/E06_T3_asl_densenet121_s43/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X25 | E06 DenseNet-121 · T3 · ASL · seed 44 | Ferri | Revisi · 19 Des | done | 18 Des · [E06_T3_asl_densenet121_s44](experiments/E06_T3_asl_densenet121_s44/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X26 | F3 · Spatial Cross-Attention · seed 42 | Ferri | Revisi · 20 Des | done | 23 Des · Colab L4 · [F3_T1_asl_xattn_s42](experiments/F3_T1_asl_xattn_s42/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X27 | F3 · Spatial Cross-Attention · seed 43 | Ferri | Revisi · 20 Des | done | 23 Des · Colab L4 · [F3_T1_asl_xattn_s43](experiments/F3_T1_asl_xattn_s43/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X28 | E02 DenseNet-121 · T1 · ASL · seed 44 | Fathur | Revisi · 20 Des | done | 23 Des · [E02_T1_asl_densenet121_s44](experiments/E02_T1_asl_densenet121_s44/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X29 | E02 DenseNet-121 · T1 · ASL · seed 43 | Fathur | Revisi · 20 Des | done | 23 Des · [E02_T1_asl_densenet121_s43](experiments/E02_T1_asl_densenet121_s43/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X30 | F1 · Low-Rank Bilinear · seed 42 | Fathur | Revisi · 20 Des | done | 23 Des · [F1_T1_asl_bilinear_s42](experiments/F1_T1_asl_bilinear_s42/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |
| X31 | F1 · Low-Rank Bilinear · seed 43 | Fathur | Revisi · 20 Des | done | 23 Des · [F1_T1_asl_bilinear_s43](experiments/F1_T1_asl_bilinear_s43/result.md) | [§3.1](plan/10_revisi_pasca_demo.md) |

## Analisis
| ID | Task | Assignee | Fase/target | Status | Notes | Ref |
|---|---|---|---|---|---|---|
| A01 | `merge_results.py` → tabel gabungan E01–E09 (lalu tiap malam) | Fathur | F1 · 25 Nov | done | 9 Des: `results/summary.csv` 12 run (E01–E09, N01a/b/c); B1a/B1b ditolak by design (split Hayat, val 4.477); E01c dibatalkan | §13.3 |
| A02 | Grad-CAM checkpoint E01 | Seif | F1 · 25 Nov | done | dipenuhi lewat F17: `results/E01_T1_bce_densenet121_s42/gradcam/` (20 citra test) + `NOTES.md` (bias ke Edema); interpretasi final = A06 | §13.3 |
| A03 | Matriks kemiripan teks T1/T2/T3 | Fayyazi | F1 · 25 Nov | done | dipenuhi lewat F18: `notebooks/ferri/F18_text_similarity.ipynb` → `results/text_similarity/`; interpretasi = A07 | §13.3 |
| A04 | Bootstrap CI + paired bootstrap perbandingan utama | Fathur | F2 · 4 Des | done | 9 Des: `scripts/bootstrap_analysis.py` → `results/A04_bootstrap/` (CI per run identik dengan `metrics.json`; 15 pasangan × S/U/H + per label unseen, termasuk E02; `paired_forest.png`) | §13.5, §14 |
| A05 | Analisis kesalahan | Ferri | F2 · 4 Des | dropped | dilebur ke R04 Diskusi (§16 v1.6) | §13.5 |
| A06 | Grad-CAM final (model terbaik) + interpretasi | Seif | F2 · 4 Des | done | 8 Des: E04 (config terpilih) `results/E04_T2_asl_densenet121_s42/gradcam/` + pembanding E01 vs E04 (25 citra/label, CAM 4 kelas unseen per citra) `scripts/gradcam_a06.py` → `results/A06_gradcam/` + [NOTES.md](../results/A06_gradcam/NOTES.md); top-1 unseen 0,27 (E01, runtuh ke Edema) / 0,35 (E04, Pneumonia/Fibrosis), korelasi antar-CAM 0,76 / 0,85 → heatmap tidak spesifik kelas | §13.5 |
| A07 | Interpretasi kemiripan teks | Fayyazi | F2 · 4 Des | dropped | dilebur ke R04 Diskusi (§16 v1.6) | §13.5 |
| A08 | Kinerja per penyakit | Fathur | F2 · 4 Des | done | 9 Des: `results/A08_per_disease/` (AUROC 14 label × 12 run + CI, `unseen_auroc_ci.png`, `auroc_heatmap.png`); dibahas di R03 §5.3 | §13.5 |

## Laporan dan presentasi
| ID | Task | Assignee | Fase/target | Status | Notes | Ref |
|---|---|---|---|---|---|---|
| R01 | Pendahuluan, related work, kerangka laporan | Seif | F3 · 11 Des | done | [R01_pendahuluan_related_work.md](report/R01_pendahuluan_related_work.md): kerangka bab, Bab 1–2; 9 Des: §1.4 diperbarui ke config terpilih E02 + B2 + CI/paired bootstrap A04, Abstrak dan draft Bab 7 Kesimpulan ditulis (Bab 7 untuk disepakati dengan Fayyazi); menunggu review silang R05 | §13.5 |
| R02 | Metode (arsitektur, training, sisi teks) | Ferri | F3 · 11 Des | done | 9 Des: [R02_metode.md](report/R02_metode.md) Bab 3 (formulasi, T1/T2/T3 + validasi + encoding, arsitektur, BCE/ASL, training + dinamika dari log, pembanding, N01a/b/c, matriks eksperimen); + Lampiran A (teks T1/T2/T3) dan B (config); sitasi hanya dari `docs/papers/` (2, 3, 6, 7, 8, 10, 13); temuan: lr scheduler hanya turun di epoch early stopping (tidak berpengaruh); menunggu review silang R05 | §13.5 |
| R03 | Data, protokol evaluasi, hasil | Fathur | F3 · 11 Des | done | 9 Des: [R03_data_protokol_hasil.md](report/R03_data_protokol_hasil.md) Bab 4 + Bab 5 lengkap termasuk E02; sisa `[TBD]` B2 (Fayyazi), tempel Grad-CAM A06, keputusan tim config terpilih E02 vs basis N01/A06 E04; 9 Des (dicentang Seif): `[TBD]` B2 sudah terisi, Grad-CAM A06 sudah ditempel, keputusan E02/E04 selesai v1.8 | §13.5 |
| R04 | Diskusi | Fayyazi | F3 · 11 Des | done | [Bab 6 Diskusi](report/R04_diskusi.md); mencakup A05/A07, hasil inti, B1/B2, N01, Grad-CAM, dan keterbatasan; menunggu review silang R05 | §13.5 |
| R05 | Review silang tiap bab | Semua | F3 · 11 Des | done | 9 Des (Seif): [R05_review_silang.md](report/R05_review_silang.md), yaitu validitas klaim literatur vs `docs/papers/` dan konsistensi angka antarbab vs `results/`; angka hasil konsisten; perbaikan R01/A06 sudah; tindak lanjut naskah R03/R04 dan kesimpulan diterapkan (R05 §E); keputusan E02/E04 selesai v1.8; 9 Des (Ferri): review bab Seif (R01 + A06) di R05 §F, angka cocok semua, 1 P1 (nada klaim Grad-CAM di Abstrak/§1.4) + P2/P3 untuk Seif; F1–F7 sudah ditindaklanjuti Seif 9 Des; 9 Des (dicentang Seif): semua temuan P1 sudah ditindaklanjuti; sisa P3 typo "Ko-occurence" R04 baris 23 | §14 |
| R06 | Slide + demo | Semua | F3 · 11 Des | todo | 9 Des | §14 |
| R07 | README repo final | Ferri | F3 · 11 Des | done | 9 Des: `README.md` final disusun selaras dengan `final_report.pdf` (ringkasan, temuan RQ1–RQ5, tabel E01–E09/B1–B2/N01, reproduksibilitas, daftar 6 penulis) | §14 |

## Milestone
| ID | Task | Assignee | Fase/target | Status | Notes | Ref |
|---|---|---|---|---|---|---|
| M01 | "Fondasi siap" diumumkan (F01–F13, F19 done) | Ferri | 22 Nov ±21.00 | done | Perubahan `common/`: `dataset.py` shuffle saat `train=True` (`7910e04`); `evaluate.py` kunci `gzsl_at_k_findings` + ZSL dari logit (`50d5fc0`); `model.py` flag `center_emb` default off (`1cfca0c`); aturan `checkpoint_link.txt` = URL Kaggle Dataset (`469d382`); Tambahan catatan §16 v1.4 | §13.1, §14 |
| M02 | Demo progress 50% (apa yang sudah dikerjakan sampai 3 Des) | Semua | 3 Des | done | dipresentasikan 3 Des: fondasi F01–F19, E01, E03, E04, E05, E07, E08, E09, A01–A03; E02/E06 belum (dijadwalkan 6 Des). Feedback dosen di §16 v1.6. Definisi lama (26 Nov, X01–X09 done) diganti | §14 |
| M03 | Baseline pipeline lengkap + rencana metode selain ZSL | Semua | 6 Des | done | selesai jika X02, X06, X14, X15 selesai (atau dicatat gagal), config terpilih dikunci, metode N01 ditetapkan (X16) (terpenuhi: X02, X06, X14, X15, X16 done; config terpilih E02 dikunci v1.8; dicentang Seif 9 Des) | §14 revisi |
| M04 | Eksperimen selain ZSL selesai | Semua | 7 Des | done | selesai jika X17 (N01) selesai dan tercatat via `analyze-result` (terpenuhi 7 Des: 3 result.md + 3 baris summary.md) | §14 revisi |
| M05 | Feature freeze + analisis akhir | Semua | akhir 7 Des | done | tidak ada eksperimen baru setelahnya; A04, A06, A08 selesai; `results/summary.csv` final (terpenuhi: A04, A06, A08 done; `results/summary.csv` ada; dicentang Seif 9 Des) | §14 revisi |
| M06 | Pengumpulan paper + PPT | Semua | 9 Des 23:59 WIB | doing | 9 Des: paper IEEE final selesai (`final_report.pdf` / `final_report.tex`, 9 hlm, review Round 1 + `R06_method_comparison.md`); sisa PPT final + pengumpulan | §14 revisi |
