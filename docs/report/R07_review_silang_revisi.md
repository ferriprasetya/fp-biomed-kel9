# R07 — Review silang revisi pasca-demo (Method, Discussion, Abstract, Conclusion)

Reviewer: Muhammad Fathur Aziz · 23 Des 2026 · cakupan: `final_report.tex` Bab 3 *Method* (Ferri), Bab 6 *Discussion*,
Abstract, dan Conclusion (Fayyazi), versi `main` commit `5590099`. Bab 5 *Results* tidak direview di sini.

Cara cek: (a) rumus, dimensi, dan jumlah parameter dicocokkan dengan `common/model.py` dan config, termasuk instansiasi
semua model di CPU (`pretrained=False`); (b) setting training dicocokkan dengan `configs/base.yaml`, `common/train.py`,
`common/losses.py`, `scripts/fewshot.py`, dan `log.txt` tiap run; (c) teks T1–T3 dicocokkan dengan `texts/`;
(d) angka dicocokkan dengan `results/summary.csv`, `results/A04_bootstrap/`, `results/A06_gradcam/`,
`results/text_similarity/`, dan `embeddings/`; (e) `\ref`/`\cite` dicek dengan skrip. LaTeX belum dikompilasi (tidak ada
compiler di mesin reviewer).

Prioritas: **P1** = salah atau menyesatkan, harus diperbaiki sebelum dikumpulkan, **P2** = sebaiknya diperbaiki,
**P3** = kecil. Rata-rata ± std memakai std sampel (n − 1).

**Belum dihitung sebagai temuan** (run masih berjalan): E02 s43/s44 dan F1 s42–s44 (Fathur), F3 s42/s43 (Ferri). Tanda
`[...]` pada usulan teks diisi setelah run tersebut selesai.

## Ringkasan

- **Method sebagian besar cocok dengan kode.** Yang salah: klaim teks dibekukan sebelum semua training (M1), jumlah
  parameter F3 (M2), aturan kurasi T3 (M3), dan lingkungan training (M4).
- **Discussion, Abstract, dan Conclusion masih menggambarkan studi lama satu seed.** Fusion F1–F3, I01, P01/P02, dan
  multi-seed belum dibahas sama sekali (D1, D2, A1, C1). Angka lama yang dikutip sendiri cocok dengan `results/`.
- **Repo belum bisa mengompilasi laporan**: `references.bib` dan folder `figures/` tidak ada (G1).

---

## A. Method (Bab 3) — pemilik: Ferri

| # | Prioritas | Lokasi dan kutipan | Masalah | Bukti | Usulan teks |
|---|---|---|---|---|---|
| M1 | **P1** | *Class semantic representations*: "All texts are finalized and frozen **before any model training begins**." | Tidak benar untuk T3. T3 dibuat dan divalidasi setelah E03 selesai, dan hasil E03 sudah diketahui saat validasi. T1/T2 memang dibekukan lebih dulu. | `texts/T3/README.md` ("Hasil E03 sudah diketahui saat validasi … validasi tidak blind"; "dibekukan sebelum ada run T3"); git: E03 di-commit 22 Nov 13:01, T3 22 Nov 21:09 | "T1 and T2 were frozen before any full training run. T3 was generated, curated, and frozen before any T3 run, but after the E03 (T2+BCE) results were known; the curation did not use AUROC or embedding similarity, but it was not blind to E03." |
| M2 | **P1** | Tabel `tab:fusion_spec`: F3 "7.7M" | 7,7M adalah varian `kv_projection: shared` yang tidak dipakai. Ketiga config F3 (s42, s43, s44) dan config hasil s44 memakai `separate`, yaitu 7.938.689 parameter (**7,9M**). Akibatnya F3 tampak lebih kecil dari E02, padahal sedikit lebih besar. Rumus F3 dengan $W_k$ dan $W_v$ terpisah sudah benar. | `build_model` di `common/model.py`; `configs/ferri/F3_*`, `configs/seif/F3_*`, `results/F3_T1_asl_xattn_s44/config.yaml`; hitungan di bagian D | Ganti sel menjadi "7.9M". Lebih informatif: ganti kolom menjadi "Total (added)" dengan E02 "7.87M (0.92M)", F1 "7.41M (0.46M)", F2 "7.68M (0.72M)", F3 "7.94M (0.98M)". |
| M3 | P2 | Paragraf T3: "(ii) remove overly generic statements **shared across many diseases** … (iv) strip formatting artifacts **or embedded disease names**" | Aturan yang dipakai berbeda. README menyatakan tumpang tindih antarpenyakit **bukan** alasan membuang jika didukung sumber; yang dibuang adalah kalimat yang berlaku untuk hampir semua opasitas. Aturan "perbaikan tidak menambah temuan baru" tidak disebut. Tidak ada satu pun dari 9 edit yang menghapus nama penyakit. Teks final juga masih berbagi ciri (air bronchogram ada di Pneumonia, Consolidation, dan Infiltration). | `texts/T3/README.md` bagian Validasi; selisih `raw.json` dan `validated.json` | "(i)~keep a finding only if it is visible on a frontal CXR and supported by T2, radiology references, or Xplainer; (ii)~overlap between diseases alone is not a reason for removal; (iii)~correct or remove findings that are unsupported, hard to see on plain radiographs, or applicable to almost any opacity; and (iv)~corrections must not introduce new findings. Formatting artifacts were also stripped." |
| M4 | P2 | *Training and model selection*: "**All runs were trained on Kaggle (NVIDIA T4)**" | F3 s44 dilatih lokal di RTX 4060, B1b juga lokal di RTX 4060. Notebook F3 s42/s43 disiapkan untuk Google Colab. | `docs/experiments/F3_T1_asl_xattn_s44/result.md`, `docs/experiments/B1b_hayat_retrain_s1002/result.md`, `notebooks/ferri/colab_F3_s42_s43.ipynb` | "Most runs were trained on Kaggle GPUs; F3 seed 44 and B1b were trained locally on an NVIDIA RTX 4060 [and F3 seeds 42--43 on Google Colab]. The environment of each run is recorded in the repository." |
| M5 | P2 | *Training and model selection*: "**All runs share identical, untuned hyperparameters** … **all runs** effectively trained with a constant learning rate"; "legacy comparison runs (…, B2) use seed 42" | Tidak berlaku untuk reproduksi Hayat: B2 memakai batch 16, Adam, dan 39 epoch (terbaik epoch 30); B1b memakai seed 1002. Untuk E01–E08, F2, F3 s44, dan I01 klaim ini benar (log: lr baru turun pada epoch berhenti). | `docs/experiments/B2_hayat_s42/result.md`, `docs/experiments/B1b_hayat_retrain_s1002/result.md`, `results/*/log.txt` | "All runs trained with our pipeline (E01--E08, F1--F3, I01) share identical, untuned hyperparameters: … The Hayat reproductions keep the settings of the official code (B2: batch size 16, seed 42, best epoch 30; B1b: seed 1002)." |
| M6 | P2 | *Architecture*: "we compare three additional inductive fusion families on the selected configuration (E02 …)" | Perlu dinyatakan bahwa E02 dipilih dari matriks E01–E06 sebelum fusion ada. Jika aturan val S diterapkan ke semua run, F3 s44 (0,8348) dan F2 s43 (0,8347) lebih tinggi dari E02 s42 (0,8333), sehingga pembaca bisa menganggap aturan pemilihan dilanggar. | `results/summary.csv` kolom `val_mAUROC_S`; `11_adr_revisi_pasca_demo.md` glosarium "Config Terpilih" | Tambah: "E02 was selected among the cosine runs E01--E06 at seed 42, before the fusion study; F1--F3 are controlled comparisons against it and did not take part in this selection." |
| M7 | P3 | Fig. `fig:arch`, caption "ZSL architecture." | Diagram hanya menggambarkan jalur cosine. Feedback #1 meminta teknik fusion diperjelas dan rencana revisi menjanjikan diagram perbandingan. Persamaan dan tabel sudah ada, diagram F1–F3 belum. | `10_revisi_pasca_demo.md` §1 baris 1 | Minimal ubah caption: "Base ZSL architecture with cosine fusion (E01--E06). F1--F3 replace the MLP projection and the cosine block; F3 also uses the feature map before global pooling." Lebih baik: tambah panel kecil F1/F2/F3. |
| M8 | P3 | Paragraf F3: "$a_c=\text{MHA}(q_c,K,V)$" | `nn.MultiheadAttention` masih punya proyeksi Q/K/V dan output sendiri setelah $W_q, W_k, W_v$ (263.168 parameter). Tanpa catatan ini, jumlah parameter tidak bisa diturunkan dari rumus. | `SpatialCrossAttentionModel` di `common/model.py` | Tambah: "The MHA block keeps its own internal query, key, value, and output projections." |
| M9 | P3 | Paragraf T3: "one **API call** per disease" | Teks dibuat lewat Claude Code CLI, satu proses baru per penyakit, bukan panggilan API langsung. | `texts/T3/README.md` bagian Generation | "(Claude Opus 5.5 via the Claude Code CLI; one independent call per disease, no images)" |
| M10 | P3 | Paragraf T2: "full term IDs **and URLs** in Appendix~B" | Tabel lampiran hanya memuat term ID. URL ada di repo. | Lampiran "T1 names and T2 sources"; `texts/T2/sources.csv` | "(term IDs in the Appendix; URLs in the project repository)". Pakai `\ref`, bukan "Appendix~B" yang ditulis manual. |

## B. Discussion (Bab 6) — pemilik: Fayyazi

| # | Prioritas | Lokasi dan kutipan | Masalah | Bukti | Usulan teks |
|---|---|---|---|---|---|
| D1 | **P1** | *Limitations* (2): "**all ZSL runs use one training seed (42)**" | Sudah salah. E04, E06, F2, dan I01 lengkap 3 seed, dan Bab 3 menyatakan desain 3 seed. | `results/summary.csv`; Method *Training and model selection* | "(2) \emph{Statistical inference:} the core ASL runs, the fusion variants, and I01 use three seeds (42--44), which gives only a coarse variance estimate; E01, E03, E05, E07, E08, and B2 use one seed, so the BCE, backbone, and supervised comparisons do not include training variance; …" |
| D2 | **P1** | Seluruh Bab 6 | Tidak ada pembahasan fusion (F1–F3), image-only (I01), VLP (P01/P02), maupun varians seed. Tiga dari lima feedback dosen (#1, #2, #5) bergantung pada bab ini, dan #3 belum diinterpretasikan. | Pencarian "F1", "F2", "F3", "I01", "P01", "P02" di Bab 6 tidak memberi hasil; `10_revisi_pasca_demo.md` §3.2 menugaskan isi ini ke Bab 6 | Lihat empat paragraf usulan di bagian B.1. |
| D3 | **P1** | *Generic abnormality*: "Because **neither a text-free seen-abnormality baseline (e.g., max/mean seen probability)** nor a shuffled-text control was evaluated, we cannot separate …"; juga *Limitations* (1) | Setelah I01 ada, baseline tanpa teks ini bisa dihitung dari `scores_test.npy` tanpa training. Hitungan reviewer (bagian E): U = 0,554 ± 0,009 (rata-rata probabilitas 10 kelas seen, 3 seed). E02 s42 (0,621) lebih tinggi 0,059–0,076, tetapi E04 s42 (0,562) dan E01 (0,563) hampir sama dengan baseline ini, dan E03 (0,536) di bawahnya. Ini menjawab keterbatasan yang paling sering disebut di laporan, dan membuat perbandingan dengan skor acak 0,487 saja kurang informatif. | `results/I01_*/scores_test.npy`, `results/summary.csv`, bagian E | Jika tim setuju memakai angka ini (masukkan skripnya ke `scripts/` dulu): "A text-free baseline that scores every unseen class with the mean seen-class probability of I01 already reaches an unseen AUROC of 0.554 $\pm$ 0.009 over three seeds, well above uniform random (0.487). E02 (seed 42) exceeds it by 0.06--0.08, whereas E01 (0.563) and E04 (0.562 at seed 42) do not clearly exceed it. Part of the ZSL gain over random is therefore generic abnormality detection. A shuffled-text control was not evaluated." Jika tidak dipakai, kalimat lama masih benar dan temuan ini turun menjadi P3. |
| D4 | P2 | *Why does richer text not help*: "with T3, **pairwise cosines reach 0.993--0.998 ($\approx 5.1^\circ$ separation, capping maximum inter-class logit differences at $\approx 1.28$**" | 0,993 adalah rata-rata dan 0,998 maksimum; minimumnya 0,976. Angka 5,1° dan 1,28 hanya berlaku untuk cosine 0,996 (contoh di Bab 3), bukan batas untuk semua pasangan. Batas sebenarnya 1,68 pada cosine rata-rata dan 3,13 pada pasangan terjauh. | `embeddings/class_emb_T3.pt`; Tabel `tab:cos` | "with T3, the mean pairwise cosine is 0.993 (range 0.976--0.998); a typical unseen--nearest-seen cosine of 0.996 corresponds to $\approx 5.1^\circ$ and caps the logit difference of that pair at $\approx 1.28$ under $\tau=0.07$," |
| D5 | P2 | *Generic abnormality*: "unseen text vectors lie within **cosine 0.95--0.998 of seen vectors**" | Rentang salah. Cosine unseen–seen sebenarnya 0,896–0,977 (T1), 0,970–0,993 (T2), 0,982–0,997 (T3). Untuk tetangga seen terdekat: 0,958–0,997. | `embeddings/`, `results/text_similarity/unseen_nearest_seen.csv` | "because every unseen text vector has a seen neighbor at cosine 0.958--0.997" |
| D6 | P2 | *Role of the loss*: "ASL **improves all three text sources**" | Untuk T3, kenaikan U tidak stabil antar-seed: E06 − E05 = +0,009 (s42), −0,001 (s43), +0,014 (s44), dengan E05 hanya satu seed. S dan H tetap naik pada semua seed. | `results/summary.csv` (E05; E06 s42–44) | "ASL improves S and H for all three text sources; its unseen gain is clear for T1 and T2 at seed 42 but not robust for T3 (E06 minus the single-seed E05: $+$0.009, $-$0.001, and $+$0.014 for seeds 42--44)." |
| D7 | P2 | *Limitations* (3): "E02's narrow 0.002 validation margin over E04" | Perlu dikaitkan dengan varians seed. Val S E04 antar-seed 0,819–0,831 (std 0,006), tiga kali margin 0,002, jadi pemilihan E02 atas E04 bergantung pada seed. | `results/summary.csv` kolom `val_mAUROC_S` | "… and E02's 0.002 validation margin over E04, which is smaller than E04's seed-to-seed standard deviation in validation S (0.006), uncertain;" |
| D8 | P3 | *Few-shot*: "reaches 0.718 mean U (0.720 median episode), exceeding E04 by $+$0.159 and E02 by $+$0.099" | Selisih dihitung dari episode median (0,720), tetapi kalimat bersubjek rata-rata 0,718. Dari rata-rata, selisihnya +0,156 dan +0,097. | `results/A04_bootstrap/paired_bootstrap.csv`; `results/summary.csv` | "reaches 0.718 mean U over 20 episodes, $+$0.156 over E04 and $+$0.097 over E02 (median episode: 0.720, $+$0.159 and $+$0.099)" |

### B.1 Usulan paragraf untuk D2

Angka di bawah sudah dicek ke `results/summary.csv`. Kesimpulan akhir tentang fusion menunggu E02 3 seed, F1, dan F3.

1. **Fusion (feedback #1).**
   "\textbf{Does the fusion mechanism limit transfer?} Replacing cosine scoring did not improve unseen transfer in the
   runs completed so far. The concat/Hadamard MLP (F2) reaches U of 0.594 $\pm$ 0.008 and H of 0.674 $\pm$ 0.007 over
   three seeds, and at the shared seed 42 it trails E02 on U (0.587 vs.\ 0.621). Cross-attention (F3) reaches U of
   [0.582 at seed 44; mean $\pm$ std], F1 reaches [..], and E02 reaches [mean $\pm$ std]. F2 and F3 match E02 on seen
   validation AUROC, so their lower unseen AUROC is consistent with extra interaction capacity fitting the ten seen text
   vectors, although we did not test this mechanism directly."
2. **Image-only (feedback #2).**
   "\textbf{Does the text branch help seen classes?} The image-only baseline I01 reaches a seen AUROC of 0.792 $\pm$
   0.002, compared with 0.787 for E02 at seed 42 [E02 mean $\pm$ std], 0.779 $\pm$ 0.005 for F2, 0.777 $\pm$ 0.002 for
   E04, and 0.731 $\pm$ 0.001 for E06. We therefore find no evidence that the text branch improves seen-class
   performance; its benefit is the ability to score unseen diseases, at a small cost with T1 and a large cost with T3."
3. **VLP (feedback #3).**
   "\textbf{Label-only versus report-pretrained models.} BioViL (P01) and CheXzero (P02) reach U of 0.634 and 0.619
   without NIH training, close to E02 at seed 42 (0.621), but lower S (0.642 and 0.713 vs.\ 0.787). Their profiles
   differ by disease: both exceed 0.80 on Edema but fall below 0.5 on Fibrosis. The comparison is descriptive because
   their report pretraining may include diseases that are unseen in our protocol."
4. **Varians seed (feedback #5).**
   "\textbf{Seed variance.} Differences between text sources are partly within training noise. Under ASL, the T3$-$T2
   difference in U is $+$0.019, $+$0.005, and $-$0.005 for seeds 42--44, so the seed-42 advantage of T3 over T2 is not
   robust, although its paired bootstrap interval excludes zero. The seen-class drop of T3 relative to T2 is stable
   ($-$0.044 to $-$0.049). Test-image bootstrap intervals for one checkpoint do not capture this variance."

## C. Abstract dan Conclusion — pemilik: Fayyazi

| # | Prioritas | Lokasi dan kutipan | Masalah | Bukti | Usulan teks |
|---|---|---|---|---|---|
| A1 | **P1** | Abstract, seluruhnya: "The selected configuration (T1 with ASL) reaches …" | Hanya menggambarkan studi lama. Tidak menyebut 3 seed, perbandingan fusion, I01, atau P01/P02, dan tidak menyatakan bahwa angka E02 berasal dari satu seed. | `results/summary.csv`; Method | Tambah setelah kalimat ASL: "We further compare cosine scoring with low-rank bilinear, MLP, and spatial cross-attention fusion, add an image-only seen-class baseline, and repeat the core runs over three seeds." Ganti angka utama dengan "[E02 mean $\pm$ std over three seeds]". Tambah hasil: "Alternative fusion does not improve unseen AUROC over cosine scoring [confirm after F1/F3], and the image-only baseline matches or exceeds the text-based models on seen classes (0.792 $\pm$ 0.002). Two report-pretrained models evaluated on the same test images reach unseen AUROC of 0.634 (BioViL) and 0.619 (CheXzero)." |
| C1 | **P1** | Conclusion: "Future work should test … matched-loss supervised bounds, **multiple training seeds**, …"; kalimat lain hanya membahas E01–E08, B2, dan N01 | Multi-seed ditulis sebagai *future work* padahal sudah dikerjakan. Fusion, I01, dan VLP tidak disimpulkan. | `results/summary.csv` | Hapus "multiple training seeds". Tambah: "Across three seeds, [fusion conclusion after F1/F3]; the image-only baseline reached a seen AUROC of 0.792 $\pm$ 0.002, so the text branch enabled unseen scoring without improving seen classes. BioViL and CheXzero reached similar unseen AUROC on the same test images (0.634 and 0.619) but lower seen AUROC." |
| C2 | P2 | Conclusion: "**ASL consistently outperformed BCE**"; Abstract: "ASL outperforms BCE for all three text sources" | Terlalu kuat untuk U pada T3 (lihat D6), dan sisi BCE hanya satu seed. | `results/summary.csv` | "ASL outperformed BCE on seen AUROC and H for all three text sources, while its unseen gain was not robust for T3" |
| C3 | P2 | Conclusion: "**reflecting** severe embedding anisotropy"; Abstract: "**point to** encoder-pooling collapse" | Lebih kuat dari Bab 6, yang menulis "causality was not directly tested". | Discussion paragraf 1 | Conclusion: "which is consistent with severe embedding anisotropy, although this cause was not tested directly". Abstract: "are consistent with". |
| A2 | P3 | Abstract | 342 kata, lebih panjang dari batas umum abstrak IEEE (150–250 kata), dan akan bertambah karena A1. | Hitungan kata dari `final_report.tex` | Pindahkan detail N01 (median episode), B2 (CI), dan Grad-CAM ke badan laporan. |

## D. Umum

| # | Prioritas | Lokasi | Masalah | Bukti | Usulan | Pemilik |
|---|---|---|---|---|---|---|
| G1 | **P1** | `\bibliography{references}`, `\graphicspath{{figures/}}` | `references.bib` dan `figures/` (`unseen_auroc_ci_en.pdf`, `gradcam_pneumonia_crop.png`) tidak pernah ada di git. Dari repo saja, ke-18 kunci sitasi tidak terselesaikan dan kedua gambar hilang. `final_report.pdf` di repo masih versi 10 Des. | `git log --all -- '*.bib' 'figures/*'` kosong; pencarian file | Commit `references.bib` dan `figures/`, lalu kompilasi ulang PDF. Setelah `.bib` ada, cek 18 kunci di bawah. | Ferri (kompilasi) |

Semua `\ref` di `final_report.tex` punya `\label`. Kunci yang harus ada di `references.bib`: ethayarajh2019, gu2021,
hayat2021, he2016, huang2017, lampert2009, ma2023, mahapatra2025, marikkar2023, montalvo2026, pellegrini2023,
ridnik2021, selvaraju2017, soysal2023, tiu2022, wang2017, xiao2023, zhang2023.

**Jumlah parameter hasil instansiasi** (backbone DenseNet-121 = 6.953.856):

| Model | Total | Di luar backbone | Di laporan | Status |
|---|---|---|---|---|
| E02 cosine | 7.872.641 | 918.785 | 7.9M | cocok |
| F1 bilinear | 7.413.121 | 459.265 | 7.4M | cocok |
| F2 MLP | 7.675.777 | 721.921 | 7.7M | cocok |
| F3 `separate` (yang dipakai) | 7.938.689 | 984.833 | 7.7M | **salah, M2** |
| F3 `shared` (tidak dipakai) | 7.676.289 | 722.433 | — | — |

**Di luar cakupan, perlu diselaraskan oleh Fathur (Bab 4):** *Reliability and lower-bound scope* masih menulis
"training-seed variance is unmeasured", yang bertentangan dengan desain 3 seed di Bab 3.

## E. Hitungan baseline tanpa teks (dasar D3)

Skor untuk keempat kelas unseen = satu skor per citra dari 10 probabilitas seen I01, lalu dihitung rata-rata AUROC unseen
pada 25.596 citra test. Hitungan ini eksploratif, dibuat reviewer saat review, dan belum ada skripnya di repo.

| Agregasi | s42 | s43 | s44 |
|---|---|---|---|
| Rata-rata probabilitas | 0,555 [0,545–0,564] | 0,562 [0,552–0,574] | 0,545 [0,535–0,556] |
| Maksimum probabilitas | 0,544 | 0,553 | 0,537 |
| Rata-rata z-score per kelas | 0,562 | 0,568 | 0,546 |

Kurung siku = CI 95% bootstrap citra, 300 resample. Selisih berpasangan E02 s42 terhadap rata-rata probabilitas:
+0,067 [0,057–0,077], +0,059 [0,050–0,070], +0,076 [0,066–0,087]. Verifikasi fungsi AUROC: U E02 s42 = 0,6212, sama
dengan `summary.csv`.

## F. Status 5 feedback dosen di laporan

| # | Feedback | Sudah ada | Yang masih kurang |
|---|---|---|---|
| 1 | Teknik fusion selain cosine dan penjelasannya | Persamaan F1–F3, tabel perbandingan, implementasi, F2 3 seed | Interpretasi di Bab 6 (D2), Abstract dan Conclusion (A1, C1), diagram (M7), parameter F3 (M2), run F1 dan F3 s42/s43 |
| 2 | Baseline foto saja | I01 dijelaskan di Bab 3, 3 seed selesai | Interpretasi trade-off dengan E02 (D2), Abstract dan Conclusion |
| 3 | Pembanding paper tambahan | Dijelaskan di Bab 3; P01 dan P02 sudah punya hasil di `summary.csv` | Interpretasi di Bab 6 dan Conclusion (D2, C1) |
| 4 | Mekanisme pembuatan teks di Bab 3 | Diagram pipeline, tabel contoh Fibrosis, sumber T2, prompt, statistik kurasi | Waktu pembekuan T3 (M1) dan isi 4 aturan (M3) |
| 5 | Minimal 3 seed | Desain di Bab 3; E04, E06, F2, I01 lengkap | Bab 6 dan Conclusion masih menulis satu seed (D1, C1), pembahasan varians (D2), run E02 s43/s44 |

## G. Yang sudah dicek dan cocok

- **Fusion:** dimensi proyeksi, rank 256, skala $1/\sqrt{r}$, input MLP 1024, 4 head, $d=256$, dropout 0,2, $\tau=0,07$,
  dan bias $b$ sesuai `common/model.py`. F2 memang tidak memakai $\tau$.
- **Training dan loss:** AdamW, lr, weight decay, batch 64, 10 epoch, patience, augmentasi, dan rumus ASL sesuai kode. Loss
  hanya memakai 10 kolom seen.
- **Teks:** sumber T2 5/5/3/1, T3 70 → 63 kalimat (7 dibuang, 9 diedit) per penyakit, porsi unseen 3/7 dan 7/9, dan isi
  tabel contoh Fibrosis cocok dengan `texts/`.
- **N01:** pool 4.283 citra, 20 episode, Adam lr 0,005, 100 langkah, 50% support + 64 negatif dari 2.000, $\lambda=0,5$.
- **Discussion, Abstract, Conclusion:** S/U/H dan CI E02, B2, E08, E09, ZSL-only U, selisih berpasangan, Spearman
  0,437/0,219/0,246, Grad-CAM 0,27/0,35 dan 0,76/0,85, serta persentase celah few-shot 75%/67% cocok dengan `results/`.

## H. Tindak lanjut

1. Ferri: M1, M2, G1 (P1), lalu M3–M6.
2. Fayyazi: D1, D2, A1, C1 (P1), lalu D4–D7, C2, C3. Isi `[...]` setelah Fathur dan Ferri menyelesaikan run.
3. Tim: putuskan apakah baseline tanpa teks (D3, bagian E) masuk laporan. Jika ya, skripnya harus di-commit dulu.

## I. Status penerapan (23 Des 2026, oleh Fathur)

Temuan di bawah sudah diterapkan ke `final_report.tex`. Pemilik bagian tetap perlu membaca ulang.

| Temuan | Status |
|---|---|
| M1–M6, M8–M10 | Diterapkan. M7 hanya caption; panel diagram F1–F3 belum dibuat. |
| D1, D2, D4–D8 | Diterapkan. Bab 6 kini membahas fusion, image-only, VLP, dan varians seed dengan angka 3 seed. |
| D3 | Diterapkan sebagai analisis eksploratif: `scripts/textfree_baseline.py` → `results/A10_textfree/`. Tim boleh mencabutnya; bagian terkait: Section IV, `sec:textfree`, Bab 6, Abstract, Conclusion. |
| A1, A2, C1–C3 | Diterapkan. Abstract ±250 kata. |
| G1 | Selesai 24 Des: `references.bib` disusun ulang dari daftar pustaka PDF lama, `figures/` diambil dari PDF lama, dan PDF dikompilasi dengan Tectonic 0.17.0. Kalau Ferri punya berkas aslinya, pakai yang asli. |

Koreksi terhadap bagian E: selisih E02 terhadap baseline tanpa teks sekarang dihitung pada seed yang sama
(+0,067, +0,045, +0,082) dengan 1.000 resample, bukan E02 seed 42 terhadap ketiga seed I01.
