# Learning To Detect Unseen Object Classes by Between-Class Attribute Transfer

| Field | Isi |
|---|---|
| Sitasi | Lampert, C. H., Nickisch, H., & Harmeling, S. (2009). Learning to Detect Unseen Object Classes by Between-Class Attribute Transfer. *2009 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 951–958. https://doi.org/10.1109/CVPR.2009.5206594 |
| File | `docs/papers/pdf/lampert2009_dap-zsl.pdf` |
| Ref §17 | 11 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Latar / fondasi Zero-Shot Learning (ZSL) berbasis transfer atribut antarkelas |

## Ringkasan
Paper memformalkan masalah klasifikasi objek saat kelas training ($Y$) dan kelas test ($Z$) saling terpisah (*disjoint*), yaitu tidak ada satu pun contoh citra training untuk kelas target (kini dikenal sebagai *Zero-Shot Learning*, ZSL) (hlm. 1–2, §1–§2). Untuk menjembatani kelas seen dan unseen, penulis mengusulkan *attribute-based classification* melalui dua metode probabilistik berjenjang: **Direct Attribute Prediction (DAP)** yang memprediksi atribut semantik langsung dari citra lalu menginferensi kelas uji lewat aturan Bayes dan MAP, serta **Indirect Attribute Prediction (IAP)** yang memprediksi posterior kelas training lebih dulu lalu memetakannya ke lapisan atribut sebelum menginferensi kelas uji (hlm. 2–4, §2.1–§2.2). Penulis juga merilis dataset **Animals with Attributes (AwA)** berisi 30.475 citra untuk 50 kelas hewan dengan matriks asosiasi 85 atribut semantik dari studi sains kognitif Osherson/Wilkie dan Kemp dkk. (hlm. 5, §4). Pada split standar 40 kelas train / 10 kelas test AwA, DAP mencapai akurasi multi-kelas 40,5% dan IAP 27,8% (peluang acak 10%), jauh melampaui baseline one-shot/few-shot Mahalanobis (14,3%–18,9%) meski masih di bawah upper bound supervised 50/50 (65,9%) (hlm. 6–7, §5.1).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | Animals with Attributes (AwA): 30.475 citra, 50 kelas hewan (min. 92 citra/kelas); split ZSL standar 40 kelas train (24.295 citra) / 10 kelas test (6.180 citra); juga diuji 5 split 10-kelas berurutan (1–10, 11–20, dst.) (hlm. 5, §4.1–§4.2; hlm. 6, fn. 5) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | 10 kelas hewan disjoint: chimpanzee, giant panda, hippopotamus, humpback whale, leopard, persian cat, pig, raccoon, rat, seal (hlm. 5, §4.2; hlm. 6, Fig. 4–5) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | 6 fitur *hand-crafted* pra-ekstraksi: RGB color histograms (2.688-dim, 3-level spatial pyramid), PHOG (252-dim, 21 sel × 12-dim), serta 2.000-bin BoVW untuk SIFT, rgSIFT, SURF, dan local self-similarity; resolusi citra tidak dilaporkan (hlm. 5, §4.2) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Matriks kelas–atribut $50 \times 85$ dari 10 subjek manusia (Osherson & Wilkie 1991; Kemp dkk. 2006), di-threshold pada rata-rata matriks menjadi vektor atribut biner $a^y \in \{0,1\}^{85}$ (hlm. 3, §2.2; hlm. 5, Fig. 3 & §4) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | DAP: 85 binary non-linear SVM ($\chi^2$-kernel jumlah 6 fitur, $C=10$, Platt scaling di 10% val train) (hlm. 5–6, §5). IAP: $L_2$-regularized multi-class logistic regression (hlm. 6, §5) | BCE / ASL, hanya label seen |
| Pemilihan model | DAP: $C=10$ dari cross-validation pada subset training classes, 90%/10% split training untuk Platt scaling. IAP: $C$ via 5-fold cross-validation pada training classes (inductive, tidak memakai kelas test) (hlm. 5–6, §5) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Multi-class accuracy (DAP) | ZSL, AwA 40 train / 10 test (chance = 10%) | 40.5% | hlm. 6, §5.1 |
| Multi-class accuracy (IAP) | ZSL, AwA 40 train / 10 test (chance = 10%) | 27.8% | hlm. 6, §5.1 |
| Multi-class accuracy (DAP, 5 split lain) | ZSL, kelas 1–10, 11–20, 21–30, 31–40, 41–50 sebagai test | 33.7%, 42.0%, 32.6%, 34.3%, 33.2% | hlm. 6, fn. 5 |
| Multi-class accuracy (IAP, 5 split lain) | ZSL, kelas 1–10, 11–20, 21–30, 31–40, 41–50 sebagai test | 27.6%, 25.4%, 24.9%, 18.6%, 25.6% | hlm. 6, fn. 5 |
| Multi-class accuracy (One-shot / Few-shot Mahalanobis NN) | 1 hingga 10 citra target/kelas | 14.3% (1 citra) – 18.9% (10 citra) | hlm. 6, §5.1 |
| Multi-class accuracy (Supervised upper bound) | Ordinary multi-class, split 50/50 pada 10 kelas test | 65.9% | hlm. 6–7, §5.1 |
| AUC per kelas test (DAP) | ZSL, AwA 10 kelas test | humpback whale 0.99, chimpanzee 0.89, persian cat 0.87, leopard 0.84, hippopotamus 0.77, rat 0.77, raccoon 0.75, seal 0.75, giant panda 0.74, pig 0.70 | hlm. 6, Fig. 5 |
| GZSL (seen + unseen bersama), mAP, F1@k, CI | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **Aturan keputusan MAP (DAP & IAP)**: $f(x) = \arg\max_{l=1,\dots,L} \prod_{m=1}^{M} \frac{p(a_m^{z_l} \mid x)}{p(a_m^{z_l})}$, dengan asumsi prior kelas $p(z)$ seragam dan prior atribut faktorial $p(a_m) = \frac{1}{K}\sum_{k=1}^K a_m^{y_k}$ (catatan kaki 2 menyebut $p(a_m)=\frac{1}{2}$ memberi hasil sebanding) (hlm. 3, Pers. 1–2 & fn. 2). Pada IAP, $p(a_m \mid x) = \sum_{k=1}^K p(a_m \mid y_k) p(y_k \mid x)$ (hlm. 3, Pers. 3).
- **Multi-class accuracy**: rata-rata diagonal dari confusion matrix (mean per-class accuracy) pada 10 kelas test (hlm. 6, §5.1).
- **ROC & AUC per kelas**: dihitung dari posterior $p(z \mid x)$ (Pers. 1) untuk masing-masing 10 kelas test AwA (hlm. 6, Fig. 5).
- **AUC per atribut**: kualitas tiap classifier atribut biner $p(a_m \mid x)$ dievaluasi dengan AUC pada data test; atribut yang nilainya konstan di seluruh 10 kelas test memiliki AUC tak terdefinisi dan ditampilkan bernilai 0 pada grafik (hlm. 6–7, Fig. 6).
- **Threshold**: tidak ada threshold klasifikasi biner; klasifikasi menggunakan $\arg\max$ (single-label multi-class), sedangkan evaluasi deteksi/retrieval menggunakan ranking posterior $p(z \mid x)$ (AUC dan top-5 retrieval) (hlm. 3, 6–7).

## Perbedaan protokol dengan proyek ini
- **Domain & sifat label (single-label citra alami vs multi-label medis)**: AwA adalah klasifikasi *single-label multi-class* pada citra hewan internet (hlm. 5), sedangkan proyek kita adalah klasifikasi *multi-label* pada rontgen dada ChestX-ray14 di mana satu citra dapat memiliki 0 hingga beberapa patologi sekaligus → angka akurasi/AUC **tidak sebanding langsung**.
- **ZSL klasik vs GZSL**: eksperimen paper hanya menguji ruang label disjoint $Z$ (10 kelas unseen saja, hlm. 5–6), meski §2.1 mencatat DAP secara konseptual juga dapat menangani kasus non-disjoint (hlm. 2). Proyek kita mengevaluasi **GZSL** pada seluruh 14 kelas (10 seen + 4 unseen) bersama-sama.
- **Representasi semantik (atribut biner manual vs embedding teks biomedis)**: paper bergantung pada 85 atribut biner per kelas yang dianotasi manual oleh manusia (hlm. 5). Proyek kita mengganti atribut manual dengan embedding teks kontinu 768-dim dari PubMedBERT berdasarkan nama kelas (T1), definisi ontologi (T2), dan deskripsi klinis LLM tervalidasi (T3) — sejajar dengan arah future work yang disarankan paper pada §6 (hlm. 7–8) mengenai pemanfaatan informasi tekstual untuk mengurangi anotasi atribut manual.
- **Fitur visual & arsitektur**: paper memakai 6 fitur *hand-crafted* pra-ekstraksi + SVM/logistic regression terpisah per atribut (hlm. 5–6), sedangkan proyek kita melatih backbone CNN end-to-end (DenseNet-121) dengan proyeksi ke ruang semantik bersama dan cosine similarity.

## Kelemahan / kejanggalan
- **Satu kelas test terlewat di teks §4.2**: teks menyebut "we have selected 10 test classes" tetapi hanya menuliskan 9 nama (*chimpanzee, giant panda, hippopotamus, humpback whale, leopard, pig, racoon, rat, seal*), melewatkan *persian cat* yang muncul di Fig. 4, Fig. 5, dan Fig. 7 (hlm. 5–7).
- **Kesalahan label sumbu-x pada kurva ROC (Fig. 5)**: sumbu horizontal berlabel `"false negative rate"` padahal kurva ROC standar memplot *false positive rate* terhadap *true positive rate* (hlm. 6, Fig. 5).
- **Typo pada catatan kaki 5**: tertulis `"using classes 1–10, 11-20, etc. as test classes and the remaining ones as test classes"` (seharusnya *training classes*) (hlm. 6, fn. 5).
- **Asumsi independensi & determinisme atribut yang kuat**: model mengasumsikan atribut saling independen bersyarat ($p(a|x) = \prod_m p(a_m|x)$), prior atribut faktorial ($p(a) = \prod_m p(a_m)$), serta pemetaan kelas–atribut biner deterministik ($p(a|z) = \llbracket a = a^z \rrbracket$) (hlm. 3, §2.2), yang mengabaikan korelasi antaratribut maupun variasi intra-kelas.
- **Belum ada evaluasi GZSL**: meskipun §2.1 menyinggung keunggulan konseptual DAP dibanding IAP saat kelas training dan test tidak disjoint (karena IAP berpotensi bias ke kelas training), klaim tersebut tidak diuji secara empiris di bagian eksperimen (hlm. 2–3, 6).
- **Ketergantungan pada anotasi atribut manual**: matriks atribut bergantung pada survei psikologi kognitif yang sulit diskalakan ke domain lain tanpa biaya anotasi pakar (diakui sendiri di §6, hlm. 7–8).

## Yang kita pakai atau tiru
- **Landasan konseptual ZSL & motivasi teks semantik**: dirujuk di `docs/plan/08_decisions_refs.md` §17 (Ref. 11) sebagai karya fondasional *Zero-Shot Learning* melalui transfer informasi semantik antarkelas (DAP/IAP) yang memotivasi peralihan dari atribut manual ke representasi teks otomatis (T1/T2/T3) di proyek ini.
- **Prinsip inductive ZSL ketat**: sama seperti pemilihan hyperparameter DAP/IAP di paper yang hanya menggunakan data kelas training (hlm. 5–6), proyek kita memilih model hanya dari validation mAUROC kelas seen tanpa mengakses label unseen (`08_decisions_refs.md` §16).
- **Observasi konseptual bias IAP vs kesetaraan kelas DAP** (hlm. 2–3, §2.1): menjadi latar teoretis mengapa pemetaan visual langsung ke ruang semantik kelas (bukan lewat posterior kelas seen) lebih cocok untuk setting GZSL di mana kelas seen dan unseen diuji bersama.
