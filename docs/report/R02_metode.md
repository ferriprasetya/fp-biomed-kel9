# R02 — Bab 3 Metode (draft)

Penulis: Ferri · draft 9 Des 2026 · status: **draft, belum direview (R05)**

Sumber: `docs/plan/02_text_semantics.md`, `03_model_training.md` (§7–§8, alasan nilai §8.4), `09_n01_metode_selain_zsl.md`
(§4–§5, keputusan implementasi §10), `texts/T3/README.md`, `texts/T2/sources.csv`, kode `common/` dan
`scripts/fewshot.py`, log training `results/<run_id>/log.txt`, `results/text_similarity/`. Sitasi `[n]` = nomor di
`docs/plan/08_decisions_refs.md` §17. Data, split, metrik, dan uji statistik ada di Bab 4 (R03); bab ini hanya
menjelaskan model, sisi teks, training, dan setting few-shot.

---

## 3. Metode

### 3.1 Formulasi masalah

Setiap citra rontgen dada $x$ memiliki vektor label biner $y \in \{0,1\}^{14}$ untuk 14 penyakit ChestX-ray14 [3]
(citra No Finding = vektor nol). Himpunan penyakit dibagi menjadi 10 penyakit **seen** $\mathcal{S}$ dan 4 penyakit
**unseen** $\mathcal{U}$ = {Pneumonia, Edema, Emphysema, Fibrosis}, mengikuti Hayat dkk. [2]. Selama training dan
pemilihan model, hanya label $\mathcal{S}$ yang tersedia; citra yang memiliki label unseen dibuang (inductive ZSL,
§4.3). Saat test, model harus memberi skor untuk **ke-14** penyakit sekaligus (generalized ZSL, GZSL), sehingga
penyakit unseen bersaing dengan penyakit seen pada citra yang sama.

Satu-satunya informasi tentang penyakit unseen adalah **teks kelas**: setiap penyakit $c$ diwakili embedding teks
$t_c \in \mathbb{R}^{768}$. Pertanyaan utama proyek adalah sumber teks mana yang paling membantu transfer dari seen
ke unseen (RQ1), dengan loss (RQ2) dan backbone (RQ3) sebagai faktor tambahan. Setting few-shot (k ≥ 1 citra unseen,
RQ5) dijelaskan terpisah di §3.7 dan tidak termasuk ZSL.

### 3.2 Representasi semantik kelas (sisi teks)

#### 3.2.1 Tiga sumber teks

**Tabel 3.1.** Sumber teks kelas. Contoh = Effusion.

| Kode | Isi per penyakit | Jumlah kalimat | Contoh |
|---|---|---|---|
| T1 | Nama label dalam istilah klinis | 1 frasa | "pleural effusion" |
| T2 | Definisi dari ontologi klinis | 1–2 kalimat | scope note MeSH *Pleural Effusion* (D010996) |
| T3 | Temuan radiologis yang terlihat di rontgen frontal, dibangkitkan LLM lalu divalidasi | 3–5 kalimat (total 63) | "Blunting of the costophrenic angle." |

**T1** memakai nama label yang dinormalisasi ke istilah klinis (mis. `Infiltration` → "pulmonary infiltrate",
`Hernia` → "hiatal hernia"; daftar lengkap di Lampiran). **T2** diambil verbatim dari ontologi dengan urutan
prioritas Disease Ontology (DO) → RadLex → MeSH; RadLex tidak dapat diakses lewat OLS sehingga NCIt dan HPO dipakai
sebagai cadangan. Hasil akhirnya: DO 5 penyakit (termasuk keempat penyakit unseen), MeSH 5, NCIt 3, HPO 1. Sumber,
ID istilah, dan tanggal pengambilan tiap penyakit dicatat di `texts/T2/sources.csv`.

**T3** dibangkitkan dengan Claude Opus 5.5 (`claude-opus-5-5`, 22 Nov 2026), satu panggilan per penyakit, tanpa
citra, dengan prompt berikut (pendekatan mengikuti Xplainer [6]):

```
You are a board-certified radiologist.
List 5 radiographic findings that are directly VISIBLE on a frontal (PA/AP)
chest X-ray and indicate {DISEASE}.
Rules:
- One short sentence per finding.
- Describe only what is visible on the image (shape, location, density, borders).
- Do not mention symptoms, causes, treatment, or other imaging modalities.
- Do not mention the disease name in the sentences.
```

Larangan menyebut nama penyakit dipakai agar kontribusi deskripsi terpisah dari T1. Keempat belas jawaban diambil
sekali jalan tanpa generate ulang.

#### 3.2.2 Validasi T3

Setiap kalimat dicek terhadap T2, Tabel 7 Xplainer [6], dan referensi radiologi umum dengan aturan yang sama
untuk seen dan unseen: kalimat dipertahankan jika temuannya terlihat di rontgen frontal dan didukung sumber; dibuang
jika tidak didukung, sulit terlihat di rontgen biasa, atau berlaku untuk hampir semua opasitas; perbaikan tidak
boleh menambah temuan baru. Dari 70 kalimat mentah, **7 dibuang** dan **9 diperbaiki** sehingga tersisa **63**
(Tabel 3.2). Versi mentah (`raw.json`) dan tervalidasi (`validated.json`) keduanya disimpan. Validasi dilakukan
penulis dengan bantuan LLM yang sama, **tanpa radiolog**, dan teks dibekukan sebelum ada run T3.

**Tabel 3.2.** Perubahan validasi T3 (hanya penyakit yang berubah; sisanya 5 kalimat utuh).

| Penyakit | Dibuang | Diperbaiki | Final | Alasan utama |
|---|---|---|---|---|
| Cardiomegaly | 1 | 0 | 4 | kalimat kabur, mengulang |
| Infiltration | 2 | 0 | 3 | khas Consolidation; silhouette sign terlalu umum |
| Mass | 0 | 1 | 5 | hapus negasi |
| Nodule | 1 | 0 | 4 | terlalu umum |
| Pneumonia (unseen) | 1 | 4 | 4 | silhouette sign terlalu umum; format |
| Emphysema (unseen) | 0 | 3 | 5 | kriteria dan bahasa |
| Fibrosis (unseen) | 2 | 0 | 3 | honeycombing dan traction bronchiectasis terutama terlihat di CT |
| Pleural Thickening | 0 | 1 | 5 | hapus negasi |
| **Total** | **7** | **9** | **63** | |

#### 3.2.3 Encoding teks

Teks di-encode dengan PubMedBERT [10] (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`), encoder
BERT yang dilatih dari awal pada PubMed. Untuk setiap kalimat $s$, embedding kalimat adalah **mean pooling** hidden
state lapisan terakhir atas token non-padding (bukan `[CLS]`, karena `[CLS]` tanpa fine-tuning belum tentu
mewakili kalimat), lalu dinormalisasi L2. Untuk T2/T3 yang berisi beberapa kalimat, embedding penyakit adalah rata-rata
embedding kalimatnya yang dinormalisasi ulang:

$$t_c = \frac{\bar e_c}{\lVert \bar e_c \rVert}, \qquad \bar e_c = \frac{1}{|S_c|}\sum_{s \in S_c} \frac{e(s)}{\lVert e(s) \rVert}.$$

Hasilnya matriks $T \in \mathbb{R}^{14 \times 768}$ per sumber teks, dengan urutan label tetap. Encoder dan $T$
**dibekukan**: tidak ada parameter teks yang dilatih, sehingga ketiga sumber teks dibandingkan dengan encoder yang
sama dan 14 vektor kelas tidak dapat overfit pada label seen.

Satu sifat embedding ini penting untuk membaca hasil: kemiripan kosinus antarkelas sangat tinggi dan **naik**
seiring teks makin panjang (Tabel 3.3). Pada T3, setiap penyakit unseen memiliki tetangga seen dengan kosinus
≥ 0,994. Konsekuensinya dibahas di Bab 6; centering embedding sebagai mitigasi sempat direncanakan (E01c) tetapi
dibatalkan (§16 v1.6).

**Tabel 3.3.** Kosinus antarkelas (pasangan off-diagonal, 14 × 13) per sumber teks (`results/text_similarity/`).

| Teks | Min | Mean | Max | Tetangga seen terdekat tiap unseen (Pneumonia / Edema / Emphysema / Fibrosis) |
|---|---|---|---|---|
| T1 | 0,896 | 0,946 | 0,981 | Pneumothorax / Infiltration / Infiltration / Mass |
| T2 | 0,966 | 0,982 | 0,993 | Atelectasis (keempatnya) |
| T3 | 0,976 | 0,993 | 0,998 | Consolidation / Consolidation / Effusion / Consolidation |

### 3.3 Arsitektur model ZSL

```
SISI TEKS (offline, sekali):  T1/T2/T3 ──► PubMedBERT (beku, mean pooling, L2) ──► T ∈ R^{14×768}
                                                                                       │
citra 224×224 ──► DenseNet-121 (ImageNet) ──► f ∈ R^{1024}                             │
                        ──► MLP 1024→512→768 (ReLU, dropout 0,2) ──► v (L2) ──► logit_c = cos(v, t_c)/τ + b
                                                         training: c ∈ seen (10) │ inferensi: semua 14
```

**Backbone.** DenseNet-121 [8] pretrained ImageNet dengan lapisan klasifikasi dibuang menghasilkan fitur global
$f \in \mathbb{R}^{1024}$ (setelah global average pooling). DenseNet-121 dipilih karena menjadi standar pada
ChestX-ray14 dan dipakai Hayat dkk. [2]; backbone di-fine-tune end-to-end. ResNet50 ($f \in \mathbb{R}^{2048}$)
hanya dipakai sebagai pembanding (E07, RQ3).

**Proyeksi.** MLP dua lapis $g$: Linear(1024 → 512) → ReLU → Dropout(0,2) → Linear(512 → 768), lalu normalisasi L2,
$v = g(f)/\lVert g(f) \rVert$. Dimensi keluaran 768 sama dengan PubMedBERT sehingga teks dapat tetap beku tanpa proyeksi
sisi teks.

**Skor.** Untuk setiap penyakit $c$,

$$z_c = \frac{\cos(v, t_c)}{\tau} + b, \qquad p_c = \sigma(z_c),$$

dengan temperatur tetap $\tau = 0{,}07$ dan bias skalar $b$ yang dipelajari (inisialisasi 0). Karena $|\cos| \le 1$,
tanpa $\tau$ logit hanya berada di $[-1, 1]$ dan sigmoid nyaris datar; dengan $\tau = 0{,}07$ rentangnya $\pm 14{,}3$.
Tanpa $b$, kosinus 0 terkunci di probabilitas 0,5, padahal mayoritas label negatif. Berbeda dengan CLIP, $\tau$ tidak
dipelajari dan skor memakai sigmoid per label (multi-label), bukan softmax antar kelas.

**Mengapa zero-shot mungkin.** Model tidak memiliki neuron keluaran per penyakit; setiap penyakit hanya diwakili
$t_c$. Training menarik $v$ mendekati $t_c$ untuk penyakit seen yang positif dan menjauhkannya dari yang negatif.
Saat inferensi, skor penyakit unseen dihitung dengan rumus yang sama memakai $t_c$ unseen yang sudah ada di $T$
sejak awal tetapi tidak pernah menerima sinyal loss (§3.4). Transfer ke unseen hanya mungkin sejauh geometri ruang
teks mencerminkan hubungan visual antarpenyakit.

Jumlah parameter terlatih: DenseNet-121 ±6,95 juta + proyeksi ±0,92 juta + $b$; ResNet50 ±23,5 juta + proyeksi
±1,44 juta.

### 3.4 Fungsi loss

Loss dihitung **hanya pada 10 kolom seen**; kolom unseen tidak memengaruhi loss maupun gradien (diuji di
`common/losses.py`: mengubah logit/label unseen tidak mengubah loss dan gradien kolom unseen = 0).

**BCE.** Rata-rata binary cross-entropy atas $N$ citra dan 10 penyakit seen:

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{10N}\sum_{i}\sum_{c \in \mathcal{S}} \big[y_{ic}\log p_{ic} + (1-y_{ic})\log(1-p_{ic})\big].$$

**Asymmetric Loss (ASL)** [7]. Pada ChestX-ray14, sebagian besar pasangan citra–label adalah negatif (61,5% citra
train adalah No Finding). ASL menurunkan bobot negatif yang mudah melalui fokus asimetris dan probability shifting:

$$\mathcal{L}_{\text{ASL}} = -\frac{1}{10N}\sum_{i}\sum_{c \in \mathcal{S}} \big[y_{ic}(1-p_{ic})^{\gamma_+}\log p_{ic} + (1-y_{ic})\,p_{m,ic}^{\gamma_-}\log(1-p_{m,ic})\big], \quad p_m = \max(p - m, 0),$$

dengan $\gamma_+ = 0$, $\gamma_- = 4$, $m = 0{,}05$ (setting default Ridnik dkk. untuk MS-COCO, tidak dituning ulang).
Dengan $\gamma_+ = \gamma_- = m = 0$, ASL identik dengan BCE (diuji di kode). Pada E08 (supervised), loss dihitung atas
ke-14 kolom.

### 3.5 Training dan pemilihan model

**Tabel 3.4.** Hiperparameter, sama untuk semua run E01–E08 (`configs/base.yaml`; alasan tiap nilai di
`03_model_training.md` §8.4).

| Parameter | Nilai |
|---|---|
| Optimizer | AdamW, lr 1e-4 (backbone dan proyeksi), weight decay 1e-4 |
| Batch size | 64 |
| Epoch maksimum | 10 |
| Early stopping | patience 2 pada val mAUROC seen |
| Scheduler | ReduceLROnPlateau (mode max, faktor 0,1, patience 1) pada val mAUROC seen |
| Presisi | mixed precision (AMP) |
| Seed | 42 |
| Resolusi | 224 × 224, normalisasi ImageNet |
| Augmentasi training | rotasi ±10°, brightness/contrast 0,1, tanpa flip |
| $\tau$, dropout | 0,07, 0,2 |

Nilai ini **tidak dituning** dan sengaja dibuat identik untuk E01–E06, sehingga perbedaan antar-run hanya berasal dari
sumber teks dan loss; konsekuensinya nilai tidak diklaim optimal. Setiap akhir epoch, model dievaluasi pada validation
dan checkpoint dengan **val mAUROC seen** tertinggi disimpan. Setelah training berhenti, checkpoint terbaik
dievaluasi **sekali** pada test. Label unseen tidak dipakai untuk early stopping, pemilihan checkpoint, pemilihan
config, maupun threshold (detail protokol §4.4).

**Dinamika training aktual.** Tabel 3.5 dirangkum dari `log.txt` tiap run. Semua run berhenti oleh early stopping
sebelum atau tepat pada epoch 10, dengan epoch terbaik 4–8. Learning rate baru turun ke 1e-5 pada epoch terakhir
setiap run, yaitu epoch yang sama dengan berhentinya training: dengan `lr_patience` 1 dan `patience` 2, penurunan
lr dan early stopping terpicu oleh epoch buruk kedua yang sama. Akibatnya **scheduler tidak pernah berpengaruh** pada
checkpoint yang dipilih, sehingga secara efektif semua run dilatih dengan lr konstan 1e-4. Hal ini berlaku seragam di
semua run sehingga tidak memengaruhi perbandingan, tetapi dicatat sebagai keterbatasan.

**Tabel 3.5.** Ringkasan training per run (Kaggle, GPU T4).

| Run | Backbone · teks · loss | Epoch dijalankan | Epoch terbaik | val mAUROC_S | Durasi total (menit) |
|---|---|---|---|---|---|
| E01 | DenseNet-121 · T1 · BCE | 6 | 4 | 0,785 | 68 |
| E02 | DenseNet-121 · T1 · ASL | 10 | 8 | 0,833 | 86 |
| E03 | DenseNet-121 · T2 · BCE | 10 | 8 | 0,770 | 98 |
| E04 | DenseNet-121 · T2 · ASL | 9 | 7 | 0,831 | 108 |
| E05 | DenseNet-121 · T3 · BCE | 6 | 4 | 0,748 | 101 |
| E06 | DenseNet-121 · T3 · ASL | 7 | 5 | 0,793 | 94 |
| E07 | ResNet50 · T1 · BCE | 7 | 5 | 0,789 | 69 |
| E08 | DenseNet-121 · supervised · BCE | 6 | 4 | 0,840 | 74 |

Epoch selanjutnya ±5,6–7,1 menit; epoch pertama 21–51 menit karena mencakup pembacaan awal citra dari dataset Kaggle,
sehingga durasi total tidak dibandingkan antar-run. Run ASL cenderung mencapai puncak lebih lambat (epoch 5–8) dari
BCE pada teks yang sama (epoch 4–8) dan dengan val mAUROC_S lebih tinggi pada ketiga sumber teks. E02 dan E03 mencapai
puncak di epoch 8 dari 10, sehingga mungkin belum sepenuhnya konvergen.

**Config terpilih.** Di antara E01–E06 (run yang hanya berbeda teks dan loss), config dengan val mAUROC_S tertinggi
adalah **E02 (T1 + ASL, 0,833)**, tipis di atas E04 (T2 + ASL, 0,831). Karena E02 baru selesai 9 Des, analisis yang
membutuhkan checkpoint terpilih dan dijalankan lebih awal (N01, Grad-CAM A06) memakai E04, config terpilih pada
saat itu (§3.7).

### 3.6 Model pembanding dalam kerangka yang sama

- **ResNet50 (E07).** Arsitektur ZSL yang sama dengan backbone ResNet50 (T1, BCE), untuk RQ3.
- **Upper bound supervised (E08).** DenseNet-121 dengan linear head 14 keluaran + sigmoid, dilatih dengan ke-14
  label pada `train_full`/`val_full` tanpa filter unseen, BCE atas 14 kolom. Model ini melihat penyakit unseen dan
  hanya berfungsi sebagai batas atas.
- **Baseline acak (E09).** Skor uniform acak (seed 42) untuk 14 label, sebagai batas bawah.
- **Hayat dkk. (B1/B2)** memakai kode resmi mereka (embedding BioBERT nama label, ranking loss) dan dijelaskan
  bersama protokolnya di §4.7.

### 3.7 Setting few-shot (N01, bukan ZSL)

Untuk RQ5 ("berapa nilai sedikit citra berlabel dibanding teks?"), kami mengadaptasi generalized few-shot learning
MetaChest [13] ke model kami. N01 **bukan ZSL**: setiap penyakit unseen diberi k citra positif berlabel. Agar tetap
sebanding dan tidak membocorkan data, aturan berikut dijaga (§16 v1.7):

- Backbone dan proyeksi diambil dari checkpoint E04 (config terpilih saat N01 dijalankan) dan **dibekukan**; tidak ada
  training ulang atau pemilihan ulang model. Skor seen (dan mAUROC_S) identik dengan run asal.
- **Support set**: k ∈ {1, 5, 10, 20, 50} citra positif per penyakit unseen, diambil tanpa pengembalian **hanya** dari
  4.283 citra train yang dibuang filter unseen (pasien train saja; Pneumonia 794, Edema 1.277, Emphysema 1.279,
  Fibrosis 1.125). Citra support multi-label tidak difilter.
- **20 episode** per k (seed 42 + i); support yang sama dipakai ketiga varian sehingga perbandingan berpasangan per
  episode. Dilaporkan mean dan rentang persentil 2,5–97,5 antar episode; angka tunggal = episode dengan mAUROC_U
  median pada **k = 10**, yang juga di-bootstrap.
- Test dan validation tidak dipakai untuk memilih k, $\lambda$, atau hiperparameter head.

Ketiga varian hanya berbeda dalam cara membentuk skor penyakit unseen dari embedding $v$ (768, L2) citra:

**N01a — prototipe (ProtoNet-ML).** Prototipe $\mu_c$ = rata-rata $v$ dari k citra support penyakit $c$, dinormalisasi
L2, lalu menggantikan $t_c$ unseen: $p_c = \sigma(\cos(v, \mu_c)/\tau + b)$ dengan $\tau$ dan $b$ dari E04, sehingga
skala skor sama dengan skor seen. MetaChest memakai jarak Euclidean; kami memakai kosinus agar konsisten dengan model
ZSL.

**N01b — head linear (BatchBased).** Head linear baru 768 → 4 dilatih di atas $v$ beku: Adam, lr 0,005, 100 langkah;
setiap langkah memakai 50% citra support acak (dengan label unseen aslinya) ditambah 64 negatif acak dari pool 2.000
citra train (seed 42), loss ASL ($\gamma_+ = 0$, $\gamma_- = 4$, $m = 0{,}05$) pada 4 kolom unseen. Negatif diperlukan
agar head tidak hanya belajar "semua positif"; ASL dipakai karena positif jauh lebih sedikit dari negatif.

**N01c — fusi teks + prototipe.** Kontribusi metodologis kami di atas MetaChest, yang menyebut model multi-modal (citra + informasi teks klinis)
sebagai future work. Bobot kelas unseen menggabungkan embedding teks dan prototipe citra:

$$w_c = \frac{\lambda\, t_c + (1-\lambda)\,\mu_c}{\lVert \lambda\, t_c + (1-\lambda)\,\mu_c \rVert}, \qquad p_c = \sigma(\cos(v, w_c)/\tau + b),$$

dengan $\lambda = 0{,}5$ **dikunci sebelum run** dan $t_c$ dari T2 (teks run asal E04). $\lambda = 1$ sama dengan ZSL
(E04) dan $\lambda = 0$ sama dengan N01a, sehingga N01c menghubungkan kedua setting. Sweep
$\lambda \in \{0; 0{,}25; 0{,}5; 0{,}75; 1\}$ hanya dilaporkan sebagai analisis, tidak dipakai memilih.

Seluruh N01 tidak membutuhkan training backbone: embedding $v$ diekstrak sekali untuk test, val, pool support, dan
pool negatif, kemudian ketiga varian dihitung dalam ±25 menit di T4. Ablasi backbone ImageNet tanpa training CXR
(rencana I1) tidak dijalankan karena keterbatasan waktu.

### 3.8 Matriks eksperimen

**Tabel 3.6.** Run yang dilaporkan. Run dalam satu kelompok hanya berbeda pada kolom yang dicetak tebal.

| Run | Setting | Backbone | Teks | Loss / metode unseen | Pertanyaan |
|---|---|---|---|---|---|
| E01 / E03 / E05 | ZSL | DenseNet-121 | **T1 / T2 / T3** | BCE | RQ1 |
| E02 / E04 / E06 | ZSL | DenseNet-121 | **T1 / T2 / T3** | ASL | RQ1, RQ2 (vs E01/E03/E05) |
| E07 | ZSL | **ResNet50** | T1 | BCE | RQ3 (vs E01) |
| E08 | supervised (upper bound) | DenseNet-121 | — | BCE, 14 label | batas atas |
| E09 | acak (lower bound) | — | — | skor uniform | batas bawah |
| B1a / B1b / B2 | ZSL (kode Hayat dkk. [2]) | DenseNet-121 | BioBERT nama label | ranking loss | pembanding literatur (§4.7) |
| N01a / N01b / N01c | few-shot, k ∈ {1, 5, 10, 20, 50} | DenseNet-121 (E04, beku) | T2 | **prototipe / head linear / fusi** | RQ5 |

Semua run ZSL memakai seed 42 tunggal; variasi seed (E10–E11), E12, dan encoder CXR-BERT (E13) dibatalkan (§16 v1.6)
dan masuk keterbatasan.

### 3.9 Implementasi dan reproduksibilitas

Kode ditulis dalam PyTorch dan torchvision (bobot ImageNet `DEFAULT`) serta Hugging Face `transformers` untuk
PubMedBERT. Semua run dijalankan di Kaggle (GPU NVIDIA T4) dari satu repositori: `common/` (dataset, model, loss,
training, evaluasi; dibekukan setelah hari pertama, setiap perubahan diumumkan dan dicatat), `scripts/` (baseline acak,
few-shot, Grad-CAM, analisis), dan `configs/` (satu file YAML per run yang hanya menimpa `base.yaml`). Urutan 14 label
diimpor dari satu modul (`common/labels.py`) di seluruh kode. Setiap run menyimpan config, metrik, skor val/test,
log, dan tautan checkpoint di `results/<run_id>/`; teks T1/T2/T3, prompt, dan embedding disimpan di `texts/` dan
`embeddings/`.

---

## Lampiran A. Teks kelas

Disalin otomatis dari `texts/T1/labels.json`, `texts/T2/definitions.json` + `sources.csv`, dan `texts/T3/validated.json` (versi yang di-encode). Urutan mengikuti `common/labels.py`.

**Tabel A.1.** T1 (nama label) dan sumber T2.

| Label | T1 | Sumber T2 | ID istilah |
|---|---|---|---|
| Atelectasis | atelectasis | MeSH — Pulmonary Atelectasis | D001261 |
| Cardiomegaly | cardiomegaly | MeSH — Cardiomegaly | D006332 |
| Effusion | pleural effusion | MeSH — Pleural Effusion | D010996 |
| Infiltration | pulmonary infiltrate | NCIt — Pulmonary Infiltrate | C102531 |
| Mass | lung mass | NCIt — Pulmonary Mass | C35159 |
| Nodule | lung nodule | MeSH — Solitary Pulmonary Nodule | D003074 |
| Pneumonia (unseen) | pneumonia | DO — pneumonia | DOID:552 |
| Pneumothorax | pneumothorax | DO — pneumothorax | DOID:1673 |
| Consolidation | lung consolidation | NCIt — Pulmonary Consolidation | C124059 |
| Edema (unseen) | pulmonary edema | DO — pulmonary edema | DOID:11396 |
| Emphysema (unseen) | pulmonary emphysema | DO — pulmonary emphysema | DOID:9675 |
| Fibrosis (unseen) | pulmonary fibrosis | DO — pulmonary fibrosis | DOID:3770 |
| Pleural Thickening | pleural thickening | HPO — Pleural thickening | HP:0031944 |
| Hernia | hiatal hernia | MeSH — Hernia, Hiatal | D006551 |

**A.2. T2 (definisi ontologi, verbatim).**

- **Atelectasis.** Absence of air in the entire or part of a lung, such as an incompletely inflated neonate lung or a collapsed adult lung. Pulmonary atelectasis can be caused by airway obstruction, lung compression, fibrotic contraction, or other factors.
- **Cardiomegaly.** Enlargement of the HEART, usually indicated by a cardiothoracic ratio above 0.50. Heart enlargement may involve the right, the left, or both HEART VENTRICLES or HEART ATRIA.
- **Effusion.** Presence of fluid in the pleural cavity resulting from excessive transudation or exudation from the pleural surfaces. It is a sign of disease and not a diagnosis in itself.
- **Infiltration.** A finding indicating the presence of an inflammatory or neoplastic cellular infiltrate in the lung parenchyma.
- **Mass.** An abnormal growth in the lung.
- **Nodule.** A single lung lesion that is characterized by a small round mass of tissue, usually less than 1 cm in diameter, and can be detected by chest radiography.
- **Pneumonia (unseen).** A lung disease that involves lung parenchyma or alveolar inflammation and abnormal alveolar filling with fluid (consolidation and exudation). It results from a variety of causes including infection with bacteria, viruses, fungi or parasites, and chemical or physical injury to the lungs.
- **Pneumothorax.** A pleural disease that is characterized as an abnormal collection of air in the pleural space between the lung and the chest wall.
- **Consolidation.** A chest X-ray finding indicating the presence of a radio-opaque area in the lung. The opacification is caused by fluid or solid material within the airways or lung parenchyma.
- **Edema (unseen).** A respiratory failure that is characterized by the accumulation of fluid in the lung tissues causing disturbance of the gas exchange that may lead to respiratory failure.
- **Emphysema (unseen).** A chronic obstructive pulmonary disease that is characterized by permanent enlargement of air spaces distal to the terminal bronchioles and the destruction of the alveolar walls.
- **Fibrosis (unseen).** An interstitial lung disease that is characterized by destruction, scarring, and thickening of the interstitial lung tissues and progressive pulmonary function loss in a restrictive pattern.
- **Pleural Thickening.** An increase in the thickness of the pleura, generally related to scarring of the pleural tissue.
- **Hernia.** STOMACH herniation located at or near the diaphragmatic opening for the ESOPHAGUS, the esophageal hiatus.

**A.3. T3 (deskripsi LLM tervalidasi, 63 kalimat).** Prompt verbatim di §3.2.1; perubahan validasi di Tabel 3.2; keluaran mentah di `texts/T3/raw.json`.

- **Atelectasis**
  1. A wedge-shaped or triangular homogeneous opacity has its apex at the hilum and its base toward the pleural surface.
  2. A minor fissure is displaced from its normal position, appearing as a sharp, bowed or angled border along the opacified lung.
  3. The trachea and mediastinal silhouette are shifted toward the side of the opacity.
  4. The hemidiaphragm on the same side as the opacity is elevated, sometimes with a small triangular peak along its dome.
  5. Linear, band-like opacities with sharp margins lie horizontally or obliquely in the lower lung zones, often parallel to the diaphragm.
- **Cardiomegaly**
  1. The transverse width of the cardiac silhouette exceeds half of the maximal internal thoracic width (cardiothoracic ratio >0.50 on PA view).
  2. The left heart border extends laterally beyond the midclavicular line toward the left lateral chest wall.
  3. The cardiac apex is displaced, pointing downward and laterally toward the left costophrenic angle or lifted above the left hemidiaphragm.
  4. The right heart border bulges convexly into the right lung field, projecting farther than usual from the right margin of the spine.
- **Effusion**
  1. The lateral costophrenic angle is blunted, with loss of its normal sharp, acute contour.
  2. A homogeneous, dense opacity occupies the lower lung zone and obscures the underlying lung markings.
  3. The upper border of the opacity forms a concave, meniscus-shaped curve that rises higher laterally along the chest wall.
  4. The hemidiaphragm silhouette is obscured, with its normal dome-shaped border no longer visible.
  5. The trachea and heart borders are displaced toward the side opposite a large hemithoracic opacity.
- **Infiltration**
  1. Ill-defined, hazy areas of increased density partially obscure the underlying vascular markings.
  2. Patchy, fluffy opacities with indistinct borders are scattered within one or both lung fields.
  3. Branching, tubular lucencies are visible within an area of increased lung density.
- **Mass**
  1. A rounded or oval opacity larger than 3 cm in diameter is projected over the lung field.
  2. The opacity has spiculated, lobulated, or irregular margins that stand out against the surrounding aerated lung.
  3. The lesion shows homogeneous soft-tissue density that obscures the underlying vascular markings.
  4. A focal, asymmetric, convex bulge enlarges one hilum and increases its density compared with the opposite side.
  5. A thick-walled lucency with an irregular, nodular inner margin lies within the focal opacity, with or without an air-fluid level.
- **Nodule**
  1. A single rounded opacity measuring 3 cm or less in diameter is visible within the lung field.
  2. The opacity has a discrete margin that may be smooth, lobulated, or spiculated.
  3. The opacity is surrounded by lucent, aerated lung on all sides, separate from the hilum, mediastinum, and pleura.
  4. A dense white focus of central, laminated, popcorn-like, or diffuse calcification is visible within the small round opacity.
- **Pneumonia (unseen)**
  1. A homogeneous white opacity with ill-defined borders fills part or all of a lobe and may end sharply at a fissure.
  2. Dark, branching tubular lucencies run through an area of dense white lung.
  3. Multiple fluffy, poorly marginated white patches are scattered in one or both lungs, often in the lower zones and around the bronchi.
  4. Fine linear markings or hazy, faintly increased density spread through the perihilar or lower lungs, with vessel margins blurred but still partly visible.
- **Pneumothorax**
  1. A thin, sharply defined white visceral pleural line runs roughly parallel to the inner chest wall, convex toward it.
  2. No lung markings are visible in the space between the white line and the inner rib margins.
  3. A uniformly hyperlucent (black) zone occupies the lung periphery, most often crescent-shaped at the apex on an upright view.
  4. The costophrenic sulcus is abnormally deep and lucent, extending inferiorly along the lateral chest wall on a supine view.
  5. The lung is reduced in size and displaced toward the hilum, with its outer edge separated from the chest wall by a lucent gap.
- **Consolidation**
  1. A homogeneous or patchy white opacity obscures the underlying vascular markings within the affected lung zone.
  2. Branching, dark, tubular air-filled bronchi stand out against the surrounding white lung (air bronchograms).
  3. The opacity has ill-defined, fluffy margins where it fades into adjacent aerated lung.
  4. The opacity has a sharp, straight border where it abuts a fissure, such as the minor fissure, in a segmental or lobar distribution.
  5. The normal heart border or hemidiaphragm contour is lost where the opacity lies directly against it (silhouette sign).
- **Edema (unseen)**
  1. Bilateral, symmetric perihilar airspace opacities form a "bat-wing" pattern with relative sparing of the lung periphery.
  2. Thin, short (1–2 cm) horizontal linear opacities extend perpendicular to the pleural surface at the lateral lung bases (Kerley B lines).
  3. The hila appear enlarged and hazy, with indistinct, blurred vascular margins.
  4. Upper-zone vessels are distended, with a diameter equal to or greater than that of the lower-zone vessels (cephalization).
  5. Bronchi seen end-on near the hila show thickened, ill-defined ring-shaped walls (peribronchial cuffing).
- **Emphysema (unseen)**
  1. More than six anterior ribs are visible above the diaphragm.
  2. The hemidiaphragms are flattened, with loss of their normal dome contour.
  3. The lungs show abnormally increased lucency, with sparse, thinned, and rapidly tapering peripheral vascular markings.
  4. Focal rounded lucent areas without internal lung markings are present, bordered by thin, smooth, hairline walls.
  5. The cardiac silhouette is narrow, elongated, and vertically oriented in the midline, with lucent lung visible beneath its inferior border.
- **Fibrosis (unseen)**
  1. Fine-to-coarse reticular opacities form an irregular net-like pattern of intersecting lines, predominantly in the peripheral and basal zones of both lungs.
  2. Both lungs appear reduced in volume, with elevated hemidiaphragms and crowded lower-zone markings.
  3. The heart borders and hemidiaphragm contours appear shaggy and ill-defined where they abut adjacent linear opacities.
- **Pleural Thickening**
  1. A smooth or irregular band of soft-tissue density runs parallel to the inner margin of the lateral chest wall, separating the lung edge from the ribs.
  2. The costophrenic angle is blunted, with a sharply angulated or straightened contour.
  3. A cap-like soft-tissue opacity lies along the lung apex, with a smooth or undulating lower border.
  4. A focal, plaque-like opacity along the chest wall or hemidiaphragm has a sharp inner margin when seen in profile and an ill-defined, veil-like appearance when seen en face.
  5. A continuous sheet-like opacity extends along at least one quarter of the lateral chest wall, with tapering upper and lower margins.
- **Hernia**
  1. A rounded soft-tissue opacity projects over the cardiac silhouette in the midline or just left of midline, immediately above the diaphragm.
  2. An air-fluid level with a straight horizontal border lies within the retrocardiac opacity on the upright image.
  3. A gas-filled lucency with a thin, smooth, curved wall is seen behind the heart, above the level of the hemidiaphragms.
  4. A smooth, well-defined convex border forms a double contour through or beyond the lower right or left heart border.
  5. The normal gastric air bubble is absent or reduced beneath the left hemidiaphragm.

## Lampiran B. Config per run

Semua run mewarisi `configs/base.yaml` (Tabel 3.4); file config run hanya berisi key yang berbeda.

| Run | File | Key yang menimpa `base.yaml` |
|---|---|---|
| E01 | `configs/fathur/E01_T1_bce_densenet121_s42.yaml` | `text: T1`, `loss: bce` |
| E02 | `configs/fathur/E02_T1_asl_densenet121_s42.yaml` | `text: T1`, `loss: asl` |
| E03 | `configs/fayyazi/E03_T2_bce_densenet121_s42.yaml` | `text: T2`, `loss: bce` |
| E04 | `configs/fayyazi/E04_T2_asl_densenet121_s42.yaml` | `text: T2`, `loss: asl` |
| E05 | `configs/ferri/E05_T3_bce_densenet121_s42.yaml` | `text: T3`, `loss: bce` |
| E06 | `configs/ferri/E06_T3_asl_densenet121_s42.yaml` | `text: T3`, `loss: asl` |
| E07 | `configs/seif/E07_T1_bce_resnet50_s42.yaml` | `backbone: resnet50`, `text: T1`, `loss: bce` |
| E08 | `configs/seif/E08_supervised_bce_densenet121_s42.yaml` | `model: supervised`, `loss: bce`, `train_split: train_full`, `val_split: val_full` |
| E09 | `configs/seif/E09_random_s42.yaml` | `model: random` (dijalankan dengan `scripts/random_baseline.py --seed 42`) |
| N01a/b/c | `configs/ferri/N01{a,b,c}_*.yaml` | `source_run: E04_T2_asl_densenet121_s42`, `text: T2`, `shots: [1, 5, 10, 20, 50]`, `episodes: 20`, `k_main: 10`, `n_neg_pool: 2000`; N01a `fewshot: proto`; N01b `fewshot: linear`, `head_lr: 0.005`, `head_steps: 100`, `head_loss: asl`, `n_neg_step: 64`; N01c `fewshot: fusion`, `lam: 0.5`, `lam_sweep: [0, 0.25, 0.5, 0.75, 1]` |

Perintah: `python -m common.train --config <file>` (E01–E08); `python scripts/fewshot.py --config <N01a> <N01b> <N01c>
--set checkpoint=<best.pt E04>` (N01). Repo: `github.com/ferriprasetya/fp-biomed-kel9` (private).

---

## Catatan untuk tim (hapus sebelum final)

1. **E02 vs E04.** Bab ini menulis config terpilih = E02 dan N01/A06 di E04 dengan alasan kronologis (§3.5, §3.7),
   konsisten dengan R03 §4.3–§4.4. Jika tim memutuskan N01 diulang dengan E02, §3.7 (teks fusi menjadi T1) dan
   Tabel 3.6 perlu diperbarui.
2. **Temuan scheduler** (§3.5) baru dari pembacaan log: lr hanya turun pada epoch saat early stopping di semua run.
   Usul dimasukkan juga ke keterbatasan Bab 6 (R04).
3. **Referensi** hanya memakai paper yang ada di `docs/papers/` (ref 2, 3, 6, 7, 8, 10, 13; semua klaim dicek ke
   review/PDF). ResNet50, CLIP (asal $\tau = 0{,}07$), dan Fleischner glossary (validasi T3) disebut tanpa sitasi
   karena PDF-nya belum ada. Ref [9] di §17 juga belum punya PDF/review; tambahkan PDF jika ingin dikutip.
4. Lampiran A (teks T1/T2/T3) dan B (config) sudah ada di file ini; pindahkan ke bagian Lampiran laporan saat digabung.
