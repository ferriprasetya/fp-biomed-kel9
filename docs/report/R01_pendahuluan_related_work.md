# R01 — Kerangka laporan, Pendahuluan, Related Work (draft)

Penulis: Seifeldein Akbar · draft 7 Des 2026, diperbarui 8 Des (ringkasan temuan §1.4 dengan B1 + A06), 9 Des
(config terpilih E02, B2, CI/paired bootstrap A04, Abstrak, Bab 7) · status: **draft lengkap, belum direview (R05)**

Sumber: `docs/plan/00_overview.md`, `08_decisions_refs.md` §16–§17, `09_n01_metode_selain_zsl.md` §7, review di
`docs/papers/`, angka dari `results/A04_bootstrap/`, `docs/report/R03_data_protokol_hasil.md`, dan
`docs/experiments/B2_hayat_s42/result.md`. Nomor sitasi `[n]` = nomor di `08_decisions_refs.md` §17.

---

## Abstrak

Klasifikasi penyakit toraks dari rontgen dada umumnya supervised, sehingga penyakit baru membutuhkan banyak citra
berlabel. Kami mempelajari multi-label generalized zero-shot learning (GZSL) pada ChestX-ray14 dengan 10 penyakit seen
dan 4 penyakit unseen (Pneumonia, Edema, Emphysema, Fibrosis), dengan fokus pada sumber teks kelas: nama label (T1),
definisi ontologi (T2), dan deskripsi temuan radiologis dari LLM yang divalidasi (T3). Fitur citra DenseNet-121
diproyeksikan dan dicocokkan dengan embedding teks PubMedBERT melalui cosine similarity, dilatih dengan BCE atau
Asymmetric Loss (ASL). Protokolnya lebih ketat dari literatur pembanding: split resmi NIH per pasien, pemilihan model
hanya dari mAUROC seen di validation, baseline acak, upper bound supervised, dan bootstrap CI. Config terpilih (T1 +
ASL) mencapai mAUROC seen 0,787, unseen 0,621 [0,612–0,632], dan harmonic mean 0,694 pada test resmi, di atas acak
(unseen 0,487) tetapi jauh di bawah supervised (0,814). Teks klinis yang lebih kaya tidak meningkatkan kinerja unseen
secara konsisten, sedangkan ASL lebih baik dari BCE untuk ketiga sumber teks. Embedding teks antarkelas yang sangat
mirip dan peta Grad-CAM yang hampir identik antarpenyakit unseen (pada E01 dan E04) konsisten dengan dugaan bahwa
model lebih menangkap sinyal kelainan umum daripada identitas penyakit. Reproduksi kode Hayat dkk. pada split dan
pemilihan model kami memberi unseen yang setara (0,621; perbandingan deskriptif).
Dengan 10 citra berlabel per penyakit unseen, head linear few-shot di atas backbone beku menaikkan mAUROC unseen
menjadi sekitar 0,72.

---

## 0. Kerangka laporan

Pembagian penulis mengikuti `07_team_schedule.md` §13.5.

| Bab | Isi | Penulis | Sumber utama |
|---|---|---|---|
| Abstrak | Masalah, metode, hasil utama (S/U/H config terpilih, B2, N01b), kesimpulan | Seif (setelah bab lain selesai) | semua bab |
| 1. Pendahuluan | Latar, masalah, pertanyaan penelitian, kontribusi, struktur laporan | Seif | §1 di bawah |
| 2. Related Work | ZSL dasar, GZSL pada CXR, vision-language CXR, few-shot CXR, model supervised CXR modern | Seif | §2 di bawah |
| 3. Metode | Arsitektur (DenseNet-121 → proyeksi → cosine similarity ke embedding teks), sumber teks T1/T2/T3, PubMedBERT mean pooling, loss BCE/ASL, training; setting few-shot N01a/b/c | Ferri | `02`, `03`, `09_n01` |
| 4. Data dan protokol evaluasi | ChestX-ray14, 10 seen / 4 unseen, split resmi per pasien + 10% val, filter unseen, pemilihan model val mAUROC_S, metrik S/U/H, GZSL@k, bootstrap CI | Fathur | `01`, `04` |
| 5. Hasil | Tabel E01–E09, B1/B2, kurva E09 → ZSL → N01 (k = 1…50) → E08, kinerja per penyakit (A08), bootstrap & paired bootstrap (A04), Grad-CAM (A06) | Fathur (+ Seif untuk Grad-CAM) | `results/`, `docs/experiments/summary.md` |
| 6. Diskusi | Jawaban RQ1–RQ5, kemiripan teks (eks-A07), analisis kesalahan (eks-A05), beda protokol vs literatur, keterbatasan (satu seed, tanpa validasi radiolog untuk T3), future work | Fayyazi | `09_n01` §7, `results/text_similarity/` |
| 7. Kesimpulan | 1 paragraf | Fayyazi / Seif | — |
| Referensi | §17 (17 entri) | semua | `08_decisions_refs.md` §17 |
| Lampiran | Teks T1/T2/T3 + prompt LLM, config per run, link repo | Ferri | `texts/`, `configs/` |

Catatan kerangka:
- RQ5 (few-shot) baru ditambahkan setelah §16 v1.7; Bab 3, 5, 6 perlu memisahkan jelas hasil **ZSL (k = 0)** dan
  **few-shot (k ≥ 1)** supaya aturan inductive ZSL tidak terkesan dilanggar.
- §0 ini, baris status, dan baris "Sumber" di header adalah catatan internal; hapus saat penggabungan laporan.

---

## 1. Pendahuluan

### 1.1 Latar belakang

Rontgen dada (chest X-ray, CXR) adalah salah satu pemeriksaan radiologi yang paling umum, dan klasifikasi
penyakit toraks secara otomatis dari CXR sudah lama menjadi benchmark deep learning medis sejak dirilisnya
ChestX-ray8/ChestX-ray14 [3]. Model supervised yang dilatih pada dataset ini dapat mencapai mean AUROC sekitar
0,82–0,83 pada 14 label [14, 15, 16]. Namun model supervised hanya mengenali kelas yang ada di data latih: menambah
penyakit baru membutuhkan citra berlabel dalam jumlah besar, sedangkan pelabelan citra medis mahal, harus melibatkan
radiolog, dan rentan subjektivitas.

Zero-shot learning (ZSL) menawarkan jalan lain: kelas dikenali melalui deskripsi semantiknya, bukan melalui contoh
citra [11]. Pada setting generalized ZSL (GZSL), model harus mengenali kelas seen dan unseen sekaligus pada saat
uji, yang lebih realistis untuk klinik. Pada CXR, kondisinya multi-label (satu citra dapat memuat beberapa temuan),
sehingga masalahnya menjadi multi-label GZSL [2, 12].

### 1.2 Masalah

Pendekatan ZSL pada ChestX-ray14 sebelumnya memiliki dua kelompok kelemahan.

1. **Protokol.** Soysal dkk. [1] mendefinisikan kelas unseen sebagai kombinasi label (836 kombinasi), sehingga
   setiap penyakit individual tetap muncul di training; split dilakukan acak per citra tanpa pemisahan pasien,
   pemilihan skenario dilakukan pada test set, tidak ada baseline, dan metriknya hanya precision. Hayat dkk. [2]
   sudah memakai unseen di level penyakit (10 seen / 4 unseen), tetapi split-nya acak 70/10/20 tanpa menyebut
   pemisahan pasien, dan menurut paper model dipilih berdasarkan harmonic mean di validation set, yang ikut memakai
   label unseen (kode resminya memilih checkpoint dari AUROC seen; temuan reproduksi B1).
2. **Sumber semantik kelas.** Representasi kelas umumnya hanya nama label (embedding BioBERT dari nama kelas [2,
   12]) atau atribut biner ontologi yang banyak tidak visual [1]. Model vision-language seperti CheXzero [4], KAD [5],
   dan Xplainer [6] memakai teks yang lebih kaya, tetapi dilatih dengan pasangan citra–laporan radiologi
   (MIMIC-CXR), yang tidak tersedia di ChestX-ray14. Belum ada perbandingan terkontrol: **apakah teks klinis yang
   lebih kaya (definisi ontologi, deskripsi temuan dari LLM) membantu dibanding nama label saja, dalam setting
   label-only dengan protokol yang bersih?**

### 1.3 Pertanyaan penelitian

- **RQ1 (utama).** Apakah representasi kelas dari teks klinis — definisi ontologi (T2) dan deskripsi temuan
  radiologis dari LLM yang divalidasi (T3) — menghasilkan kinerja zero-shot lebih baik pada penyakit unseen
  dibanding nama label saja (T1)?
- **RQ2.** Apakah Asymmetric Loss (ASL) [7] lebih baik dari Binary Cross-Entropy (BCE) pada setting ini?
- **RQ3.** Seberapa besar pengaruh backbone (DenseNet-121 [8] vs ResNet50 [9])?
- **RQ4.** Seberapa jauh kinerja zero-shot dari upper bound supervised penuh?
- **RQ5.** Berapa banyak citra berlabel unseen (few-shot, k ≥ 1) yang setara dengan deskripsi teks, dan apakah
  teks masih berguna ketika sedikit citra tersedia? [13]

Hipotesis untuk RQ1–RQ4 (semuanya boleh ditolak; hasil negatif tetap dilaporkan):

- **H1.** AUROC unseen T3 > T1.
- **H2.** AUROC unseen T2 > T1.
- **H3.** ASL ≥ BCE pada AUROC seen dan unseen.
- **H4.** DenseNet-121 ≥ ResNet50.
- **H5.** Model zero-shot terbaik tetap di bawah supervised penuh pada penyakit unseen.

RQ5 bersifat eksploratif dan tidak memiliki hipotesis terarah.

### 1.4 Kontribusi

1. **Perbandingan terkontrol sumber teks kelas** T1/T2/T3 × loss BCE/ASL pada multi-label GZSL ChestX-ray14 dengan
   encoder teks (PubMedBERT [10]), backbone, dan protokol yang sama; seluruh teks dan prompt LLM dipublikasikan di
   repo.
2. **Protokol evaluasi yang lebih ketat** dari literatur pembanding: split resmi NIH per pasien, pemilihan model
   hanya dengan mAUROC seen di validation (tanpa melihat unseen), baseline acak dan upper bound supervised, metrik
   AUROC per penyakit, mean seen/unseen, harmonic mean, GZSL@k, dan bootstrap CI.
3. **Reproduksi baseline Hayat dkk. [2]** dengan protokol paper (B1) dan dengan protokol kami (B2), untuk memisahkan
   efek metode dari efek protokol.
4. **Perluasan ke generalized few-shot learning** [13] dengan backbone ZSL yang dibekukan, termasuk fusi prototipe
   teks + citra, yang menghubungkan setting k = 0 (teks) dan k ≥ 1 (contoh citra).

Kami tidak mengklaim model baru atau state-of-the-art.

Secara ringkas, config terpilih (T1 nama label + ASL, E02, dipilih dari mAUROC seen validation 0,833) mencapai
mAUROC seen 0,787 [0,782–0,792], unseen 0,621 [0,612–0,632], dan harmonic mean 0,694 [0,688–0,701] pada test resmi
per pasien (CI 95% bootstrap). Angka unseen ini jelas di atas baseline acak (ΔU +0,135 [0,120, 0,149]) tetapi jauh di
bawah upper bound supervised (0,814; ΔU −0,193 [−0,204, −0,181]). Sumber teks yang lebih kaya tidak memberi
keunggulan unseen yang konsisten: dengan ASL, definisi ontologi (T2) dan deskripsi LLM (T3) justru lebih rendah dari
T1 (ΔU −0,059 dan −0,041, paired bootstrap signifikan); dengan BCE, T3 hanya unggul tipis atas T1 (ΔU +0,009
[0,000, 0,016]) sambil menurunkan seen dan H. Sebaliknya, ASL lebih baik dari BCE untuk ketiga sumber teks. Grad-CAM
sejalan dengan temuan ini, tanpa membuktikan penyebabnya: peta aktivasi keempat penyakit unseen pada citra yang sama hampir identik (korelasi
0,76–0,85 pada E01 dan E04), sejalan dengan embedding teks antarkelas yang sangat mirip (cosine 0,95–0,99).
Reproduksi Hayat dkk. [2] pada split acak mereka memberi S 0,783 / U 0,643 / H 0,706 dengan bobot rilis penulis dan
S 0,789 / U 0,619 / H 0,694 bila dilatih ulang, sehingga performa seen paper (0,79) tereproduksi tetapi unseen (0,66)
tidak sepenuhnya. Pada split per pasien dan aturan pemilihan model kami (B2), kode Hayat memberi S 0,760 / U 0,621 /
H 0,683: unseen setara config terpilih, sedangkan seen dan H sedikit lebih rendah (perbandingan deskriptif; B2 dilatih
tanpa citra No Finding). Dengan hanya 10 citra berlabel per penyakit unseen, generalized few-shot (head linear di atas
backbone E04 yang dibekukan) menaikkan mAUROC unseen menjadi 0,720 (episode median; rata-rata 20 episode 0,718), menutup sebagian besar celah ke upper bound.

### 1.5 Struktur laporan

Bab 2 membahas penelitian terkait. Bab 3 menjelaskan metode, Bab 4 data dan protokol evaluasi, Bab 5 hasil, Bab 6
diskusi termasuk keterbatasan, dan Bab 7 kesimpulan.

---

## 2. Related Work

### 2.1 Zero-shot learning

Lampert dkk. [11] memformalkan ZSL sebagai klasifikasi ketika kelas training dan kelas test saling terpisah, dengan
atribut semantik sebagai jembatan antarkelas (DAP/IAP pada dataset Animals with Attributes). Pekerjaan setelahnya
mengganti atribut manual dengan embedding semantik padat dan memperluasnya ke GZSL, di mana kelas seen dan unseen
diuji bersama. Prinsip penting dari Lampert dkk. yang kami ikuti adalah bahwa informasi kelas unseen tidak boleh
dipakai saat training maupun pemilihan model (inductive ZSL).

### 2.2 ZSL dan GZSL pada rontgen dada

- **Soysal dkk. [1]** memakai 1.258 atribut biner DBpedia: ResNet50 memprediksi vektor atribut, lalu kelas dipilih
  berdasarkan jarak terdekat. Hasil terbaik precision 23,25% (exact match) dan 29,59% (at least one). Kelemahan
  protokolnya dibahas di §1.2; paper ini menjadi acuan awal proyek kami.
- **Hayat dkk. [2] (CXR-ML-GZSL)** memproyeksikan fitur DenseNet-121 dan embedding BioBERT nama kelas ke ruang laten
  bersama, dicocokkan dengan cosine similarity, dan dilatih dengan ranking loss, alignment loss, serta regularizer
  konsistensi antarkelas. Dengan 10 seen / 4 unseen (Edema, Pneumonia, Emphysema, Fibrosis), hasilnya AUROC seen
  0,79, unseen 0,66, harmonic mean 0,72. Pembagian seen/unseen kami mengikuti paper ini, tetapi split dan aturan
  pemilihan model kami berbeda, sehingga angkanya tidak sebanding langsung; karena itu kami mereproduksinya (B1/B2).
- **Mahapatra dkk. [12]** mengusulkan GZSL generatif berbasis feature disentanglement dan sintesis fitur WGAN-GP
  dengan kamus kemiripan citra–teks, melaporkan average per-class accuracy S/U/H sekitar 85–88% pada ChestX-ray14 dengan 7 seen /
  7 unseen. Metrik (akurasi) dan pembagian kelasnya berbeda dari kami, pendekatannya jauh lebih kompleks, dan
  setting-nya transductive (memakai citra unseen tanpa label saat training) dengan backbone yang lebih dulu
  di-fine-tune pada CheXpert, sehingga tidak memenuhi batasan inductive ZSL kami.

Ketiga paper memakai nama label atau atribut sebagai sumber semantik; tidak ada yang membandingkan sumber teks
klinis secara terkontrol.

### 2.3 Model vision-language untuk rontgen dada

- **CheXzero [4]** melatih model kontrastif gaya CLIP pada 377 ribu pasangan citra–laporan MIMIC-CXR dan melakukan
  klasifikasi zero-shot dengan prompt positif/negatif; pada CheXpert mencapai mean AUC 0,889 dan setara radiolog
  pada beberapa metrik.
- **KAD [5]** menambahkan pengetahuan UMLS ke encoder teks berbasis PubMedBERT dan melatih Disease Query Network;
  zero-shot ChestX-ray14 mean AUC sekitar 0,79.
- **Xplainer [6]** mengklasifikasikan lewat deskripsi observasi radiologis per penyakit yang dibangkitkan ChatGPT dan
  difilter radiolog, di atas BioViL; zero-shot ChestX-ray14 mean AUROC 71,73. Ide "classification by description"
  ini paling dekat dengan T3 kami.

Model-model ini kuat, tetapi membutuhkan pretraining pada laporan radiologi. Proyek kami berada di setting
**label-only**: citra berlabel + pengetahuan teks eksternal (nama, ontologi, deskripsi LLM), tanpa laporan.

### 2.4 Few-shot learning pada rontgen dada

**MetaChest [13]** mendefinisikan generalized few-shot learning (GFSL) multi-label pada 479 ribu CXR dari empat
dataset (termasuk ChestX-ray14): model harus mengenali patologi baru dari k contoh (k ∈ {1, 5, 15, 30}) sambil
mempertahankan kinerja seen. Dua pendekatan dibandingkan: BatchBased (backbone dibekukan, head linear dilatih ulang
per episode) dan ProtoNet-ML (prototipe embedding); BatchBased lebih baik pada hampir semua setting, kecuali 1-shot. GFSL (k ≥ 1, contoh citra)
dan GZSL (k = 0, teks) adalah dua ujung dari masalah yang sama; MetaChest menyebut input multimodal sebagai future
work, yang kami uji lewat fusi prototipe teks + citra (N01c). Perbedaan protokol juga membuat angkanya tidak sebanding langsung
dengan N01: pemilihan model MetaChest memakai kelas unseen meta-validation dan AUROC digabung per episode, sedangkan
N01 memakai backbone ZSL yang dipilih tanpa unseen dan AUROC dihitung pada test resmi.

### 2.5 Model supervised dan pretraining CXR modern

Sebagai konteks upper bound, model supervised 14 label pada ChestX-ray14 mencapai mean AUC sekitar 0,82–0,83:
Medical MAE [14] (ViT dengan self-supervised MAE pretraining, 0,830; DenseNet-121 ImageNet 0,822), Foundation Ark
[15] (pretraining multi-dataset dengan label heterogen, 0,8305), dan LT-ViT [16] (token label pada ViT, 0,8198). Bobot
pretrained Ark dan Medical MAE tidak kami pakai karena sudah melihat label atau citra unseen kami. Medical MAE juga
menunjukkan DenseNet-121 lebih unggul dari ViT untuk lokalisasi berbasis Grad-CAM, yang mendukung pilihan backbone
dan analisis Grad-CAM kami.

### 2.6 Komponen yang dipakai

Secara singkat (detail di Bab 3): DenseNet-121 [8] sebagai backbone utama (standar CXR dan dipakai Hayat dkk.),
ResNet50 [9] sebagai pembanding, PubMedBERT [10] sebagai encoder teks biomedis yang dilatih dari awal pada PubMed,
dan Asymmetric Loss [7] untuk mengatasi ketimpangan positif–negatif pada multi-label.

### 2.7 Posisi proyek ini

| Aspek | Soysal [1] | Hayat [2] | CheXzero/KAD/Xplainer [4–6] | MetaChest [13] | Proyek ini |
|---|---|---|---|---|---|
| Unseen di level penyakit | Tidak | Ya | Ya (lintas dataset) | Ya | Ya |
| Butuh laporan radiologi | Tidak | Tidak | Ya | Tidak | Tidak |
| Sumber semantik kelas | Atribut DBpedia | Nama label | Laporan + prompt | — (citra) | Nama / ontologi / LLM, dibandingkan |
| Split per pasien | Tidak | Tidak disebut | — | Tidak dilaporkan | Ya |
| Pemilihan model tanpa unseen | Tidak (test) | Tidak (paper: val H; kode: val AUROC seen) | — | Tidak | Ya (val mAUROC seen) |
| Contoh citra unseen | — | — | — | k ≥ 1 | k = 0 (ZSL) dan k ≥ 1 (N01) |

---

## 7. Kesimpulan

Pada multi-label GZSL ChestX-ray14 dengan protokol per pasien dan pemilihan model tanpa label unseen, model yang
mencocokkan fitur citra DenseNet-121 dengan embedding teks PubMedBERT mampu mengenali empat penyakit unseen di atas
acak (config terpilih T1 + ASL: mAUROC unseen 0,621 [0,612–0,632], H 0,694), secara deskriptif mendekati kode Hayat dkk. pada test yang sama (unseen 0,621; komposisi training berbeda), tetapi masih tertinggal sekitar 0,19 dari upper bound supervised.
Teks klinis yang lebih kaya, baik definisi ontologi maupun deskripsi LLM, tidak memberi keunggulan unseen yang
konsisten atas nama label; faktor yang lebih menentukan adalah fungsi loss (ASL lebih baik dari BCE untuk semua
sumber teks). Kemiripan embedding antarkelas yang tinggi dan peta Grad-CAM yang hampir identik konsisten dengan dugaan keterbatasan daya beda representasi, tetapi belum membuktikan penyebabnya. Grad-CAM dilakukan pada E01 dan E04, bukan konfigurasi terpilih akhir E02. Sebaliknya, sedikit
citra berlabel (k = 10) dengan head linear sudah menaikkan unseen menjadi sekitar 0,72, dalam setting few-shot yang berbeda dari ZSL; temuan ini terbatas pada protokol yang diuji. Arah selanjutnya adalah representasi teks yang lebih
diskriminatif antarkelas, variasi seed, dan validasi lokasi oleh radiolog.
