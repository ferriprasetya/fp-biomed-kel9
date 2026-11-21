# Densely Connected Convolutional Networks

| Field | Isi |
|---|---|
| Sitasi | Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2261–2269. https://doi.org/10.1109/CVPR.2017.243 *(PDF lokal: `arXiv:1608.06993v5`, 28 Jan 2018, 9 hlm.; equal contribution Huang & Liu)* |
| File | `docs/papers/pdf/huang2017_densenet.pdf` |
| Ref §17 | 8 |
| Reviewer | Ferri |
| Tanggal review | 2026-11-22 |
| Relevansi | Metode (arsitektur backbone visual utama `DenseNet-121` di proyek ini) |

## Ringkasan
Paper mengusulkan **Dense Convolutional Network (DenseNet)**, arsitektur CNN yang menghubungkan setiap layer secara langsung ke seluruh layer berikutnya secara feed-forward melalui *concatenation* feature-map ($x_\ell = H_\ell([x_0, x_1, \dots, x_{\ell-1}])$), sehingga jaringan dengan $L$ layer memiliki $\frac{L(L+1)}{2}$ koneksi langsung alih-alih $L$ (hlm. 1–3, Pers. 2). Setiap fungsi komposit $H_\ell(\cdot)$ berupa `BN-ReLU-Conv(3×3)` yang menambahkan hanya $k$ (*growth rate*) feature-map baru ke "pengetahuan kolektif" jaringan; untuk efisiensi diperkenalkan *bottleneck layer* (`1×1 conv` menghasilkan $4k$ feature-map, **DenseNet-B**) dan *compression* pada transition layer ($\theta = 0{,}5$, **DenseNet-C**), yang digabung menjadi **DenseNet-BC** (hlm. 3–4). Pada empat benchmark klasifikasi citra (CIFAR-10, CIFAR-100, SVHN, ImageNet), DenseNet mencapai error lebih rendah dengan jumlah parameter dan FLOPs jauh lebih sedikit dibandingkan ResNet — termasuk **DenseNet-121** ($k=32$, 4 dense block `[6, 12, 24, 16]`) dengan top-1 error ImageNet `25.02% / 23.61%` (single-crop / 10-crop) dan **DenseNet-BC ($L=190, k=40$)** dengan error `3.46%` di C10+ dan `17.18%` di C100+ (hlm. 4–6, Tabel 1–3, Gambar 3). Analisis bobot filter mengonfirmasi adanya *feature reuse* lintas kedalaman, *implicit deep supervision*, dan efek regularisasi yang menahan overfitting terutama pada data tanpa augmentasi (hlm. 2, 6–8, Gambar 5).

## Setup
| Aspek | Paper | Proyek kita |
|---|---|---|
| Dataset & split | CIFAR-10/100 (32 × 32; 50.000 train / 10.000 test; val 5.000 lalu final run pakai seluruh 50.000 train), SVHN (32 × 32; 73.257 train + 531.131 extra / 26.032 test; val 6.000), ImageNet ILSVRC 2012 (1,2M train / 50.000 val, 1.000 kelas, crop 224 × 224) (hlm. 5) | ChestX-ray14, split resmi NIH per pasien + 10% pasien val |
| Label unseen | Tidak ada (klasifikasi multi-kelas single-label supervised tertutup) (hlm. 5) | Pneumonia, Edema, Emphysema, Fibrosis |
| Backbone citra | DenseNet & DenseNet-BC: 3 dense block (CIFAR/SVHN, $L \in \{40,100,190,250\}$, $k \in \{12,24,40\}$) dan 4 dense block pada ImageNet (`DenseNet-121/169/201/264`, $k=32$, $\theta=0{,}5$, input 224 × 224, conv awal 7 × 7 stride 2 + 3 × 3 max pool stride 2, diakhiri 7 × 7 global average pool + 1000D FC softmax) (hlm. 4, Tabel 1) | DenseNet-121 (pembanding ResNet50), 224 × 224 |
| Sisi teks / semantik | Tidak ada (murni arsitektur visual CNN) | PubMedBERT mean pooling; T1/T2/T3 |
| Loss | Klasifikasi multi-kelas dengan softmax classifier (SGD, Nesterov momentum 0,9, weight decay $10^{-4}$; batch 64 untuk CIFAR 300 epoch / SVHN 40 epoch, batch 256 untuk ImageNet 90 epoch; lr awal 0,1 turun 10× di 50% & 75% epoch atau epoch 30 & 60; dropout 0,2 untuk setting tanpa augmentasi) (hlm. 4–6) | BCE / ASL, hanya label seen |
| Pemilihan model | CIFAR: final test error di akhir epoch ke-300; SVHN: validation error terendah; ImageNet: validation error (single-crop & 10-crop); test error hanya dievaluasi sekali per setting (hlm. 5–6) | val mAUROC seen |

## Hasil yang bisa dikutip
| Metrik | Setting | Nilai | Lokasi |
|---|---|---|---|
| Top-1 / Top-5 error (`DenseNet-121`) | Supervised, ImageNet val (224 × 224, single-crop / 10-crop) | `25.02 / 23.61` (%) / `7.71 / 6.66` (%) | hlm. 6, Tabel 3 |
| Top-1 / Top-5 error (`DenseNet-169`) | Supervised, ImageNet val (single-crop / 10-crop) | `23.80 / 22.08` (%) / `6.85 / 5.92` (%) | hlm. 6, Tabel 3 |
| Top-1 / Top-5 error (`DenseNet-201`) | Supervised, ImageNet val (single-crop / 10-crop) | `22.58 / 21.46` (%) / `6.34 / 5.54` (%) | hlm. 6, Tabel 3 |
| Top-1 / Top-5 error (`DenseNet-264`) | Supervised, ImageNet val (single-crop / 10-crop) | `22.15 / 20.80` (%) / `6.12 / 5.29` (%) | hlm. 6, Tabel 3 |
| Efisiensi parameter & FLOPs (`DenseNet-BC` vs `ResNet`) | ImageNet val (single-crop top-1) | DenseNet-201 (20M params) setara ResNet-101 (>40M params); DenseNet dengan FLOPs setara ResNet-50 menyamai ResNet-101 (2× FLOPs) | hlm. 6, Gambar 3; hlm. 7 |
| Error rate (`DenseNet-BC`, $L=100, k=12$, 0.8M) | Supervised, C10 / C10+ / C100 / C100+ / SVHN | `5.92` / `4.51` / `24.15` / `22.27` / `1.76` (%) — setara pre-act ResNet-1001 (10.2M: C10+ `4.62`, C100+ `22.71`) dengan 90% lebih sedikit parameter | hlm. 5, Tabel 2; hlm. 6 |
| Error rate (`DenseNet-BC`, $L=250, k=24$, 15.3M) | Supervised, C10 / C10+ / C100 / C100+ / SVHN | `5.19` / `3.62` / `19.64` / `17.60` / `1.74` (%) (terbaik di C10 & C100 tanpa augmentasi; turun ~29% & ~30% relatif dari FractalNet) | hlm. 5, Tabel 2; hlm. 6 |
| Error rate (`DenseNet-BC`, $L=190, k=40$, 25.6M) | Supervised, C10+ / C100+ | `3.46` / `17.18` (%) (terbaik keseluruhan di CIFAR+) | hlm. 5, Tabel 2 |
| Error rate (`DenseNet`, $L=100, k=24$, 27.2M) | Supervised, SVHN (dropout 0,2) | `1.59` (%) (terbaik keseluruhan di SVHN) | hlm. 5, Tabel 2 |
| Efisiensi parameter C10+ | Kurva test error vs `#parameters` | DenseNet-BC hanya butuh ~1/3 parameter ResNet pre-activation untuk akurasi setara | hlm. 7, Gambar 4 |
| Multi-label, citra medis / CXR, AUROC, mAP, ZSL/GZSL, multi-seed / CI | — | tidak dilaporkan | — |

## Definisi metrik di paper
- **Classification Error Rate (%)**: persentase kesalahan prediksi pada test set untuk CIFAR-10, CIFAR-100, dan SVHN (hlm. 5, Tabel 2).
- **Top-1 dan Top-5 Validation Error Rate (%)**: persentase kesalahan klasifikasi pada 50.000 citra validation ImageNet ILSVRC 2012 dengan *single-crop* maupun *10-crop* berukuran 224 × 224 (hlm. 5–6, Tabel 3).
- **Efisiensi model**: jumlah parameter terlatih (`#parameters`) dan jumlah operasi floating-point saat inferensi (`#FLOPs`) yang diplot terhadap top-1 error (hlm. 6, Gambar 3; hlm. 7, Gambar 4).
- **Indikator *feature reuse***: rata-rata nilai absolut (*average L1 norm*) bobot konvolusi dari layer sumber $s$ ke layer target $\ell$ di dalam dense block, dinormalisasi terhadap jumlah input feature-map (hlm. 8, Gambar 5).
- **AUROC, mAP, P/R/F1@k, threshold**: tidak digunakan maupun didefinisikan di paper (klasifikasi single-label berbasis softmax).

## Perbedaan protokol dengan proyek ini
- **Domain & jenis tugas (single-label citra natural vs multi-label GZSL rontgen dada)** → paper melatih DenseNet *from scratch* pada citra natural RGB (CIFAR, SVHN, ImageNet) untuk klasifikasi single-label tertutup, bukan transfer learning ke rontgen dada multi-label yang dicocokkan ke embedding teks. Angka error ImageNet tidak sebanding langsung dengan mAUROC seen/unseen kita.
- **Kepala model & representasi fitur** → di paper, `DenseNet-121` diakhiri 7 × 7 global average pooling + 1000D fully-connected softmax (hlm. 4, Tabel 1). Di proyek kita, lapisan klasifikasi 1000D dibuang dan fitur hasil pooling ($f \in \mathbb{R}^{1024}$) diteruskan ke proyeksi MLP `1024 → 512 → 768` menuju ruang embedding teks PubMedBERT (`docs/plan/03_model_training.md` §7.2).
- **Rezim training & optimizer** → paper memakai SGD + Nesterov momentum 0,9, lr awal 0,1, batch 256, 90 epoch di ImageNet (hlm. 5), sedangkan proyek kita melakukan fine-tuning end-to-end dari bobot pretrained ImageNet dengan AdamW (`lr = 1e-4`), AMP, maksimum 10 epoch, dan early stopping berdasarkan val mAUROC seen.
- **Implementasi & konsumsi memori GPU** → paper mencatat bahwa implementasi naif DenseNet boros memori GPU karena concatenation berulang dan merujuk implementasi memory-efficient terpisah [26] (hlm. 5); di proyek kita hal ini relevan saat menjaga penggunaan VRAM lewat AMP dan opsi penurunan batch size 64 → 32.

## Kelemahan / kejanggalan
- **Konsumsi memori GPU tinggi pada implementasi naif**: concatenation berulang menyimpan banyak tensor intermediate sehingga memerlukan implementasi khusus (*memory-efficient DenseNet*, Pleiss et al. [26]) agar hemat memori saat training (diakui eksplisit di hlm. 5).
- **Detail numerik perbandingan ImageNet tidak lengkap di tabel**: Tabel 3 hanya melaporkan error rate 4 varian DenseNet tanpa mencantumkan jumlah parameter, FLOPs, maupun angka error ResNet secara tabular; perbandingan dengan ResNet-34/50/101/152 hanya disajikan lewat grafik (hlm. 6, Gambar 3) dan dua angka perkiraan di teks (`DenseNet-201` 20M vs `ResNet-101` >40M, hlm. 7).
- **Evaluasi ImageNet hanya pada validation set tanpa tuning khusus**: seluruh eksperimen ImageNet memakai hyperparameter yang dituning untuk ResNet (`fb.resnet.torch`) dan hanya dievaluasi sekali per setting tanpa multi-seed atau interval kepercayaan (hlm. 5–7).
- **Kesenjangan evaluasi pada Tabel 2 & dimensi fitur di Tabel 1**: `DenseNet-BC (L=190, k=40)` tidak diuji pada C10, C100 (tanpa augmentasi), maupun SVHN (bertanda `-`, hlm. 5); pada SVHN, `DenseNet-BC-250` justru sedikit kalah dari `DenseNet-100` (`1.74%` vs `1.59%`) yang dijelaskan penulis sebagai potensi overfitting pada tugas mudah (hlm. 6). Selain itu, Tabel 1 tidak menuliskan secara eksplisit jumlah channel output per dense block (termasuk dimensi akhir 1024 sebelum FC pada `DenseNet-121`).

## Yang kita pakai atau tiru
- **Arsitektur `DenseNet-121` (DenseNet-BC 4 dense block `[6, 12, 24, 16]`, $k=32$, $\theta=0{,}5$, input 224 × 224)** (hlm. 4, Tabel 1) diadopsi sebagai **backbone visual utama** (pretrained ImageNet, output pooling 1024D) pada `common/model.py`, `docs/plan/03_model_training.md` §7.2, dan dikunci di `docs/plan/08_decisions_refs.md` §16.
- **Rasional *feature reuse*, *implicit deep supervision*, efisiensi parameter, dan ketahanan terhadap overfitting** (hlm. 1–2, 6–8) serta perbandingan efisiensi terhadap `ResNet-50` (hlm. 6–7, Gambar 3) dipakai sebagai justifikasi pemilihan `DenseNet-121` sebagai backbone utama dan `ResNet-50` sebagai pembanding di eksperimen E07 (`docs/plan/05_experiments.md`).
- **Catatan efisiensi memori DenseNet** (hlm. 5) menjadi pertimbangan operasional untuk mengaktifkan AMP dan menyediakan fallback batch size 64 → 32 di `docs/plan/03_model_training.md` §8.1.
