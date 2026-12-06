# Ringkasan Eksperimen

Satu baris per run, ditambahkan (append) di akhir tabel setelah setiap eksperimen. Detail di
`docs/experiments/<run_id>/result.md`. Nilai = test; H = harmonic mean mAUROC_S dan mAUROC_U.

| Tanggal | run_id | Pelaksana | Teks | Loss | Backbone | Seed | val mAUROC_S | mAUROC_S | mAUROC_U | H | Status | Temuan kunci / tindak lanjut |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-22 | SMOKE_E01_T1_bce_densenet121_s42 | Ferri | T1 | BCE | DenseNet-121 | 42 | 0.547 | 0.523 | 0.545 | 0.534 | smoke | Pipeline lolos §10.3; ±30 menit/epoch untuk run penuh di T4 |
| 2026-11-22 | E03_T2_bce_densenet121_s42 | Fayyazi | T2 | BCE | DenseNet-121 | 42 | 0.770 | 0.700 | 0.536 | 0.607 | selesai | mAUROC-U 0.536 (CI 0.526–0.547), di atas E09 acak 0.487; val–test mAUROC-S gap 0.070. |
| 2026-11-23 | E09_random_s42 | Seifeldein Akbar | — | — | — (acak) | 42 | 0.494 | 0.500 | 0.487 | 0.493 | selesai | Lower bound sesuai harapan; run ZSL dianggap menangkap sinyal unseen hanya jika batas bawah CI mAUROC-U > 0,5. |
| 2026-11-23 | E07_T1_bce_resnet50_s42 | Seifeldein Akbar | T1 | BCE | ResNet50 | 42 | 0.789 | 0.732 | 0.540 | 0.621 | selesai | mAUROC-U 0.540 (CI 0.530–0.550) di atas acak tapi didominasi Edema 0.694; H4 menunggu E01; val–test mAUROC-S gap 0.057. |
| 2026-11-23 | E04_T2_asl_densenet121_s42 | Fayyazi | T2 | ASL | DenseNet-121 | 42 | 0.831 | 0.780 | 0.562 | 0.653 | selesai | vs E03 BCE: mAUROC-U +0.025, H +0.046; Edema AUROC 0.485 dan val–test mAUROC-S gap 0.051. |
| 2026-11-23 | E08_supervised_bce_densenet121_s42 | Seifeldein Akbar | — (supervised) | BCE | DenseNet-121 | 42 | 0.840 | 0.796 | 0.814 | 0.805 | selesai | Upper bound: U 0.814 (CI 0.805–0.822) vs ZSL terbaik sejauh ini E04 0.562; celah terbesar Emphysema dan Fibrosis; val dihitung di val_full. |
| 2026-11-24 | E01_T1_bce_densenet121_s42 | Muhammad Fathur Aziz | T1 | BCE | DenseNet-121 | 42 | 0.785 | 0.726 | 0.563 | 0.635 | selesai | vs E03 (T2): U +0.027 dan H +0.027 sehingga H2 tidak didukung, tetapi keunggulan U hampir seluruhnya dari Edema 0.670 dan ZSL U lebih rendah (0.518 vs 0.570); val–test mAUROC-S gap 0.059. |
| 2026-11-24 | E05_T3_bce_densenet121_s42 | Ferri | T3 | BCE | DenseNet-121 | 42 | 0.748 | 0.670 | 0.572 | 0.617 | selesai | vs E01: U +0.009 (CI 0.000–0.016, H1 didukung tipis, hanya dari Pneumonia) tetapi S −0.056 dan H −0.017; ZSL U 0.454 < 0.5 dan val–test gap 0.078. |
| 2026-12-06 | E06_T3_asl_densenet121_s42 | Ferri | T3 | ASL | DenseNet-121 | 42 | 0.793 | 0.731 | 0.580 | 0.647 | selesai | vs E05 (BCE): S +0.061, U +0.009, H +0.030 (semua paired bootstrap > 0) sehingga H3 didukung di T3; config terpilih tetap E04 (val S 0.831), ZSL U 0.467 < 0.5 dan Fibrosis 0.380. |
| 2026-12-07 | N01a_T2_proto_densenet121_s42 | Ferri | T2 (E04 beku) | — (prototipe, few-shot k = 10) | DenseNet-121 | 42 | 0.831 | 0.780 | 0.620 | 0.691 | selesai | Few-shot, bukan ZSL: U +0.058 vs E04 tetapi jenuh setelah k = 5 (k50 0.630) dan GZSL@k2 F1 anjlok ke 0.057 (kalibrasi skor prototipe). |
| 2026-12-07 | N01b_T2_linear_densenet121_s42 | Ferri | T2 (E04 beku) | ASL head linear (few-shot k = 10) | DenseNet-121 | 42 | 0.831 | 0.780 | 0.720 | 0.749 | selesai | Few-shot terbaik di semua k (termasuk k = 1, hipotesis crossover ditolak); k50 U 0.750 menutup ±75% celah E04 → E08; dipakai sebagai angka utama N01. |
| 2026-12-07 | N01c_T2_fusion_densenet121_s42 | Ferri | T2 (E04 beku) | — (fusi λ 0,5, few-shot k = 10) | DenseNet-121 | 42 | 0.831 | 0.780 | 0.631 | 0.698 | selesai | Fusi teks + prototipe > N01a di 20/20 episode tiap k (+0.007–0.016), sehingga teks tetap berguna, tetapi jauh di bawah N01b. |
