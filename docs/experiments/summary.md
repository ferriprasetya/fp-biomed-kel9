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
