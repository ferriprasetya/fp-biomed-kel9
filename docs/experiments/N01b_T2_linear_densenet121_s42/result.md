# N01b_T2_linear_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | N01b — DenseNet-121 (E04 beku) · head linear 768→4 (BatchBased) · ASL · seed 42 |
| Pelaksana | Ferri |
| Tanggal | 2026-12-07 |
| Commit | `c8bae6e` dirty (`scripts/fewshot.py` + config N01 belum di-commit; kode yang dijalankan = Kaggle Dataset `prasetyaferri/fp-zsl-cxr-n01-code`) |
| Config | `configs/ferri/N01b_T2_linear_densenet121_s42.yaml` → `results/N01b_T2_linear_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle T4 (kernel `prasetyaferri/n01-fewshot-e04`), ketiga varian satu proses: ekstraksi embedding 18,8 menit (dipakai bersama), total 25,2 menit; best_epoch — (tidak ada training backbone); `train_time_min` di `metrics.json` = waktu kumulatif sejak awal proses |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e04-t2-asl-densenet121-s42 (backbone + proyeksi E04 beku; N01 tanpa checkpoint baru) |

## Tujuan / hipotesis
Few-shot (RQ4/H5). Ekspektasi mengikuti MetaChest Tabel 5: N01b < N01a pada k ≤ 5 (head belum stabil dengan sedikit positif), N01b > N01a pada k ≥ 20; pada k = 50 U tertinggi dari ketiga varian tetapi < E08. S tetap 0,780.

## Perubahan vs run pembanding
vs N01a: skor unseen dari head linear baru (Adam lr 0,005, 100 langkah, 50% support + 64 negatif `train` per langkah, ASL) di atas `v` yang sama, bukan prototipe. vs E04: skor unseen tidak lagi dari teks.

Sumber: `E04_T2_asl_densenet121_s42` (config terpilih, val mAUROC_S 0,831), backbone + proyeksi **beku**, skor 10 label seen identik dengan E04 (S dan val S tidak berubah). Yang berubah hanya bobot 4 kelas unseen, dibentuk dari k ∈ {1, 5, 10, 20, 50} citra positif per kelas dari pool `train_full` minus `train` (pasien train), 20 episode (seed 42 + i), support sama untuk N01a/b/c. Setting **few-shot, bukan ZSL** (pengecualian §16 v1.7). Angka tunggal = episode mAUROC_U median pada k = 10; kurva per k di `metrics.json` → `fewshot`. Keputusan implementasi D1–D9: `docs/plan/09_n01_metode_selain_zsl.md` §10.

## Hasil utama (test, dari `metrics.json`)
Episode representatif = mAUROC_U median dari 20 episode pada k = 10. Pembanding: E04 (ZSL, k = 0) S 0.780 / U 0.562 / H 0.653; E08 U 0.814 / H 0.805; E09 H 0.493.

| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.8310 | — |
| mAUROC_S | 0.7796 | 0.7736–0.7855 |
| mAUROC_U | 0.7205 | 0.7096–0.7308 |
| H | 0.7489 | 0.7420–0.7547 |
| ZSL mAUROC_U | 0.7180 | — |
| GZSL@k2 F1 / @k3 F1 | 0.3060 / 0.2908 | — |
| mAP | 0.2261 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.679 | 0.783 | 0.705 | 0.715 |

E04 (ZSL): 0.525 / 0.485 / 0.689 / 0.549.

## Kurva few-shot (test, mean 20 episode; rentang = persentil 2,5–97,5 antar episode)
| k | mAUROC_U | rentang U | H | Pneumonia / Edema / Emphysema / Fibrosis |
|---|---|---|---|---|
| 1 | 0.6154 | 0.5052–0.6966 | 0.6865 | 0.559 / 0.670 / 0.639 / 0.593 |
| 5 | 0.6927 | 0.6510–0.7374 | 0.7333 | 0.642 / 0.756 / 0.726 / 0.647 |
| 10 | 0.7176 | 0.6810–0.7443 | 0.7472 | 0.653 / 0.777 / 0.742 / 0.699 |
| 20 | 0.7356 | 0.7122–0.7537 | 0.7569 | 0.660 / 0.786 / 0.773 / 0.724 |
| 50 | 0.7497 | 0.7394–0.7592 | 0.7643 | 0.661 / 0.795 / 0.791 / 0.752 |

## Pengamatan
- **Hipotesis: sebagian didukung, bagian utama tidak.** (1) N01b < N01a pada k ≤ 5: **tidak didukung**; N01b lebih tinggi bahkan di k = 1 (0.6154 vs 0.5748; 18/20 episode dengan support sama) dan k = 5 (0.6927 vs 0.6178; 20/20). (2) N01b > N01a pada k ≥ 20: didukung (20/20 episode, selisih mean +0.114 dan +0.119). (3) k = 50 tertinggi dari ketiga varian dan < E08: didukung (0.7497 vs E08 0.814).
- vs E04 (k = 10): mAUROC_U +0.1587 (paired bootstrap CI 0.1449–0.1718, p ≤ 0 = 0,0), H 0.6530 → 0.7489 (+0.096). vs N01a: +0.1007 (CI 0.0888–0.1133).
- Semua label unseen naik vs E04; terbesar Edema (0.485 → 0.783, +0.298) dan Fibrosis (0.549 → 0.715, +0.166); Pneumonia 0.525 → 0.679; Emphysema 0.689 → 0.705.
- Celah ZSL → supervised: pada k = 50 U menutup (0.7497 − 0.5618) / (0.814 − 0.5618) ≈ 75% celah E04 → E08, tanpa melatih ulang backbone.
- Kurva terus naik sampai k = 50 (belum jenuh), berbeda dengan N01a. Penjelasan yang konsisten: head linear memakai negatif (64 citra `train` per langkah) dan belajar arah pemisah di ruang `v`, sedangkan prototipe hanya rata-rata positif yang mirip dengan semua citra lain (cos antar-`v` tinggi).
- GZSL@k F1 tetap wajar (k2 0.3060 vs E04 0.3154) karena head dilatih dengan negatif sehingga skor unseen terkalibrasi, berbeda dengan N01a/N01c.
- Posisi H: E09 0.493 < E04 0.653 < N01b 0.7489 < E08 0.805.

## Masalah & penyimpangan
- Red flags: val–test mAUROC_S gap 0,051 (> 0,03), diwariskan dari E04 karena skor seen identik; bukan masalah N01. Log bersih (0 baris error/nan/warn). `checkpoint_link.txt` semula berisi path `/kaggle/input/...`, diganti URL Kaggle Dataset E04 (N01 tidak menghasilkan checkpoint). best_epoch kosong karena tidak ada training backbone.
- Paired bootstrap dihitung terpisah (`common.evaluate.paired_bootstrap`, 1000 resample, mAUROC_U) pada `scores_test.npy` episode representatif masing-masing run; episode representatif tiap run berbeda (N01a ep 5, N01b ep 14, N01c ep 12), jadi pembanding berpasangan yang lebih ketat adalah per episode dengan support sama (`U_episodes`).
- Kode dijalankan dari snapshot Kaggle Dataset (belum di-commit saat run). Ablasi I1 (ImageNet) tidak dijalankan (D9).

## Implikasi untuk eksperimen berikutnya
- N01b dijadikan **angka utama N01** di laporan (k = 10: U 0.7205, H 0.7489), dengan kurva k sebagai figur.
- Perbedaan dari MetaChest (BatchBased unggul baru di k besar) kemungkinan karena negatif eksplisit + ASL (I3) dan backbone CXR (I1); belum diuji terpisah (ablasi ASL vs BCE di head tidak dijalankan).

## Catatan untuk laporan
- "Dengan 10 citra berlabel per penyakit baru dan backbone yang dibekukan, head linear menaikkan mAUROC_U dari 0,562 (ZSL) ke 0,72; dengan 50 citra 0,75, menutup ±75% celah ke supervised penuh (0,814)."
- "Satu citra per kelas sudah setara atau lebih baik dari deskripsi teks: U k = 1 0,615 vs ZSL 0,562, meski rentang antar episode lebar (0,51–0,70)."
