# N01c_T2_fusion_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | N01c — DenseNet-121 (E04 beku) · fusi teks T2 + prototipe, λ = 0,5 · seed 42 |
| Pelaksana | Ferri |
| Tanggal | 2026-12-07 |
| Commit | `c8bae6e` dirty (`scripts/fewshot.py` + config N01 belum di-commit; kode yang dijalankan = Kaggle Dataset `prasetyaferri/fp-zsl-cxr-n01-code`) |
| Config | `configs/ferri/N01c_T2_fusion_densenet121_s42.yaml` → `results/N01c_T2_fusion_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle T4 (kernel `prasetyaferri/n01-fewshot-e04`), ketiga varian satu proses: ekstraksi embedding 18,8 menit (dipakai bersama), total 25,2 menit; best_epoch — (tidak ada training backbone); `train_time_min` di `metrics.json` = waktu kumulatif sejak awal proses |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e04-t2-asl-densenet121-s42 (backbone + proyeksi E04 beku; N01 tanpa checkpoint baru) |

## Tujuan / hipotesis
Menghubungkan N01 ke RQ1: apakah teks tetap berguna saat ada sedikit citra. Ekspektasi: N01c > N01a pada k ≤ 5 (teks menstabilkan prototipe yang noisy), selisih mengecil/hilang pada k ≥ 20. Jika N01c ≤ N01a di semua k, teks T2 tidak menambah informasi (konsisten dengan cos antarkelas 0,98). λ = 0,5 dikunci; `lam_sweep` hanya analisis.

## Perubahan vs run pembanding
vs N01a: bobot unseen = L2(0,5·T2_c + 0,5·proto_c) (λ = 0 → N01a, λ = 1 → E04). vs E04: menambah k citra unseen.

Sumber: `E04_T2_asl_densenet121_s42` (config terpilih, val mAUROC_S 0,831), backbone + proyeksi **beku**, skor 10 label seen identik dengan E04 (S dan val S tidak berubah). Yang berubah hanya bobot 4 kelas unseen, dibentuk dari k ∈ {1, 5, 10, 20, 50} citra positif per kelas dari pool `train_full` minus `train` (pasien train), 20 episode (seed 42 + i), support sama untuk N01a/b/c. Setting **few-shot, bukan ZSL** (pengecualian §16 v1.7). Angka tunggal = episode mAUROC_U median pada k = 10; kurva per k di `metrics.json` → `fewshot`. Keputusan implementasi D1–D9: `docs/plan/09_n01_metode_selain_zsl.md` §10.

## Hasil utama (test, dari `metrics.json`)
Episode representatif = mAUROC_U median dari 20 episode pada k = 10. Pembanding: E04 (ZSL, k = 0) S 0.780 / U 0.562 / H 0.653; E08 U 0.814 / H 0.805; E09 H 0.493.

| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.8310 | — |
| mAUROC_S | 0.7796 | 0.7736–0.7855 |
| mAUROC_U | 0.6311 | 0.6200–0.6411 |
| H | 0.6975 | 0.6903–0.7043 |
| ZSL mAUROC_U | 0.6790 | — |
| GZSL@k2 F1 / @k3 F1 | 0.0560 / 0.0555 | — |
| mAP | 0.2190 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.522 | 0.659 | 0.713 | 0.631 |

E04 (ZSL): 0.525 / 0.485 / 0.689 / 0.549.

## Kurva few-shot (test, mean 20 episode; rentang = persentil 2,5–97,5 antar episode)
| k | mAUROC_U | rentang U | H | Pneumonia / Edema / Emphysema / Fibrosis |
|---|---|---|---|---|
| 1 | 0.5814 | 0.4529–0.6684 | 0.6647 | 0.528 / 0.634 / 0.591 / 0.573 |
| 5 | 0.6291 | 0.5730–0.6944 | 0.6957 | 0.572 / 0.695 / 0.656 / 0.593 |
| 10 | 0.6267 | 0.5663–0.6682 | 0.6944 | 0.559 / 0.708 / 0.627 / 0.612 |
| 20 | 0.6358 | 0.5924–0.6694 | 0.7002 | 0.565 / 0.701 / 0.658 / 0.619 |
| 50 | 0.6458 | 0.6278–0.6592 | 0.7064 | 0.567 / 0.723 / 0.668 / 0.624 |

## Pengamatan
- **Hipotesis: sebagian didukung.** (1) N01c > N01a pada k ≤ 5: didukung tetapi kecil (selisih mean +0.0066 di k = 1, +0.0113 di k = 5; 20/20 episode dengan support sama). (2) Selisih mengecil di k ≥ 20: **tidak didukung**, justru membesar (+0.0145 k = 20, +0.0155 k = 50).
- vs N01a (k = 10): mAUROC_U +0.0113 (paired bootstrap CI 0.0053–0.0173, p ≤ 0 = 0,0); vs E04: +0.0693 (CI 0.0528–0.0835). H 0.6975.
- **Sweep λ (analisis, tidak dipakai memilih)**, mean U per k = 1/5/10/20/50: λ 0 = 0.5748/0.6178/0.6136/0.6213/0.6303; 0,25 = 0.5771/0.6217/0.6181/0.6263/0.6357; **0,5 (dikunci)** = 0.5814/0.6291/0.6267/0.6358/0.6458; 0,75 = 0.5931/0.6458/0.6469/0.6560/0.6669; 1 (= E04) = 0.5618. U naik monoton sampai λ = 0,75 di semua k: teks T2 menambah informasi ke prototipe, dan bobot teks yang lebih besar lebih baik, walau teks saja (λ = 1) terendah.
- Label: Emphysema 0.713 dan Fibrosis 0.631 lebih tinggi dari N01a (0.680, 0.570); Edema lebih rendah (0.659 vs 0.721). Pneumonia tetap ±0,52.
- Tetap jauh di bawah N01b (k = 10 U 0.6267 vs 0.7176): fusi hanya memperbaiki prototipe, tidak mengatasi kelemahan prototipe itu sendiri.
- GZSL@k F1 anjlok seperti N01a (k2 0.0560 vs E04 0.3154): kalibrasi skor prototipe (lihat N01a).
- Posisi H: E09 0.493 < E04 0.653 < N01c 0.6975 < E08 0.805.

## Masalah & penyimpangan
- Red flags: val–test mAUROC_S gap 0,051 (> 0,03), diwariskan dari E04 karena skor seen identik; bukan masalah N01. Log bersih (0 baris error/nan/warn). `checkpoint_link.txt` semula berisi path `/kaggle/input/...`, diganti URL Kaggle Dataset E04 (N01 tidak menghasilkan checkpoint). best_epoch kosong karena tidak ada training backbone.
- Paired bootstrap dihitung terpisah (`common.evaluate.paired_bootstrap`, 1000 resample, mAUROC_U) pada `scores_test.npy` episode representatif masing-masing run; episode representatif tiap run berbeda (N01a ep 5, N01b ep 14, N01c ep 12), jadi pembanding berpasangan yang lebih ketat adalah per episode dengan support sama (`U_episodes`).
- Kode dijalankan dari snapshot Kaggle Dataset (belum di-commit saat run). Ablasi I1 (ImageNet) tidak dijalankan (D9).

## Implikasi untuk eksperimen berikutnya
- Teks klinis tetap berguna sebagai prior saat ada sedikit citra (fusi > prototipe di 20/20 episode tiap k), menjawab sisi RQ1 dari N01; tetapi efeknya kecil dibanding memakai head linear.
- Future work: fusi teks ke N01b (mis. inisialisasi bobot head dari embedding teks), karena N01b adalah varian terkuat; λ = 0,75 tidak boleh dipakai sebagai hasil utama karena dipilih dari test.

## Catatan untuk laporan
- "Menggabungkan embedding teks dengan prototipe citra selalu sedikit lebih baik daripada prototipe saja (+0,007 s.d. +0,016 mAUROC_U), sehingga teks klinis masih membawa informasi saat contoh citra tersedia."
