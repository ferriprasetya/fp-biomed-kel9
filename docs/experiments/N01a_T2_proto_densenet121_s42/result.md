# N01a_T2_proto_densenet121_s42

| Field | Isi |
|---|---|
| Eksperimen | N01a — DenseNet-121 (E04 beku) · prototipe citra (ProtoNet-ML) · seed 42 |
| Pelaksana | Ferri |
| Tanggal | 2026-12-07 |
| Commit | `c8bae6e` dirty (`scripts/fewshot.py` + config N01 belum di-commit; kode yang dijalankan = Kaggle Dataset `prasetyaferri/fp-zsl-cxr-n01-code`) |
| Config | `configs/ferri/N01a_T2_proto_densenet121_s42.yaml` → `results/N01a_T2_proto_densenet121_s42/config.yaml` |
| Lingkungan | Kaggle T4 (kernel `prasetyaferri/n01-fewshot-e04`), ketiga varian satu proses: ekstraksi embedding 18,8 menit (dipakai bersama), total 25,2 menit; best_epoch — (tidak ada training backbone); `train_time_min` di `metrics.json` = waktu kumulatif sejak awal proses |
| Checkpoint | https://www.kaggle.com/datasets/akmalfayyazi/e04-t2-asl-densenet121-s42 (backbone + proyeksi E04 beku; N01 tanpa checkpoint baru) |

## Tujuan / hipotesis
Few-shot; menjawab *berapa citra unseen setara nilainya dengan teks* (perluasan RQ1/RQ4, H5). Ekspektasi: mAUROC_U naik monoton dengan k dan sudah di atas ZSL E04 (U 0,562) mulai k = 5; pada k = 10 U ±0,62–0,68, tetap di bawah E08 (0,814). Pada k = 1 variansi antar episode besar (rentang p2,5–p97,5 > 0,05) dan U bisa di bawah E04. S tetap 0,780.

## Perubahan vs run pembanding
vs E04: bobot unseen = cos ke prototipe (rata-rata `v` k support) menggantikan embedding teks T2. Pembanding lain: E08 (upper bound), E09 (acak), N01b/N01c (episode berpasangan).

Sumber: `E04_T2_asl_densenet121_s42` (config terpilih, val mAUROC_S 0,831), backbone + proyeksi **beku**, skor 10 label seen identik dengan E04 (S dan val S tidak berubah). Yang berubah hanya bobot 4 kelas unseen, dibentuk dari k ∈ {1, 5, 10, 20, 50} citra positif per kelas dari pool `train_full` minus `train` (pasien train), 20 episode (seed 42 + i), support sama untuk N01a/b/c. Setting **few-shot, bukan ZSL** (pengecualian §16 v1.7). Angka tunggal = episode mAUROC_U median pada k = 10; kurva per k di `metrics.json` → `fewshot`. Keputusan implementasi D1–D9: `docs/plan/09_n01_metode_selain_zsl.md` §10.

## Hasil utama (test, dari `metrics.json`)
Episode representatif = mAUROC_U median dari 20 episode pada k = 10. Pembanding: E04 (ZSL, k = 0) S 0.780 / U 0.562 / H 0.653; E08 U 0.814 / H 0.805; E09 H 0.493.

| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.8310 | — |
| mAUROC_S | 0.7796 | 0.7736–0.7855 |
| mAUROC_U | 0.6198 | 0.6097–0.6292 |
| H | 0.6906 | 0.6838–0.6971 |
| ZSL mAUROC_U | 0.6518 | — |
| GZSL@k2 F1 / @k3 F1 | 0.0571 / 0.0531 | — |
| mAP | 0.2188 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.508 | 0.721 | 0.680 | 0.570 |

E04 (ZSL): 0.525 / 0.485 / 0.689 / 0.549.

## Kurva few-shot (test, mean 20 episode; rentang = persentil 2,5–97,5 antar episode)
| k | mAUROC_U | rentang U | H | Pneumonia / Edema / Emphysema / Fibrosis |
|---|---|---|---|---|
| 1 | 0.5748 | 0.4493–0.6617 | 0.6603 | 0.524 / 0.634 / 0.575 / 0.566 |
| 5 | 0.6178 | 0.5594–0.6827 | 0.6887 | 0.565 / 0.689 / 0.634 / 0.584 |
| 10 | 0.6136 | 0.5534–0.6556 | 0.6863 | 0.551 / 0.700 / 0.602 / 0.601 |
| 20 | 0.6213 | 0.5809–0.6549 | 0.6913 | 0.557 / 0.693 / 0.628 / 0.607 |
| 50 | 0.6303 | 0.6112–0.6437 | 0.6970 | 0.558 / 0.715 / 0.637 / 0.611 |

## Pengamatan
- **Hipotesis: sebagian didukung.** (1) U melewati ZSL E04 (0.5618) mulai k = 5: didukung (mean 0.6178; 19/20 episode > E04). (2) U k = 10 di 0,62–0,68: **tidak didukung**, mean 0.6136 (episode median 0.6198) sedikit di bawah rentang. (3) k = 1 bervariasi besar dan bisa di bawah E04: didukung (rentang 0.4493–0.6617; 15/20 episode > E04). (4) < E08 (U 0.814): didukung di semua k.
- vs E04 (episode representatif k = 10): mAUROC_U +0.058 (paired bootstrap CI 0.0402–0.0736, p ≤ 0 = 0,0), H 0.6530 → 0.6906 (+0.038); S sama (0.7796).
- Label unseen: Edema naik terbesar (0.485 → 0.721, +0.236), Fibrosis +0.021; Pneumonia (0.525 → 0.508) dan Emphysema (0.689 → 0.680) **tidak** membaik. Pneumonia tetap ±0,55 di semua k.
- **Kurva datar setelah k = 5** (0.6178 → 0.6303 di k = 50): rata-rata prototipe cepat jenuh; tambahan citra hampir tidak menggeser prototipe di ruang `v` yang dilatih hanya untuk 10 seen.
- **GZSL@k F1 anjlok** (k2 0.0571 vs E04 0.3154): cos(v, prototipe citra) jauh lebih tinggi dari cos(v, teks seen), sehingga 4 unseen mendominasi top-k di hampir semua citra. Ini masalah kalibrasi skala skor (D7: τ dan b E04), bukan ranking per label; AUROC/mAP tidak terpengaruh (mAP 0.2188 vs 0.2161).
- Posisi H: E09 0.493 < E04 0.653 < N01a 0.6906 < E08 0.805.

## Masalah & penyimpangan
- Red flags: val–test mAUROC_S gap 0,051 (> 0,03), diwariskan dari E04 karena skor seen identik; bukan masalah N01. Log bersih (0 baris error/nan/warn). `checkpoint_link.txt` semula berisi path `/kaggle/input/...`, diganti URL Kaggle Dataset E04 (N01 tidak menghasilkan checkpoint). best_epoch kosong karena tidak ada training backbone.
- Paired bootstrap dihitung terpisah (`common.evaluate.paired_bootstrap`, 1000 resample, mAUROC_U) pada `scores_test.npy` episode representatif masing-masing run; episode representatif tiap run berbeda (N01a ep 5, N01b ep 14, N01c ep 12), jadi pembanding berpasangan yang lebih ketat adalah per episode dengan support sama (`U_episodes`).
- Kode dijalankan dari snapshot Kaggle Dataset (belum di-commit saat run). Ablasi I1 (ImageNet) tidak dijalankan (D9).

## Implikasi untuk eksperimen berikutnya
- Prototipe rata-rata adalah baseline few-shot terlemah di setting ini; jangan dijadikan angka utama N01.
- Untuk GZSL top-k, skor prototipe perlu dikalibrasi (mis. τ/bias terpisah untuk unseen dari val seen, atau normalisasi skor per kelas); dicatat sebagai keterbatasan, tidak dikerjakan ulang sekarang.

## Catatan untuk laporan
- "Dengan hanya 5 citra per penyakit baru, prototipe citra menaikkan mAUROC_U dari 0,562 (ZSL) ke 0,618, tetapi kurvanya jenuh: 50 citra hanya mencapai 0,630."
- Gambar: kurva U vs k (E09 → E04 → N01a/b/c → E08) dari `metrics.json` → `fewshot` untuk A04/A08/R03.
