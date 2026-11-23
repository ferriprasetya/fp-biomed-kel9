# E09_random_s42

| Field | Isi |
|---|---|
| Eksperimen | E09 — baseline acak (lower bound) · tanpa model, tanpa teks · seed 42 |
| Pelaksana | Seifeldein Akbar |
| Tanggal | 2026-11-23 |
| Commit | `eb7015e` |
| Config | `configs/seif/E09_random_s42.yaml` → `results/E09_random_s42/config.yaml` (tidak memakai `train.py`; `python scripts/random_baseline.py --seed 42`) |
| Lingkungan | Lokal (Windows, CPU, Python 3.12), tanpa citra/GPU; ±53 detik (run ulang), train_time_min 0.0; best_epoch null (tanpa training) |
| Checkpoint | `none (no model)` |

## Tujuan / hipotesis
Lower bound untuk semua perbandingan (`04_evaluation.md` §9.4): skor uniform acak untuk val/test, sehingga
setiap run E01–E08 punya acuan "tidak lebih baik dari menebak". Ekspektasi: mAUROC_S, mAUROC_U, dan H ≈ 0,5
(dicatat setelah hasil — bukan pre-registration).

## Perubahan vs run pembanding
— (baseline). Tidak ada model, teks, maupun loss; hanya membaca label dari `splits/val.csv` dan `splits/test.csv`.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | 0.4940 | — |
| mAUROC_S | 0.5003 | 0.4926–0.5070 |
| mAUROC_U | 0.4867 | 0.4753–0.4977 |
| H | 0.4934 | 0.4863–0.4999 |
| ZSL mAUROC_U | 0.4883 | — |
| GZSL@k2 F1 / @k3 F1 | 0.0996 / 0.1123 (findings: 0.1335 / 0.1574) | — |
| mAP | 0.0764 | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| 0.4661 | 0.4969 | 0.4959 | 0.4878 |

## Pengamatan
- Semua metrik AUROC berada di sekitar 0,5 sesuai harapan; assert di skrip (|S, U, H − 0,5| < 0,03) lolos.
- mAUROC_U 0.4867 sedikit di bawah 0,5 dan CI 95%-nya (0.4753–0.4977) tidak mencakup 0,5. Penyebab utamanya
  Pneumonia (0.4661), label dengan positif paling sedikit. Ini fluktuasi satu realisasi skor acak (seed 42), bukan
  sinyal: bootstrap hanya me-resample citra test, bukan skor acaknya, sehingga CI ini tidak menangkap variasi antar-seed.
- mAP 0.0764 ≈ rata-rata prevalensi label, dan P@k2 0.0761 / P@k3 0.0759 juga ≈ prevalensi. Ini lantai untuk
  metrik sekunder.
- Val vs test mAUROC_S berselisih 0.006 (< 0,03).
- Red flags: tidak ada. mAUROC_U ≈ 0,5 memang tujuan run ini; best_epoch null dan checkpoint `none` wajar karena
  tidak ada model; log tanpa error/NaN/warning.

## Masalah & penyimpangan
- `results/E09_random_s42/` sudah dibuat Ferri saat menguji `random_baseline.py` (F13, diperbarui di `50d5fc0`).
  Run ulang lokal oleh pelaksana dengan seed 42 menghasilkan `scores_val.npy`, `scores_test.npy`, dan `config.yaml`
  yang identik; `metrics.json` hanya berbeda di digit desimal ke-16 (floating-point). File di repo tidak diganti.

## Implikasi untuk eksperimen berikutnya
- Run ZSL dianggap menangkap sinyal unseen hanya jika batas bawah CI 95% mAUROC_U-nya > 0,5 (bukan sekadar > 0.4867),
  karena nilai E09 sedikit di bawah 0,5 akibat noise satu seed.
- Tidak ada keputusan teks/loss dari run ini; config terpilih tetap ditentukan dari val mAUROC_S E01–E06 (§10.4).

## Catatan untuk laporan
- "Baseline skor acak uniform menghasilkan mAUROC seen 0,500 (CI 95% 0,493–0,507), mAUROC unseen 0,487
  (0,475–0,498), dan H 0,493 pada test set, sehingga menjadi lower bound semua perbandingan."
- Untuk tabel metrik sekunder: mAP acak 0,076 dan P@3 acak 0,076, setara prevalensi label.
