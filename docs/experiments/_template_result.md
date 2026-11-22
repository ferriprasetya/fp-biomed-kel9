# <run_id>

| Field | Isi |
|---|---|
| Eksperimen | E0x — <backbone> · <teks> · <loss> · seed <s> |
| Pelaksana | <nama anggota> (mis. Ferri / Fathur / Fayyazi / Seif) |
| Tanggal | YYYY-MM-DD |
| Commit | `<git short hash>` (+ "dirty" jika ada perubahan belum di-commit) |
| Config | `configs/<pemilik>/<run_id>.yaml` → `results/<run_id>/config.yaml` |
| Lingkungan | GPU, platform (Kaggle/Colab/lokal), durasi training (menit), best_epoch |
| Checkpoint | isi `results/<run_id>/checkpoint_link.txt` |

## Tujuan / hipotesis
RQ yang dijawab dan ekspektasi sebelum run (1–2 kalimat).

## Perubahan vs run pembanding
Run pembanding (mis. E01) dan apa saja yang berbeda. Tulis "—" jika baseline.

## Hasil utama (test, dari `metrics.json`)
| Metrik | Nilai | CI 95% |
|---|---|---|
| val mAUROC_S (pemilihan model) | | — |
| mAUROC_S | | |
| mAUROC_U | | |
| H | | |
| ZSL mAUROC_U | | — |
| GZSL@k2 F1 / @k3 F1 | | — |
| mAP | | — |

## AUROC per label unseen
| Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|
| | | | |

## Pengamatan
- Apa yang naik/turun dibanding pembanding, label mana yang mencolok, perilaku kurva training.

## Masalah & penyimpangan
- Bug, OOM, run ulang, penyimpangan dari rencana/config (tulis "tidak ada" jika bersih).

## Implikasi untuk eksperimen berikutnya
- Keputusan/saran konkret (mis. "pakai ASL untuk E12", "turunkan lr").

## Catatan untuk laporan
- Kalimat/temuan siap kutip, gambar yang perlu dibuat (Grad-CAM, kurva) beserta path-nya.
