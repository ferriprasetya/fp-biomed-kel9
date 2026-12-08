# B1a_hayat_released

| Field | Isi |
|---|---|
| Eksperimen | B1 (bagian a) — kode resmi Hayat dkk. (CXR-ML-GZSL), DenseNet-121 + BioBERT nama label, **bobot rilis penulis**, protokol & split paper |
| Pelaksana | Seifeldein Akbar |
| Tanggal | 2026-12-08 |
| Commit | `c6e6d9b` dirty (`scripts/hayat_b1.py` baru); kode Hayat `nyuad-cai/CXR-ML-GZSL@01ed953` + patch kompatibilitas [`hayat_patch.diff`](hayat_patch.diff) |
| Config | tidak ada di `configs/` (bukan pipeline `common/`); hyperparameter = `scripts/train_densenet121.sh` repo Hayat → `results/B1a_hayat_released/config.yaml` |
| Lingkungan | lokal, RTX 4060 Laptop 8 GB, Windows; hanya evaluasi (±8 menit, TenCrop); best_epoch tidak diketahui (checkpoint rilis) |
| Checkpoint | Google Drive bobot rilis penulis (`best_auroc_checkpoint.pth.tar`, link di README repo Hayat) |

## Tujuan / hipotesis
(dicatat setelah hasil — bukan pre-registration.) §10.1/§10.2: memastikan angka paper (S 0,79 / U 0,66 / H 0,72,
Tabel 1) bisa didapat ulang dengan kode, bobot, dan split mereka di lingkungan kita, sebelum training ulang (B1b).
Ekspektasi: ≈ paper, sedikit lebih rendah karena kita memakai citra 224 (mirror tim) yang di-upsample ke 256, bukan
citra asli 1024.

## Perubahan vs run pembanding
Pembanding: angka paper (bukan run kita). Split, model, transform, dan checkpoint sama dengan paper; berbeda hanya di
sumber citra (224 → Resize 256 → TenCrop 224, paper 1024 → 256 → TenCrop 224) dan patch kompatibilitas yang tidak
mengubah logika (sklearn `metrics.ranking`, `torch.load(weights_only=False)`, `os.path.basename` untuk path Windows,
lambda → fungsi agar DataLoader jalan di Windows). Metrik dihitung dengan `common/evaluate.py` pada skor 14 kelas dari
kode Hayat (urutan `CLASSES` Hayat = `common.labels.LABELS`), lewat `scripts/hayat_b1.py`.

Split Hayat (acak, bukan per pasien; citra No Finding dibuang): train 30.763 / val 4.477 (hanya citra yang semua
labelnya seen) / test 10.505 citra; paper menulis 30.758 / 4.474 / 10.510. **Test set ini berbeda dari test kita**,
jadi `scores_*.npy` tidak sejajar dengan `splits/*.csv` (label disimpan di `labels_val.npy`/`labels_test.npy`) dan
run ini sengaja ditolak `merge_results.py` (tidak masuk `results/summary.csv`).

## Hasil utama (test split Hayat, dari `metrics.json`)
| Metrik | Nilai | CI 95% | Paper (Tabel 1) |
|---|---|---|---|
| val mAUROC_S (val Hayat, hanya seen) | 0.7773 | — | — |
| mAUROC_S | 0.7829 | 0.7745–0.7909 | 0.79 |
| mAUROC_U | 0.6425 | 0.6282–0.6577 | 0.66 |
| H | 0.7058 | 0.6962–0.7154 | 0.72 |
| ZSL mAUROC_U | 0.6236 | — | tidak dilaporkan |
| GZSL@k2 F1 / @k3 F1 | 0.4796 / 0.4599 | — | 0.32 / 0.34 (definisi berbeda, lihat bawah) |
| mAP | 0.3186 | — | tidak dilaporkan |

## AUROC per label unseen
| | Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|---|
| B1a | 0.6081 | 0.6461 | 0.7123 | 0.6035 |
| Paper (Tabel 2) | 0.62 | 0.67 | 0.74 | 0.60 |

## Pengamatan
- **Reproduksi evaluasi berhasil**: S −0,007, U −0,018, H −0,014 dari paper; nilai paper U 0,66 berada sedikit di
  atas CI kita (0,628–0,658) dan H 0,72 sedikit di atas CI (0,696–0,715), sedangkan S 0,79 masih di dalam CI. Urutan per kelas unseen sama dengan paper
  (Emphysema tertinggi, Fibrosis/Pneumonia terendah), selisih per kelas ≤ 0,03. Selisih kecil yang konsisten ke bawah
  wajar dijelaskan oleh citra 224 yang di-upsample (detail halus hilang).
- Dibanding config terpilih kita E04 (test resmi per pasien): S 0,780 vs 0,783 setara, tetapi U 0,562 vs 0,643.
  Angka ini **belum sebanding** (split, test set, dan perlakuan No Finding berbeda); perbandingan adil ada di B2.
- GZSL@k F1 kita (0,48/0,46) jauh di atas paper (0,32/0,34) dengan skor yang sama, jadi definisi P/R/F1@k paper
  berbeda dari `topk_prf` kita (paper tidak menulis rumusnya; lihat `docs/papers/hayat2021_ml-gzsl-cxr.md`).
  Jangan membandingkan F1@k lintas paper.
- Temuan dari kode resmi (tidak tertulis di paper): (1) `L_align` dihitung tetapi dikali `0.0` di
  `zsl_models.py::forward_ranking`, jadi loss efektif = rank + 0,01·con; (2) val set hanya berisi citra yang
  semua labelnya seen dan checkpoint `best_auroc` dipilih dari rata-rata AUROC kelas seen di val, bukan harmonic mean
  seperti tertulis di paper hlm. 8; (3) test membuang citra No Finding.

## Masalah & penyimpangan
- OOM saat evaluasi dengan batch bawaan (val loader = batch × 10 citra × 10 crop); `--batch_size 4` hanya mengubah
  ukuran batch evaluasi, bukan hasil (BN mode eval).
- Patch kompatibilitas di atas; tidak ada perubahan pada model, loss, split, atau transform.

## Implikasi untuk eksperimen berikutnya
- Setup kode Hayat di lingkungan kita valid → B1b (training ulang dengan `train_densenet121.sh`) layak dijalankan,
  dan B2 (Fayyazi) bisa memakai `scripts/hayat_b1.py` + patch yang sama, cukup mengganti `dataset_splits/*.txt`
  dengan split per pasien kita.

## Catatan untuk laporan
- "Dengan kode dan bobot rilis penulis, kami memperoleh S 0,783 / U 0,643 / H 0,706 pada split acak Hayat dkk.
  (paper 0,79 / 0,66 / 0,72), sehingga pipeline evaluasi kami konsisten dengan paper."
- "Kode resmi menonaktifkan L_align (bobot 0) dan memilih checkpoint dari AUROC seen di val, berbeda dari deskripsi
  paper."
