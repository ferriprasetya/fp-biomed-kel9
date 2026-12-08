# B1b_hayat_retrain_s1002

| Field | Isi |
|---|---|
| Eksperimen | B1 (bagian b) — kode resmi Hayat dkk. (CXR-ML-GZSL), DenseNet-121 + BioBERT nama label, **dilatih ulang** dengan `scripts/train_densenet121.sh`, protokol & split paper, seed 1002 (hardcoded di `train.py` Hayat) |
| Pelaksana | Seifeldein Akbar |
| Tanggal | 2026-12-08 |
| Commit | `c6e6d9b` dirty (`scripts/hayat_b1.py` baru); kode Hayat `nyuad-cai/CXR-ML-GZSL@01ed953` + patch [`../B1a_hayat_released/hayat_patch.diff`](../B1a_hayat_released/hayat_patch.diff) |
| Config | tidak ada di `configs/` (bukan pipeline `common/`); `--pretrained --epochs 40 --lr 1e-4 --beta-rank 1 --beta-map 0.01 --beta-con 0.01 --neg-penalty 0.20`, batch 16 → `results/B1b_hayat_retrain_s1002/config.yaml` |
| Lingkungan | lokal, RTX 4060 Laptop 8 GB, Windows; ±283 menit (39 epoch × ±7 menit, termasuk val TenCrop); best_epoch 23 |
| Checkpoint | lokal `checkpoints/B1b_hayat_retrain_s1002/best_auroc_checkpoint.pth.tar` (di-ignore git); **belum diunggah** ke Kaggle Dataset |

## Tujuan / hipotesis
(dicatat setelah hasil — bukan pre-registration.) §10.1/§10.2: B1 ≈ paper (S 0,79 / U 0,66 / H 0,72) berarti
reproduksi berhasil. B1a sudah menunjukkan bobot rilis memberi ≈ paper; B1b menguji apakah **training ulang** dengan
kode dan hyperparameter yang dirilis juga mencapainya.

## Perubahan vs run pembanding
Pembanding: B1a_hayat_released (bobot rilis, test set sama persis → paired bootstrap valid) dan angka paper.
Sama dengan B1a kecuali bobot hasil training kita sendiri. Selain patch B1a, dua patch tambahan tanpa efek pada
hasil: batch val ×2 (bukan ×10) untuk menghindari OOM di 8 GB dan evaluasi test di tengah training dilewati
(hanya log, tidak dipakai memilih model). Seperti B1a, test set Hayat ≠ test kita, jadi run ini ditolak
`merge_results.py` dengan sengaja.

## Hasil utama (test split Hayat, dari `metrics.json`)
| Metrik | Nilai | CI 95% | B1a (bobot rilis) | Paper |
|---|---|---|---|---|
| val mAUROC_S (val Hayat, hanya seen) | 0.7859 | — | 0.7773 | — |
| mAUROC_S | 0.7888 | 0.7810–0.7964 | 0.7829 | 0.79 |
| mAUROC_U | 0.6190 | 0.6041–0.6358 | 0.6425 | 0.66 |
| H | 0.6937 | 0.6837–0.7041 | 0.7058 | 0.72 |
| ZSL mAUROC_U | 0.6102 | — | 0.6236 | — |
| GZSL@k2 F1 / @k3 F1 | 0.4905 / 0.4668 | — | 0.4796 / 0.4599 | 0.32 / 0.34 (definisi berbeda) |
| mAP | 0.3230 | — | 0.3186 | — |

Paired bootstrap B1b − B1a (1000 resample, test yang sama; `metrics.json` kunci `paired_vs_B1a_hayat_released`):
S +0.0059 (CI 0.0021–0.0098), U −0.0235 (CI −0.0347 sampai −0.0118), H −0.0121 (CI −0.0191 sampai −0.0050).

## AUROC per label unseen
| | Pneumonia | Edema | Emphysema | Fibrosis |
|---|---|---|---|---|
| B1b | 0.6005 | 0.5879 | 0.7136 | 0.5741 |
| B1a | 0.6081 | 0.6461 | 0.7123 | 0.6035 |
| Paper (Tabel 2) | 0.62 | 0.67 | 0.74 | 0.60 |

## Pengamatan
- **Reproduksi sebagian.** Seen tereproduksi (S 0,789, paper 0,79, sedikit di atas B1a). Unseen **tidak** mencapai
  paper: U 0,619 dengan CI 0,604–0,636 tidak mencakup 0,66, dan lebih rendah dari bobot rilis (paired −0,024, CI di
  bawah 0). H 0,694 vs paper 0,72.
- Penurunan U hampir seluruhnya dari **Edema (−0,058 vs B1a)** dan **Fibrosis (−0,029)**; Pneumonia −0,008 dan
  Emphysema +0,001 praktis sama.
- **Kurva val** (AUROC seen): 0,673 (epoch 1) → 0,786 (epoch 23, terbaik) lalu datar 0,780–0,786 sampai epoch 39
  (lr turun ke 1e-6). best_epoch bukan 1 dan bukan maksimum; tidak ada tanda underfit/overfit kasar.
- Kemungkinan penyebab selisih U (tidak diuji): (1) citra 224 di-upsample ke 256, sementara kedua model lain (paper
  dan bobot rilis) dilatih dari citra 1024; (2) satu seed: U pada ZSL sensitif terhadap seed karena tidak ikut
  dioptimasi; (3) bobot rilis kemungkinan hasil random search hyperparameter paper (hlm. 8), sedangkan skrip rilis
  hanya satu set nilai. Pemilihan checkpoint di kode memakai AUROC seen val, jadi U tidak "dibantu" pemilihan model.
- Val–test S: 0,786 vs 0,789 (gap −0,003), wajar karena split acak bukan per pasien.

## Masalah & penyimpangan
- Training berhenti di epoch 36 karena bug kode Hayat (`get_eta` → `OverflowError` dari `datetime` setelah jeda
  panjang); di-patch (ETA "n/a") lalu dilanjutkan dengan `--resume-from last_epoch_checkpoint.pth.tar` untuk epoch
  36–39. State ReduceLROnPlateau tidak ikut tersimpan di checkpoint Hayat, tetapi lr sudah 1e-6 saat resume, jadi
  efeknya diabaikan; checkpoint terbaik (epoch 23) tidak berubah.
- Evaluasi test bawaan di akhir `train.py` OOM (batch 48 × 10 crop); metrik diambil dari `scripts/hayat_b1.py`
  (batch 4, hasil identik secara definisi).
- Log training di `log.txt` sudah difilter (ringkasan per epoch, tanpa baris progres per iterasi).
- Checkpoint belum di Kaggle Dataset (`checkpoint_link.txt` berisi path lokal).

## Implikasi untuk eksperimen berikutnya
- Untuk B2 (Fayyazi), pakai skrip dan patch yang sama dengan split per pasien kita; pembanding internal yang tepat
  untuk B2 adalah **B1b** (dilatih ulang di lingkungan yang sama), bukan angka paper. Selisih B1b → B2 = efek protokol.
- Saat menulis, angka paper Hayat (U 0,66) perlu disebut "tidak tereproduksi penuh dengan training ulang (U 0,62)".

## Catatan untuk laporan
- "Melatih ulang kode resmi Hayat dkk. pada split acak mereka menghasilkan S 0,789 / U 0,619 / H 0,694: performa seen
  sesuai paper (0,79), tetapi unseen 0,04 lebih rendah dari yang dilaporkan (0,66) dan 0,024 di bawah bobot rilis
  penulis (paired bootstrap, CI −0,035 sampai −0,012)."
- Kurva val dapat digambar dari `results/B1b_hayat_retrain_s1002/log.txt` (baris `val AUROC mean`).
