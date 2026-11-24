# Zero-Shot Learning Multi-Label pada ChestX-ray14 dengan Representasi Semantik dari Teks Klinis



Final Project mata kuliah Komputasi Biomedik — Kelompok 9, Institut Teknologi Sepuluh Nopember.

> **Status:** dalam pengembangan. Rencana dan protokol sudah final, sedangkan kode dan hasil
> masih dibangun. Tabel hasil akan muncul di [`docs/experiments/summary.md`](docs/experiments/summary.md).

## Ringkasan

Model supervised hanya mengenali penyakit yang ada di data latih. Proyek ini menguji pendekatan
**Generalized Zero-Shot Learning (GZSL)**: model dilatih pada **10 penyakit seen** di ChestX-ray14, lalu
diuji juga pada **4 penyakit unseen** (Pneumonia, Edema, Emphysema, Fibrosis) yang tidak pernah muncul
saat training. Penyakit dikenali lewat deskripsi teksnya, bukan lewat contoh citra.

```
citra rontgen ─► DenseNet-121 ─► proyeksi ─┐
                                            ├─ cosine similarity ─► skor 14 penyakit
teks penyakit ─► PubMedBERT (mean pool) ────┘   (embedding kelas 14 × 768)
```

Variabel utama yang diuji adalah **sumber teks** yang mendeskripsikan setiap penyakit:

| Kode | Sumber teks |
|---|---|
| T1 | Nama label saja (baseline) |
| T2 | Definisi ontologi klinis (Disease Ontology / RadLex / MeSH) |
| T3 | Deskripsi temuan radiologis dari LLM, divalidasi terhadap ontologi |

### Pertanyaan penelitian
- **RQ1:** Apakah teks klinis (T2, T3) menghasilkan kinerja zero-shot yang lebih baik pada penyakit unseen dibanding nama label (T1)?
- **RQ2:** Apakah Asymmetric Loss (ASL) lebih baik dari BCE?
- **RQ3:** Seberapa besar pengaruh backbone (DenseNet-121 vs ResNet50)?
- **RQ4:** Seberapa jauh hasil zero-shot dari upper bound supervised?

### Protokol evaluasi
- Split resmi NIH **per pasien**, ditambah 10% pasien sebagai validation. Tidak ada pasien yang muncul di lebih dari satu split.
- **Inductive ZSL:** label dan citra unseen tidak dipakai di training maupun pemilihan model.
- Model dipilih berdasarkan mAUROC seen di **validation**, bukan di test.
- Metrik: AUROC per penyakit, mAUROC seen/unseen, harmonic mean (H), P/R/F1@k, dan mAP, semuanya dengan bootstrap CI 95%.
- Pembanding: baseline acak (lower bound) dan model supervised 14 label (upper bound).

Protokol seen/unseen mengikuti Hayat dkk. (MLHC 2021). Proyek ini sekaligus memperbaiki kelemahan
protokol Soysal dkk. (IEEE Access 2023). Proyek ini **tidak** mengklaim model baru atau state-of-the-art.
Rincian lengkapnya ada di [`docs/plan/00_overview.md`](docs/plan/00_overview.md).

## Struktur repo

```
common/        kode inti: labels, dataset, model, losses, train, evaluate, encode_text
configs/       base.yaml + configs/<anggota>/<run_id>.yaml (satu file per eksperimen)
splits/        train.csv, val.csv, test.csv (per pasien)
texts/         T1/, T2/, T3/: teks kelas beserta sumber dan prompt LLM
embeddings/    class_emb_T{1,2,3}.pt (14 × 768)
results/       results/<run_id>/: config, metrics.json, skor, log, tautan checkpoint
scripts/       merge_results.py, gradcam.py, random_baseline.py
notebooks/     notebooks/<anggota>/
docs/plan/         rencana dan protokol (dipecah per topik)
docs/experiments/  catatan hasil per run + summary.md
```

Kontrak I/O antarbagian dan format `metrics.json` dijelaskan di
[`docs/plan/06_repo_contracts.md`](docs/plan/06_repo_contracts.md).

## Menjalankan

**Data.** Citra ChestX-ray14 tidak disimpan di repo.
- Dataset yang dipakai (224 × 224, grayscale PNG): https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized
- Dataset asli (1024 × 1024, sumber split list resmi): https://www.kaggle.com/datasets/nih-chest-xrays/data

`train_val_list.txt` dan `test_list.txt` resmi sudah ada di `splits/`. Folder `data/` dan checkpoint
sudah di-ignore oleh git.

```bash
pip install -r requirements.txt
python -m common.train --config configs/<anggota>/<run_id>.yaml
```

Sebelum run penuh, wajib menjalankan smoke test dulu (subset 2%, 1 epoch). Lihat
[`docs/plan/05_experiments.md`](docs/plan/05_experiments.md).

**Tabel gabungan** (tanpa GPU, setelah `git pull`; skrip memeriksa kelengkapan dan konsistensi tiap run):

```bash
python scripts/merge_results.py   # → results/summary.csv
```

Run "DITOLAK" tidak masuk tabel; "PERINGATAN" perlu dicek pemilik run. `summary.csv` dijalankan dan di-commit Fathur.

**Grad-CAM** (CPU cukup; 4 label unseen × `--n` citra positif dari split test):

```bash
python scripts/gradcam.py --config configs/fathur/E01_T1_bce_densenet121_s42.yaml \
    --ckpt checkpoints/E01_T1_bce_densenet121_s42/best.pt [--n 5] [--image_dir data/images-224]
# → results/<run_id>/gradcam/<Label>.png + scores.csv
```

Di Kaggle `--image_dir` boleh dikosongkan (dicari otomatis). Di lokal, checkpoint dan citra bisa diunduh lewat
Kaggle CLI ke `data/` dan `checkpoints/` (keduanya di-ignore git).

## Untuk anggota tim

1. Baca bagian tugasmu di [`docs/plan/07_team_schedule.md`](docs/plan/07_team_schedule.md). Eksperimen
   milik tiap anggota tercantum di matriks E01–E13 di `docs/plan/05_experiments.md`.
2. Mulai run hanya setelah Ferri mengumumkan **"fondasi siap"**.
3. Pakai config di `configs/<namamu>/`. Jangan mengubah `common/` tanpa mengumumkannya ke tim.
4. Setelah run selesai, catat hasilnya di `docs/experiments/<run_id>/result.md` dan tambahkan satu
   baris ke `docs/experiments/summary.md` (template: `docs/experiments/_template_result.md`).
   Nama pelaksana wajib dicantumkan.

**Memakai AI agent.** `CLAUDE.md` (symlink `AGENTS.md`) berisi aturan proyek untuk agent. Ada dua skill
di `.claude/skills/` (symlink `.agents/skills/`):
- `plan-experiment`: menyiapkan config, hipotesis, dan pembanding sebelum training.
- `analyze-result`: menganalisis hasil run, lalu mengisi `result.md` dan `summary.md`.

## Tim

| Anggota | Peran |
|---|---|
| Ferri Adi Prasetya | Fondasi (data, kode, teks, embedding, config), eksperimen T3 (E05–E06) |
| Muhammad Fathur Aziz | Eksperimen T1 (E01–E02) |
| Mohammad Akmal Fayyazi | Eksperimen T2 (E03–E04), encoder CXR-BERT (E13) |
| Seifeldein Akbar | Baseline & backbone (E07–E09, E12), Grad-CAM |

## Referensi utama
- Hayat, N., Lashen, H., & Shamout, F. E. (2021). Multi-Label Generalized Zero Shot Learning for the Classification of Disease in Chest Radiographs. *MLHC*, PMLR 149. [arXiv:2107.06563](https://arxiv.org/abs/2107.06563)
- Soysal, O. A., Guzel, M. S., Dikmen, M., & Bostanci, G. E. (2023). Common Thorax Diseases Recognition Using Zero-Shot Learning With Ontology in the Multi-Labeled ChestX-ray14 Data Set. *IEEE Access*, 11.
- Wang, X., dkk. (2017). ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. *CVPR*.

Daftar lengkapnya ada di [`docs/plan/08_decisions_refs.md`](docs/plan/08_decisions_refs.md).
