# fp-zsl-cxr — panduan agent

GZSL multi-label rontgen dada (ChestX-ray14): dilatih pada 10 label seen, diuji juga pada 4 unseen
(Pneumonia, Edema, Emphysema, Fibrosis). Citra → DenseNet-121 → proyeksi, dicocokkan (kosinus) dengan
embedding teks kelas 14 × 768 (PubMedBERT, mean pooling). Variabel utama: sumber teks T1 (nama label),
T2 (definisi ontologi), T3 (deskripsi LLM tervalidasi).

## Baca hanya dokumen yang relevan (`docs/`)
| Task | Baca |
|---|---|
| Hampir semua kode (struktur, kontrak I/O, `metrics.json`) | `06_repo_contracts.md` |
| `labels.py`, `dataset.py`, split, prapemrosesan | `01_data.md` |
| `texts/`, `encode_text.py`, embedding | `02_text_semantics.md` |
| `model.py`, `losses.py`, `train.py` | `03_model_training.md` |
| `evaluate.py`, bootstrap, baseline, Grad-CAM, analisis | `04_evaluation.md` |
| `configs/`, smoke test, matriks E01–E13 | `05_experiments.md` |
| Peran, jadwal, risiko | `07_team_schedule.md` |
| Mengubah keputusan desain, referensi | `08_decisions_refs.md` |
| Latar, hipotesis, kriteria sukses, laporan | `00_overview.md` |

Jangan membaca `../rencana_final_project.md` (dokumen asli, sudah dipecah ke `docs/`).

## Aturan keras
- Urutan 14 label hanya diimpor dari `common/labels.py`.
- Inductive ZSL: label/citra unseen tidak pernah dipakai di training maupun pemilihan model.
- Split resmi NIH per pasien + 10% pasien val; tidak boleh ada pasien bocor antarsplit.
- Pemilihan model: mAUROC seen di validation. Seed inti 42. Resolusi 224 × 224.
- `common/` dibekukan setelah Hari 1; setiap perubahan diumumkan, satu commit per perbaikan.
- Hasil run: `results/<run_id>/` (config.yaml, metrics.json, scores_val.npy, scores_test.npy, log.txt,
  checkpoint_link.txt); `run_id` mis. `E05_T3_bce_densenet121_s42`.
- Keputusan di `docs/08_decisions_refs.md` §16 hanya diubah atas kesepakatan tim (catat tanggal).
