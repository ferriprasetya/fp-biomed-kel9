# fp-zsl-cxr — panduan agent

GZSL multi-label rontgen dada (ChestX-ray14): dilatih pada 10 label seen, diuji juga pada 4 unseen
(Pneumonia, Edema, Emphysema, Fibrosis). Citra → DenseNet-121 → proyeksi, dicocokkan (cosine similarity) dengan
embedding teks kelas 14 × 768 (PubMedBERT, mean pooling). Variabel utama: sumber teks T1 (nama label),
T2 (definisi ontologi), T3 (deskripsi LLM tervalidasi).

## Baca hanya dokumen yang relevan (`docs/plan/`)
| Task | Baca |
|---|---|
| Hampir semua kode (struktur, kontrak I/O, `metrics.json`) | `06_repo_contracts.md` |
| `labels.py`, `dataset.py`, split, preprocessing | `01_data.md` |
| `texts/`, `encode_text.py`, embedding | `02_text_semantics.md` |
| `model.py`, `losses.py`, `train.py` | `03_model_training.md` |
| `evaluate.py`, bootstrap, baseline, Grad-CAM, analisis | `04_evaluation.md` |
| `configs/`, smoke test, matriks E01–E13 | `05_experiments.md` |
| Peran, jadwal, risiko | `07_team_schedule.md` |
| Status/progres task, siapa mengerjakan apa sekarang | `../tasks-checklist.md` |
| Mengubah keputusan desain, referensi | `08_decisions_refs.md` |
| N01 / metode selain ZSL (few-shot), hasil studi literatur X16 | `09_n01_metode_selain_zsl.md` |
| Latar, hipotesis, kriteria sukses, laporan | `00_overview.md` |
| Review paper, angka pembanding literatur, definisi metrik di paper | `../papers/` (indeks `README.md`) |

Jangan membaca `../rencana_final_project.md` (dokumen asli, sudah dipecah ke `docs/plan/`).

## Aturan keras
- Urutan 14 label hanya diimpor dari `common/labels.py`.
- Inductive ZSL: label/citra unseen tidak pernah dipakai di training maupun pemilihan model. Satu-satunya pengecualian: N01 (setting few-shot, §16 v1.7, `09_n01_metode_selain_zsl.md`).
- Split resmi NIH per pasien + 10% pasien val; tidak boleh ada pasien bocor antarsplit.
- Pemilihan model: mAUROC seen di validation. Seed inti 42. Resolusi 224 × 224.
- `common/` dibekukan setelah Hari 1; setiap perubahan diumumkan, satu commit per perbaikan.
- Hasil run: `results/<run_id>/` (config.yaml, metrics.json, scores_val.npy, scores_test.npy, log.txt,
  checkpoint_link.txt); `run_id` mis. `E05_T3_bce_densenet121_s42`.
- Keputusan di `docs/plan/08_decisions_refs.md` §16 hanya diubah atas kesepakatan tim (catat tanggal).
- Jangan commit kecuali diminta user. Jika commit, pesan commit tanpa trailer `Co-Authored-By` atau atribusi AI apa pun.
- Bahasa: Indonesia untuk prosa, tetapi istilah teknis, nama metrik/metode, identifier, dan kalimat yang lazim dalam bahasa Inggris tetap ditulis dalam bahasa Inggris (mis. cosine similarity, upper bound, early stopping, attention map). Jangan memaksakan terjemahan. Berlaku untuk kode, komentar, dokumen, skill, dan pesan commit.

## Skill (pilih otomatis sesuai niat user; ada di `.claude/skills/`, symlink `.agents/skills/`)
| User ingin… | Skill |
|---|---|
| Membuat/menyiapkan/merancang eksperimen, membuat config run, menentukan hipotesis | `plan-experiment` |
| Mencatat/menganalisis hasil run yang selesai (termasuk gagal/smoke), update `summary.md` | `analyze-result` |
| Mereview/merangkum paper dari PDF di `docs/papers/pdf/`, mengambil angka pembanding literatur | `review-paper` |

Setiap run wajib berakhir dengan `analyze-result`; hasil tercatat di `docs/experiments/<run_id>/result.md`
dan satu baris di `docs/experiments/summary.md`, dengan nama pelaksana.

Status task ada di `docs/tasks-checklist.md` (rencana detail tetap di `07_team_schedule.md`). Kedua skill
memperbarui baris eksperimennya; task non-eksperimen yang selesai juga diperbarui di sana (kolom Status/Notes).
