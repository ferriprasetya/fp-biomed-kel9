---
name: plan-experiment
description: Siapkan eksperimen baru sebelum training — tentukan tujuan/hipotesis/pembanding dari docs, turunkan config dari base.yaml, dan buat kerangka docs/experiments/<run_id>/result.md. Pakai saat user ingin membuat, menyiapkan, atau merancang eksperimen/run (E01–E13 atau eksperimen tambahan).
---

# plan-experiment

Argumen: `<ID eksperimen> [pelaksana]`, mis. `E12 Seif`. Tanpa ID → eksperimen tambahan.
Agnostik: jangan berasumsi isi eksperimen; selalu baca dari dokumen.

## Langkah
1. **Identitas.** Cari baris ID di tabel `docs/plan/05_experiments.md` (backbone, teks, loss, seed,
   prioritas, pemilik). ID tidak ada → tanya user: tujuan, variabel yang diubah, run pembanding.
   Pelaksana belum diberikan → tanya user (jangan menebak dari `git config`).
2. **Tujuan.** Baca `docs/plan/00_overview.md`: petakan ke RQ dan hipotesis terkait, serta kriteria suksesnya.
3. **Ketergantungan.** Baca `docs/experiments/summary.md` (hanya file ini, bukan `result.md` lain):
   - isi nilai "teks/loss/config terpilih" (dulu "terbaik"; aturan §10.4 di `05_experiments.md`) = run dengan **val mAUROC_S** tertinggi
     di antara E01–E06 berstatus `selesai` (bukan nilai test). Keenamnya belum `selesai` → hentikan dan laporkan.
   - pilih run pembanding: run yang berbeda tepat satu variabel dari eksperimen ini (mis. E03 ↔ E01).
4. **Config.** Turunkan dari `configs/base.yaml` ke `configs/<pelaksana_lowercase>/<run_id>.yaml` (run_id: langkah 6); ubah hanya
   field yang berbeda. Jika config sudah ada, jangan timpa — tampilkan selisihnya dan tanya user.
   Key/nilai baru wajib punya alasan di `docs/plan/03_model_training.md` §8.4.
   `base.yaml` belum ada → hentikan dan laporkan.
5. **Cek aturan keras** (lihat `CLAUDE.md`): label/citra unseen tidak masuk training atau pemilihan
   model, pemilihan model = val mAUROC_S, resolusi 224, seed 42 kecuali E10–E11. Laporkan pelanggaran, jangan diam-diam membetulkan.
6. **run_id** = `<ID>_<teks>_<loss>_<backbone>_s<seed>` huruf kecil kecuali ID/teks, mis. `E05_T3_bce_densenet121_s42`.
7. **Kerangka hasil.** Buat `docs/experiments/<run_id>/result.md` dari `docs/experiments/_template_result.md`:
   isi tabel metadata (tanpa commit/lingkungan/checkpoint), **Tujuan / hipotesis** (tulis ekspektasi
   arah perubahan metrik secara konkret, sebelum hasil ada), dan **Perubahan vs run pembanding**.
   Bagian hasil dibiarkan kosong. Jangan sentuh `summary.md`.
8. **Checklist** `docs/tasks-checklist.md` (jangan baca `07_team_schedule.md` kecuali perlu detail Ref):
   - cari baris `X` untuk ID ini → Status `doing`, Notes `run_id: <run_id>`; tidak ada → tambah baris baru
     di akhir kelompok Eksperimen (ID `X` berikutnya, Ref `—`).
   - cek prasyarat: E01–E09 butuh M01 `done`; E10–E12 butuh X01–X06 `done`. Belum → peringatkan user
     (jangan memblokir).
9. **Laporkan** ke user: run_id, path config, perintah `python -m common.train --config configs/<nama>/<run_id>.yaml`,
   dan hipotesis yang dicatat. Jangan commit kecuali diminta (tanpa trailer Co-Authored-By).
