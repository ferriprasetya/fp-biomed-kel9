---
name: analyze-result
description: Analisis dan catat hasil run yang sudah selesai — validasi results/<run_id>/, bandingkan dengan tujuan/hipotesis dan run pembanding, isi docs/experiments/<run_id>/result.md, dan tambahkan satu baris ke docs/experiments/summary.md. Pakai setelah training/evaluasi selesai (termasuk run gagal dan smoke test), atau saat user ingin menganalisis/mencatat hasil eksperimen.
---

# analyze-result

Argumen: `<run_id> [pelaksana]`, mis. `E05_T3_bce_densenet121_s42 Ferri`.
Angka **hanya** dari `results/<run_id>/metrics.json` dan `config.yaml`. Jangan mengarang atau membulatkan ulang.

## Langkah
1. **Validasi** `results/<run_id>/`: config.yaml, metrics.json, scores_val.npy, scores_test.npy, log.txt,
   checkpoint_link.txt. Jika `scripts/check_run.py` ada, jalankan itu. Kunci `metrics.json` mengikuti
   contoh di `docs/plan/06_repo_contracts.md` §12.3. Ada yang hilang → status `gagal`, catat apa yang hilang,
   tetap lanjut mencatat (jangan mengisi angka yang tidak ada). Run 1 epoch/subset → status `smoke`.
2. **Konteks.**
   - `docs/experiments/<run_id>/result.md` ada (dari `plan-experiment`) → pakai Tujuan, hipotesis, pembanding di sana.
   - Tidak ada → buat dari `docs/experiments/_template_result.md`; ambil tujuan dari baris ID di
     `docs/plan/05_experiments.md` dan RQ di `docs/plan/00_overview.md`; tulis di bagian hipotesis
     "(dicatat setelah hasil — bukan pre-registration)".
   - Pelaksana belum diketahui dari argumen/result.md → tanya user.
   - Pembanding: baca barisnya di `docs/experiments/summary.md` saja (bukan `result.md` lain).
     Juga ambil baris E09 (lower bound) dan E08 (upper bound) bila ada.
3. **Isi metadata** yang belum: tanggal hari ini, `git rev-parse --short HEAD` (+ `dirty` bila
   `git status --porcelain` tidak kosong), best_epoch, train_time_min, isi checkpoint_link.txt.
4. **Analisis** (isi bagian Pengamatan, berbasis tujuan):
   - Hipotesis: **didukung / tidak didukung / tidak konklusif**, dengan angka.
   - Selisih mAUROC_S, mAUROC_U, H vs pembanding. Signifikansi: pakai paired bootstrap dari
     `metrics.json` jika ada; kalau tidak, hanya nyatakan apakah CI 95% overlap dan sebut bahwa itu uji
     lemah. CI overlap → jangan klaim "lebih baik".
   - Label unseen dengan perubahan terbesar; posisi H relatif terhadap E09 dan E08.
   - Red flags: mAUROC_U ≈ 0,5 (tidak lebih baik dari acak), best_epoch = 1 atau = epoch maksimum,
     val dan test mAUROC_S berselisih > 0,03, error/NaN di log.txt (cukup grep `error|nan|warn` dari `log.txt`, jangan baca seluruhnya),
     `checkpoint_link.txt` masih berisi path `/kaggle/working` (harus URL Kaggle Dataset `<run_id>`; smoke dikecualikan).
5. **Implikasi** dan **Catatan untuk laporan**: keputusan konkret untuk run berikutnya (mis. teks/loss
   mana yang dipakai E10–E13, mengikuti config terpilih di `05_experiments.md` §10.4, bukan nilai test) dan 1–2 kalimat siap kutip.
6. **summary.md**: tambahkan **satu baris** di akhir tabel (append; jangan membaca folder lain). Jika
   `run_id` sudah ada, ganti baris itu saja. Kolom temuan ≤ 1 kalimat, diambil dari Implikasi.
7. **Checklist** `docs/tasks-checklist.md`:
   - baris `X` run ini → `done` (status `selesai`), `blocked` (status `gagal`, sebut penyebab), atau tetap
     `doing` (smoke); Notes = `run_id` + link `docs/experiments/<run_id>/result.md`.
   - cek baris `A`/`M` yang menyebut eksperimen ini (mis. A01, M02 menunggu X01–X09). Jika semua
     prasyarat di kolom Task-nya sudah `done`, beri tahu user bahwa task itu siap dikerjakan atau
     dicentang. Tandai `done` hanya jika kriterianya terverifikasi dari file; jangan menandai task
     orang lain berdasarkan dugaan.
8. **Laporkan** ke user ringkasan 3–5 baris: hipotesis didukung atau tidak, angka kunci, red flags,
   saran berikutnya. Jangan commit kecuali diminta; jika diminta: `exp: <run_id> (<pelaksana>)` tanpa trailer Co-Authored-By.
