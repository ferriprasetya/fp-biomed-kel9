---
name: review-paper
description: Review paper referensi dari file PDF di docs/papers/pdf/ menjadi docs/papers/<key>.md (ringkasan, setup, angka yang dikutip beserta halaman/tabel, perbedaan protokol dengan proyek ini, apa yang dipakai) dan perbarui indeks docs/papers/README.md. Pakai setiap kali user ingin mereview, merangkum, membedah, atau membandingkan paper/jurnal/artikel (mis. Hayat dkk., Soysal dkk., CheXzero), mengambil angka pembanding dari literatur, atau mengecek definisi metrik di paper — walaupun user tidak menyebut kata "review".
---

# review-paper

Argumen: `<nama file PDF atau kata kunci> [reviewer]`, mis. `hayat2021.pdf Ferri`.
Sumber **hanya** PDF lokal di `docs/papers/pdf/`. Jangan mengambil isi paper dari web/link, karena angka
dan kutipan harus bisa ditelusuri ke file yang sama oleh seluruh tim. PDF tidak ada → minta user menaruhnya
di `docs/papers/pdf/` lalu berhenti.

## Langkah
1. **Ekstrak teks per halaman**, agar setiap angka punya nomor halaman:
   `pdftotext -layout docs/papers/pdf/<file>.pdf /tmp/paper.txt` (halaman dipisah form feed `\f`;
   halaman ke-n = potongan ke-n). Baca bertahap (abstrak, metode, eksperimen, tabel hasil), jangan
   memuat semua sekaligus bila panjang. Tabel rusak di `-layout` → cek ulang tanpa `-layout` atau baca
   halaman PDF itu langsung.
2. **Key file**: `<penulispertama><tahun>_<2-3 kata kunci>` huruf kecil, mis. `hayat2021_ml-gzsl-cxr`.
   Ganti nama PDF menjadi `<key>.pdf` bila belum (beri tahu user). Review sudah ada → perbarui, jangan menimpa catatan manual tanpa konfirmasi.
3. **Konteks proyek** (untuk bagian perbandingan): `docs/plan/00_overview.md` (RQ), `01_data.md`
   (split, unseen), `04_evaluation.md` (metrik), `08_decisions_refs.md` (§16 keputusan, §17 nomor referensi).
   Baca hanya bagian yang dibutuhkan.
4. **Tulis** `docs/papers/<key>.md` dari `docs/papers/_template_review.md`. Aturan isi:
   - Setiap angka atau klaim penting diberi lokasi `(hlm. X, Tabel Y)`. Tidak ditemukan di PDF → tulis
     "tidak dilaporkan", jangan menebak dari ingatan tentang paper tersebut.
   - Angka disalin persis seperti di paper (skala, jumlah desimal); sebut setting-nya (ZSL/GZSL, split, k).
   - Bagian **Perbedaan protokol** paling penting: bandingkan split (per pasien atau tidak), label unseen,
     backbone, encoder teks, resolusi, pemilihan model, dan **definisi metrik** (mis. P/R/F1@k micro vs per
     citra, ikut citra No Finding atau tidak, AUROC ZSL dihitung bagaimana). Tandai yang membuat angka
     tidak sebanding langsung dengan hasil kita.
   - Kelemahan/kejanggalan paper ditulis netral dan berbasis bukti dari teks.
5. **Indeks** `docs/papers/README.md`: tambah/perbarui satu baris (append). Jika paper ada di §17
   `08_decisions_refs.md`, isi nomor ref-nya; jika belum, sarankan user menambahkannya (§17 boleh diubah,
   §16 tidak).
6. **Laporkan** 3–5 baris: inti paper, angka pembanding utama, perbedaan protokol yang paling berpengaruh,
   dan saran tindakan untuk proyek (mis. ubah definisi metrik, kutip angka tertentu). Jangan commit kecuali
   diminta; jika diminta: `docs: review <key> (<reviewer>)` tanpa trailer Co-Authored-By.
