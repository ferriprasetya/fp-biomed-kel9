# T3: deskripsi temuan radiologis dari LLM

## Generation
- **LLM:** Claude Opus 5.5 (`claude-opus-5-5`) via Claude Code CLI 2.1.322, 22 Nov 2026. Disetujui tim (disampaikan Ferri, 22 Nov 2026).
- Input teks saja, tanpa citra. Satu proses baru per penyakit, di folder kosong; `{DISEASE}` = nama di `texts/T1/labels.json`.
- Prompt (verbatim dari `docs/plan/02_text_semantics.md` §6.2):

```
You are a board-certified radiologist.
List 5 radiographic findings that are directly VISIBLE on a frontal (PA/AP)
chest X-ray and indicate {DISEASE}.
Rules:
- One short sentence per finding.
- Describe only what is visible on the image (shape, location, density, borders).
- Do not mention symptoms, causes, treatment, or other imaging modalities.
- Do not mention the disease name in the sentences.
```

- Perintah (`CLAUDECODE` di-unset):

```
claude -p "<prompt>" --model claude-opus-5-5 --safe-mode --strict-mcp-config \
  --disable-slash-commands --tools "" --system-prompt "You are a board-certified radiologist." \
  --no-session-persistence --output-format stream-json --verbose
```

- Isolasi diuji sebelumnya dengan kontrol. Pada 14 run, metadata mencatat 0 tool, MCP, dan skill. Sisa konteks yang teramati pada uji isolasi: awalan
  "You are a Claude agent, built on Anthropic's Claude Agent SDK.", info environment, dan email user. Sampling tidak bisa diatur.
- Semua 14 panggilan sekali jalan, tanpa generate ulang. `raw.json` = jawaban apa adanya, hanya nomor urut yang dibuang.

## Alasan memilih LLM
Ditulis 22 Nov 2026, setelah teks dibuat; bukan hasil perbandingan antar-LLM.
- **Preseden:** Xplainer memakai LLM umum (ChatGPT) untuk membuat deskripsi, lalu memvalidasinya (Pellegrini dkk. hlm. 3).
- **Kendala:** tersedia bagi pembuat teks lewat Claude Code CLI; ID model dan perintah bisa dicatat.
- **Batas:** tidak diklaim lebih akurat dari LLM lain. Xplainer divalidasi radiolog, T3 tidak. Hasil T3 berlaku untuk satu LLM ini.
- Teks dibekukan sebelum ada run T3, jadi tidak disesuaikan dengan hasil T3.

## Alasan desain prompt
Pendekatan mengikuti Pellegrini dkk. 2023 (Xplainer; LLM mendeskripsikan observasi X-ray per patologi). Kata-kata prompt
adalah desain proyek ini.

| Bagian | Alasan |
|---|---|
| Peran radiolog | Gaya dan istilah; tidak diklaim menaikkan akurasi |
| Hanya yang terlihat di PA/AP | Model hanya menerima citra frontal |
| 5 kalimat, akhir 3–5; satu temuan per kalimat | Ada cadangan; mudah divalidasi dan di-encode |
| Tanpa gejala, penyebab, terapi, modalitas lain | Tidak terlihat di rontgen |
| Tanpa nama penyakit | Memisahkan kontribusi deskripsi dari nama label (T1) |

## Validasi
Aturan, sama untuk seen dan unseen:
1. Pertahankan jika terlihat di rontgen frontal dan didukung T2, referensi radiologi, atau Tabel 7 Xplainer (hlm. 11–12).
2. Tumpang tindih antarpenyakit bukan alasan membuang jika ciri itu didukung sumber. Istilah temuan boleh, diagnosis lain tidak.
3. Perbaiki/buang jika tidak didukung, sulit terlihat di rontgen biasa, atau berlaku untuk hampir semua opasitas.
4. Perbaikan tidak menambah temuan baru.

Pengusul: Claude (model yang sama dengan generator). Ferri menyetujui aturan dan daftar perubahan, termasuk Fibrosis 2 dan
Pleural_Thickening 2 dari pengecekan lanjutan (22 Nov 2026). **Tidak divalidasi radiolog.**
Nomor kalimat mengacu ke `raw.json`.

| Penyakit | Dibuang | Diperbaiki | Final |
|---|---|---|---|
| Atelectasis | 0 | 0 | 5 |
| Cardiomegaly | 1 (5: kabur, mengulang 1–2) | 0 | 4 |
| Effusion | 0 | 0 | 5 |
| Infiltration | 2 (3: khas Consolidation; 5: silhouette sign, terlalu umum) | 0 | 3 |
| Mass | 0 | 1 (3: hapus negasi air bronchogram) | 5 |
| Nodule | 1 (2: terlalu umum) | 0 | 4 |
| Pneumonia | 1 (3: silhouette sign, terlalu umum) | 4 (1, 2, 4, 5: hapus awalan bold) | 4 |
| Pneumothorax | 0 | 0 | 5 |
| Consolidation | 0 | 0 | 5 |
| Edema | 0 | 0 | 5 |
| Emphysema | 0 | 3 (1: kriteria rusuk; 2: hapus klausa costophrenic angle; 4: bahasa) | 5 |
| Fibrosis | 2 (2: honeycombing, 5: traction bronchiectasis; sumber yang ditemukan terutama CT) | 0 | 3 |
| Pleural_Thickening | 0 | 1 (2: hapus negasi meniscus) | 5 |
| Hernia | 0 | 0 | 5 |
| **Total** | **7** | **9** | **63** |

Sumber: Fleischner Society glossary 2024 (doi:10.1148/radiol.232558; entri terkait dibaca dari PDF), Xplainer Tabel 7,
Radiopaedia dan NIOSH B-reader syllabus (**baru dari ringkasan hasil pencarian**, buka halaman aslinya sebelum dikutip).

## Limitation
- Hasil E03 sudah diketahui saat validasi; teks tidak disesuaikan dengan AUROC atau cosine, tetapi validasi tidak blind.
- Tidak semua kalimat punya sumber langsung. Yang tidak ditemukan pada pencarian: Cardiomegaly 2, Fibrosis 4 di luar
  Xplainer, Pleural_Thickening 5. Cardiomegaly 3–4 hanya didukung sebagian.
- Pneumonia 1–2 mirip Consolidation; Infiltration 4 juga ciri Consolidation. "Infiltrate" disebut obsolete dan
  nonrecommended oleh Fleischner 2024, jadi T3 Infiltration kurang spesifik.
- Tanpa nama penyakit, T3 bisa kurang spesifik: di Xplainer, menambah indikasi patologi menaikkan AUC 77,00 → 84,35
  (CheXpert val, Tabel 3 hlm. 6).

## Encoding
`python -m common.encode_text T3` (PubMedBERT, mean pooling; torch 2.14.1 CPU, transformers 5.20.2). Encode ulang T1/T2 di
environment yang sama cocok dengan file yang ada (selisih maks 2e-7). Cosine antarkelas T3: min 0,976, mean 0,993, max 0,998
(T1 mean 0,946; T2 0,982). Teks tidak diubah setelah melihat angka ini.
