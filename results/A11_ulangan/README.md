# A11 — Ulangan run dengan seed yang sama di mesin berbeda

Pada 23 Des 2026, dua run dijalankan di dua tempat sekaligus supaya tidak bergantung pada satu antrean GPU. Aturan yang
ditetapkan sebelum hasilnya terlihat: **yang dipakai adalah yang selesai lebih dulu**, bukan yang nilainya lebih baik.
Folder ini menyimpan ulangan yang tidak dipakai. Ulangan tidak masuk rata-rata 3 seed.

| Run | Lingkungan | Status | Selesai | Ep. terbaik | val S | S | U | H |
|---|---|---|---|---:|---:|---:|---:|---:|
| E02 s44 | RTX 4060 (laptop) | dipakai | 22.36 | 7 | 0,8347 | 0,7858 | 0,6267 | 0,6973 |
| E02 s44 | Kaggle T4 | ulangan | 23.22 | 7 | 0,8280 | 0,7856 | 0,6267 | 0,6972 |
| F1 s43 | Kaggle T4 | dipakai | 23.22 | 7 | 0,8245 | 0,7754 | 0,5996 | 0,6762 |
| F1 s43 | RTX 4060 (laptop) | ulangan | 23.32 | 6 | 0,8291 | 0,7762 | 0,6101 | 0,6832 |

Seed yang sama tidak menjamin hasil identik antar-mesin (GPU, versi PyTorch, dan jumlah worker berbeda). Untuk F1 s43,
selisih U 0,0105 cukup untuk mengubah kesimpulan: nilai yang dipakai berada di bawah semua seed E02 (U 0,607–0,627),
sedangkan ulangannya berada di dalam rentang itu. Karena itu, laporan tidak menyatakan F1 terpisah dari E02 secara kokoh.
