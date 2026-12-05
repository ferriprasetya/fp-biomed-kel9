## 16. Keputusan yang Sudah Dikunci

| Keputusan | Nilai | Alasan |
|---|---|---|
| Unseen | Pneumonia, Edema, Emphysema, Fibrosis | Mengikuti Hayat dkk. (2021) agar protokol sejalan dengan literatur |
| Split | Resmi NIH per pasien + 10% pasien sebagai validation | Menghindari kebocoran pasien; konsisten dengan kritik terhadap paper acuan |
| Pemilihan model | mAUROC seen di validation | Tidak memakai informasi unseen (inductive ZSL ketat) |
| Encoder teks | PubMedBERT, mean pooling | Encoder biomedis; T1/T2/T3 dibandingkan dengan encoder yang sama |
| LLM untuk T3 | Ditentukan tim; dicatat di `texts/T3/README.md` | Kendala dan preseden, lihat `texts/T3/README.md`; tanpa perbandingan antar-LLM |
| Backbone utama | DenseNet-121 pretrained ImageNet | Standar rontgen dada (CheXNet) dan dipakai Hayat dkk. |
| Baseline Hayat | Direproduksi: B1 (kode & protokol paper), B2 (kode paper, split & pemilihan model kita) | Feedback dosen 3 Des: tanpa reproduksi, komparasi ambigu (efek protokol vs metode); sebelum 6 Des hanya dikutip |
| Resolusi | 224 × 224 | Komputasi; KAD 224 vs 512 hampir sama (§8.4) |
| Sumber citra | Mirror Kaggle `khanfashee/nih-chest-x-ray-14-224x224-resized`; split list dari `nih-chest-xrays/data` | Sudah 224 × 224, tidak perlu resize sendiri |
| Seed inti | 42 | Reprodusibilitas; angka 42 hanya konvensi |

Perubahan keputusan di atas harus disepakati tim dan dicatat di bagian ini beserta tanggalnya.

**Catatan perubahan**
- 21 Nov 2026 (v1.1): seluruh fondasi Hari 1 (repo, resize, split, dataset, model, loss, training, evaluasi inti, encoding teks, embedding T1) didelegasikan ke Ferri. Anggota lain mengerjakan persiapan jalur yang tidak bergantung pada `common/`, lalu menjalankan eksperimen masing-masing setelah smoke test.
- 21 Nov 2026 (v1.2): seluruh persiapan (teks T2, metrik sekunder, `merge_results.py`, `gradcam.py`, notebook kemiripan, baseline acak, semua config) juga dikerjakan Ferri. Fathur, Fayyazi, dan Seif hanya menjalankan eksperimen masing-masing (bagian 13.3).
- 22 Nov 2026 (v1.3): citra memakai mirror resize `khanfashee/nih-chest-x-ray-14-224x224-resized` (224 × 224, grayscale PNG, CC0), tidak resize sendiri. `train_val_list.txt` dan `test_list.txt` resmi disalin ke `splits/`.
- 22 Nov 2026 (v1.4, diputuskan Ferri; perlu konfirmasi tim saat M01; tabel di atas tidak berubah): (a) centering embedding kelas (kurangi rata-rata embedding seen) hanya ablasi E01c, **bukan** default, karena cos antarkelas T1/T2 0,95/0,98 dan dasar literaturnya tidak langsung (Hayat dkk. Tabel 3: pembentukan ruang teks lewat L_con menaikkan U 0,601 → 0,663); default berubah hanya jika E01c jauh lebih baik dan tim setuju. (b) Test set tetap test resmi penuh (termasuk ±39% No Finding, seperti Xplainer); ditambah `gzsl_at_k_findings` sebagai pembanding kasar Hayat dkk. (c) `zsl_mAUROC_U` dihitung dengan softmax atas logit dan menjadi metrik sekunder (tidak dilaporkan Hayat dkk.). (d) `checkpoint_link.txt` wajib URL Kaggle Dataset private `<run_id>`.
- 22 Nov 2026 (v1.5, diputuskan Ferri atas pertanyaan tim, berdasarkan review paper dan alasan teknis; nilai config tidak berubah): (a) istilah "config terbaik" diganti "config terpilih" dan aturannya ditulis di `05_experiments.md` §10.4 (sebelumnya hanya di skill `plan-experiment`). (b) Alasan setiap nilai config ditulis di `03_model_training.md` §8.4; kolom Alasan LLM T3, resolusi, dan seed di tabel dilengkapi. (c) Aturan seri dan arti "model terbaik" ditetapkan di §10.4. (d) E01c tetap ablasi; menggantikan klausa "default berubah hanya jika E01c jauh lebih baik" pada v1.4 (a).
- 6 Des 2026 (v1.6, disepakati tim setelah feedback dosen pada laporan progress 3 Des; tenggat resmi PPT + laporan maju ke **9 Des 2026 23:59 WIB**): (a) **Dibatalkan** (belum pernah dijalankan): E01c, E10–E11, E12, E13; keandalan cukup dilaporkan lewat bootstrap CI, variasi seed masuk Keterbatasan. A05 dan A07 dilebur ke bab Diskusi (R04). (b) **Ditambah** reproduksi baseline Hayat B1/B2 (baris "Baseline Hayat" di atas). (c) **Ditambah** eksperimen metode selain ZSL berbasis embedding (feedback dosen: proyek terlalu sederhana); metodenya **TBD** sampai studi literatur selesai. (d) E02 dan E06 tetap dijalankan agar matriks teks × loss lengkap; config terpilih dikunci setelah keduanya selesai (§10.4).

---

## 17. Referensi

1. Soysal, O. A., Guzel, M. S., Dikmen, M., & Bostanci, G. E. (2023). Common Thorax Diseases Recognition Using Zero-Shot Learning With Ontology in the Multi-Labeled ChestX-ray14 Data Set. *IEEE Access*, 11, 27883–27892. https://doi.org/10.1109/ACCESS.2023.3259062
2. Hayat, N., Lashen, H., & Shamout, F. E. (2021). Multi-Label Generalized Zero Shot Learning for the Classification of Disease in Chest Radiographs. *Proceedings of the 6th Machine Learning for Healthcare Conference (MLHC)*, PMLR 149, 461–477. https://proceedings.mlr.press/v149/hayat21a.html
3. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-Scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. *2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 3462–3471. https://doi.org/10.1109/CVPR.2017.369
4. Tiu, E., Talius, E., Patel, P., Langlotz, C. P., Ng, A. Y., & Rajpurkar, P. (2022). Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning. *Nature Biomedical Engineering*, 6(12), 1399–1406. https://doi.org/10.1038/s41551-022-00936-9
5. Zhang, X., Wu, C., Zhang, Y., Xie, W., & Wang, Y. (2023). Knowledge-enhanced visual-language pre-training on chest radiology images. *Nature Communications*, 14, 4542. https://doi.org/10.1038/s41467-023-40260-7
6. Pellegrini, C., Keicher, M., Özsoy, E., Jiraskova, P., Braren, R., & Navab, N. (2023). Xplainer: From X-Ray Observations to Explainable Zero-Shot Diagnosis. *Medical Image Computing and Computer Assisted Intervention – MICCAI 2023* (Part V), LNCS 14224, 420–429. Springer, Cham. https://doi.org/10.1007/978-3-031-43904-9_41
7. Ridnik, T., Ben-Baruch, E., Zamir, N., Noy, A., Friedman, I., Protter, M., & Zelnik-Manor, L. (2021). Asymmetric Loss For Multi-Label Classification. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 82–91. https://doi.org/10.1109/ICCV48922.2021.00015
8. Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2261–2269. https://doi.org/10.1109/CVPR.2017.243
9. He, K., dkk. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
10. Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. *ACM Transactions on Computing for Healthcare (HEALTH)*, 3(1), Article 2, 1–23. https://doi.org/10.1145/3458754
11. Lampert, C. H., Nickisch, H., & Harmeling, S. (2009). Learning to Detect Unseen Object Classes by Between-Class Attribute Transfer. *2009 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 951–958. https://doi.org/10.1109/CVPR.2009.5206594
12. Mahapatra, D., Yepes, A. J., Bozorgtabar, B., Roy, S., Ge, Z., & Reyes, M. (2025). Multi-Label Generalized Zero Shot Chest X-Ray Classification by Combining Image-Text Information With Feature Disentanglement. *IEEE Transactions on Medical Imaging*, 44(1), 31–43. https://doi.org/10.1109/TMI.2024.3429471
