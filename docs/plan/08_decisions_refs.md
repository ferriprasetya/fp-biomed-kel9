## 16. Keputusan yang Sudah Dikunci

| Keputusan | Nilai | Alasan |
|---|---|---|
| Unseen | Pneumonia, Edema, Emphysema, Fibrosis | Mengikuti Hayat dkk. (2021) agar protokol sejalan dengan literatur |
| Split | Resmi NIH per pasien + 10% pasien sebagai validation | Menghindari kebocoran pasien; konsisten dengan kritik terhadap paper acuan |
| Pemilihan model | mAUROC seen di validation | Tidak memakai informasi unseen (inductive ZSL ketat) |
| Encoder teks | PubMedBERT, mean pooling | Encoder biomedis; T1/T2/T3 dibandingkan dengan encoder yang sama |
| LLM untuk T3 | Ditentukan tim; dicatat di `texts/T3/README.md` | — |
| Backbone utama | DenseNet-121 pretrained ImageNet | Standar rontgen dada (CheXNet) dan dipakai Hayat dkk. |
| Baseline Hayat | Dikutip, tidak dijalankan ulang | Hemat waktu; angka sebagai acuan kisaran |
| Resolusi | 224 × 224 | Komputasi |
| Sumber citra | Mirror Kaggle `khanfashee/nih-chest-x-ray-14-224x224-resized`; split list dari `nih-chest-xrays/data` | Sudah 224 × 224, tidak perlu resize sendiri |
| Seed inti | 42 | Reprodusibilitas |

Perubahan keputusan di atas harus disepakati tim dan dicatat di bagian ini beserta tanggalnya.

**Catatan perubahan**
- 21 Nov 2026 (v1.1): seluruh fondasi Hari 1 (repo, resize, split, dataset, model, loss, training, evaluasi inti, encoding teks, embedding T1) didelegasikan ke Ferri. Anggota lain mengerjakan persiapan jalur yang tidak bergantung pada `common/`, lalu menjalankan eksperimen masing-masing setelah smoke test.
- 21 Nov 2026 (v1.2): seluruh persiapan (teks T2, metrik sekunder, `merge_results.py`, `gradcam.py`, notebook kemiripan, baseline acak, semua config) juga dikerjakan Ferri. Fathur, Fayyazi, dan Seif hanya menjalankan eksperimen masing-masing (bagian 13.3).
- 22 Nov 2026 (v1.3): citra memakai mirror resize `khanfashee/nih-chest-x-ray-14-224x224-resized` (224 × 224, grayscale PNG, CC0), tidak resize sendiri. `train_val_list.txt` dan `test_list.txt` resmi disalin ke `splits/`.

---

## 17. Referensi

1. Soysal, O. A., Guzel, M. S., Dikmen, M., & Bostanci, G. E. (2023). Common Thorax Diseases Recognition Using Zero-Shot Learning With Ontology in the Multi-Labeled ChestX-ray14 Data Set. *IEEE Access*, 11, 27883–27892.
2. Hayat, N., Lashen, H., & Shamout, F. E. (2021). Multi-Label Generalized Zero Shot Learning for the Classification of Disease in Chest Radiographs. *Proceedings of MLHC*, PMLR 149, 461–477. https://arxiv.org/abs/2107.06563
3. Wang, X., dkk. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. *CVPR*.
4. Tiu, E., dkk. (2022). Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning (CheXzero). *Nature Biomedical Engineering*.
5. Zhang, X., dkk. (2023). Knowledge-enhanced visual-language pre-training on chest radiology images (KAD). *Nature Communications*.
6. Pellegrini, C., dkk. (2023). Xplainer: From X-Ray Observations to Explainable Zero-Shot Diagnosis. *MICCAI*.
7. Ridnik, T., dkk. (2021). Asymmetric Loss for Multi-Label Classification. *ICCV*.
8. Huang, G., dkk. (2017). Densely Connected Convolutional Networks. *CVPR*.
9. He, K., dkk. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
10. Gu, Y., dkk. (2021). Domain-Specific Language Model Pretraining for Biomedical NLP (PubMedBERT). *ACM Transactions on Computing for Healthcare*.
11. Lampert, C. H., Nickisch, H., & Harmeling, S. (2009). Learning to detect unseen object classes by between-class attribute transfer (DAP). *CVPR*.
