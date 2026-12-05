# Paper referensi

PDF asli di `pdf/` (nama file = `<key>.pdf`), review di `<key>.md` (template `_template_review.md`).
Review dibuat dengan skill `review-paper`, hanya dari PDF lokal (bukan link), dan setiap angka diberi
lokasi halaman/tabel. Daftar sitasi lengkap tetap di `docs/plan/08_decisions_refs.md` §17.

| Key | Paper | Ref §17 | Review | Reviewer | Status |
|---|---|---|---|---|---|
| soysal2023_zsl-ontology-cxr | Soysal dkk. (2023), ZSL + ontologi DBpedia pada ChestX-ray14, IEEE Access | 1 | [review](soysal2023_zsl-ontology-cxr.md) | Ferri | selesai |
| hayat2021_ml-gzsl-cxr | Hayat dkk. (2021), CXR-ML-GZSL (BioBERT + DenseNet-121, 10 seen / 4 unseen), MLHC (PMLR 149) | 2 | [review](hayat2021_ml-gzsl-cxr.md) | Ferri | selesai |
| mahapatra2025_ml-gzsl-disentangle | Mahapatra dkk. (2025), ML-GZSL berbasis feature disentanglement + WGAN-GP + kamus citra-teks (7 seen / 7 unseen), IEEE TMI | 12 | [review](mahapatra2025_ml-gzsl-disentangle.md) | Ferri | selesai |
| wang2017_chestxray8 | Wang dkk. (2017), ChestX-ray8 (108.948 citra, 8 kelas, pelabelan NLP & benchmark weakly-supervised), CVPR | 3 | [review](wang2017_chestxray8.md) | Ferri | selesai |
| tiu2022_chexzero | Tiu dkk. (2022), CheXzero (self-supervised contrastive CLIP pada MIMIC-CXR, evaluasi zero-shot CheXpert & PadChest), Nature Biomedical Engineering | 4 | [review](tiu2022_chexzero.md) | Ferri | selesai |
| zhang2023_kad-cxr | Zhang dkk. (2023), KAD (vision-language pre-training MIMIC-CXR + UMLS knowledge graph + Disease Query Network), Nature Communications | 5 | [review](zhang2023_kad-cxr.md) | Ferri | selesai |
| pellegrini2023_xplainer | Pellegrini dkk. (2023), Xplainer (BioViL + contrastive observation-based prompting dari ChatGPT + validasi radiolog, evaluasi CheXpert & ChestX-ray14), MICCAI 2023 (LNCS 14224) | 6 | [review](pellegrini2023_xplainer.md) | Ferri | selesai |
| ridnik2021_asl-multilabel | Ridnik dkk. (2021), Asymmetric Loss (ASL) untuk klasifikasi multi-label (asymmetric focusing + probability shifting, default γ+=0, γ-=4, m=0,05), ICCV 2021 | 7 | [review](ridnik2021_asl-multilabel.md) | Ferri | selesai |
| huang2017_densenet | Huang dkk. (2017), DenseNet (dense connectivity via concatenation, DenseNet-BC & DenseNet-121 sebagai backbone utama), CVPR 2017 | 8 | [review](huang2017_densenet.md) | Ferri | selesai |
| gu2021_pubmedbert | Gu dkk. (2021), PubMedBERT (pretraining from scratch in-domain PubMed + BLURB benchmark, encoder teks utama), ACM HEALTH | 10 | [review](gu2021_pubmedbert.md) | Ferri | selesai |
| lampert2009_dap-zsl | Lampert dkk. (2009), DAP/IAP & Animals with Attributes (fondasi ZSL berbasis transfer atribut antarkelas), CVPR 2009 | 11 | [review](lampert2009_dap-zsl.md) | Ferri | selesai |
| montalvo2026_metachest-gfsl | Montalvo-Lezama & Fuentes-Pineda (2026), MetaChest (GFSL multi-label pada 479.215 CXR gabungan 4 dataset; BatchBased vs ProtoNet-ML, studi resolusi & arsitektur), Visual Computing for Industry, Biomedicine, and Art | 13 | [review](montalvo2026_metachest-gfsl.md) | Ferri | selesai |
| ma2023_foundation-ark | Ma dkk. (2023), Foundation Ark (cyclic pretraining multi-dataset CXR + student-teacher EMA, Swin-B, fine-tuning/linear probing & gender bias), MICCAI 2023, LNCS 14220 (PDF arXiv:2310.09507) | 15 | [review](ma2023_foundation-ark.md) | Ferri | selesai |
| marikkar2023_lt-vit-cxr | Marikkar dkk. (2023), LT-ViT (ViT-S + auxiliary label tokens one-way cross-attention, supervised multi-label NIH-CXR14 & CheXpert), IEEE ICIP 2023 (PDF arXiv:2311.07263) | 16 | [review](marikkar2023_lt-vit-cxr.md) | Ferri | selesai |
| xiao2023_mae-thorax-cxr | Xiao dkk. (2023), Medical MAE (self-supervised MAE pre-training 90% masking untuk vanilla ViT vs DenseNet-121 pada ChestX-ray14, CheXpert, COVIDx + Grad-CAM localization), WACV 2023 | 14 | [review](xiao2023_mae-thorax-cxr.md) | Ferri | selesai |
