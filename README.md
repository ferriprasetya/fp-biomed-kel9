# Does Richer Clinical Text Help Under Frozen Mean-Pooled Embeddings?

**Multi-Label Generalized Zero-Shot Chest X-Ray Classification Under a Patient-Level Protocol**

> Final Project Biomedical Engineering — Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.  
> **Paper:** [`final_report.pdf`](final_report.pdf) · **LaTeX Source:** [`final_report.tex`](final_report.tex) · **Method Comparison:** [`docs/report/R06_method_comparison.md`](docs/report/R06_method_comparison.md)

---

## Overview

Supervised thoracic disease models on ChestX-ray14 require large labeled datasets for every new pathology. This repository implements a controlled empirical study of **multi-label Generalized Zero-Shot Learning (GZSL)** on **ChestX-ray14** (10 seen diseases, 4 unseen diseases: *Pneumonia*, *Edema*, *Emphysema*, *Fibrosis*) in a **label-only** setting (no radiology reports required).

```text
CXR image (224×224) ─► DenseNet-121 (trained) ─► MLP (1024→512→768) ─► v (L2) ─┐
                                                                                 ├─ cos(v, t_c)/τ + b ─► 14 logits
Class text (T1/T2/T3) ─► PubMedBERT (frozen, mean pool + L2) ──► T (14×768) ────┘   (τ = 0.07)
```

We compare three class semantic text sources under a fixed frozen, uncentered mean-pooled **PubMedBERT** encoder, fixed backbone, and strict **patient-level inductive protocol**:

| Code | Class Text Source | Mean Off-Diagonal Cosine |
|---|---|---:|
| **T1** | Normalized clinical label names (baseline) | 0.946 |
| **T2** | Verbatim ontology definitions (Disease Ontology, MeSH, NCIt, HPO) | 0.982 |
| **T3** | LLM-generated (Claude Opus 5.5) radiographic finding descriptions, author-validated without a radiologist | 0.993 |

### Protocol Highlights
- **Official NIH patient-level split** (24,739 train / 2,753 val / 2,797 test patients; 516 train/val patients with only unseen labels removed by the inductive filter).
- **Strict inductive model selection:** checkpoints and configurations are selected solely by **seen-class validation mAUROC**—no unseen labels or images are used in training, early stopping, or selection.
- **Bounds & baselines:** uniform random lower bound (`E09`), BCE-trained 14-class supervised upper bound (`E08`), descriptive reproduction of Hayat et al. (MLHC 2021) under both their random split (`B1a`/`B1b`) and our patient-level test split (`B2`), plus a separate **generalized few-shot** extension (`N01a`/`N01b`/`N01c`, $k \in \{1, 5, 10, 20, 50\}$) on a frozen ZSL backbone.

---

## Key Findings

1. **Richer clinical text does not consistently improve unseen AUROC under frozen uncentered mean-pooled PubMedBERT (RQ1):** The seen-validation selected configuration is **E02 (T1 + ASL)**, achieving **Seen AUROC 0.787**, **Unseen AUROC 0.621** `[0.612–0.632]`, and **H 0.694** on the official test set. Under ASL, both T2 (`-0.059`) and T3 (`-0.041`) underperform T1 on unseen AUROC, and longer text degrades *seen*-class AUROC across every pair (`-0.007` to `-0.056`). This reflects severe **representation anisotropy** (T3 off-diagonal cosine up to `0.998`, $\approx 5.1^\circ$ separation) rather than a general refutation of clinical text.
2. **Asymmetric Loss (ASL) consistently outperforms BCE (RQ2):** Across all three text sources, ASL improves seen AUROC by `+0.061` to `+0.080` and unseen AUROC by `+0.058` (T1), `+0.025` (T2), and `+0.009` borderline (T3).
3. **DenseNet-121 outperforms ResNet50 on unseen AUROC under T1+BCE (RQ3):** `+0.023` on U (`E01` vs. `E07`; unverified under ASL or T2/T3).
4. **Large gap to supervised upper bound & generic abnormality caveat (RQ4):** `E02` ranks unseen-positive images well above uniform random (`E09`: `0.487`, $\Delta\text{U} = +0.135$) but trails the BCE-trained supervised bound (`E08`: `0.814`, $\Delta\text{U} = -0.193$). Because no text-free seen-abnormality or shuffled-text baseline was evaluated, and ZSL-only U drops to `0.568` (`E02`) and below chance (`0.454`/`0.467` on T3) while Grad-CAM maps on `E01`/`E04` show near-chance top-1 unseen accuracy (`0.27–0.35`) and high inter-map correlation (`0.76–0.85`), above-chance GZSL ranking does not isolate disease-specific semantic transfer from generic abnormality detection plus label co-occurrence.
5. **Few-shot linear probing closes most of the gap without re-training the backbone (RQ5):** On the frozen `E04` backbone (separate from ZSL), a linear head (`N01b`) trained on **$k = 10$** labeled images per unseen disease reaches **0.718** unseen AUROC (20-episode mean; `0.720` median episode) and **0.750** at $k = 50$, far outperforming visual prototypes (`N01a`: `0.614` at $k = 10$) and T2 text+prototype fusion (`N01c`: `0.627` at $k = 10$).

---

## Main Results

### 1. Zero-Shot Runs & Bounds (`test.csv`, 25,596 images)

All CIs are unadjusted 95% image-level bootstrap intervals (1,000 resamples, fixed training seed 42; max 10 epochs, effective constant LR $10^{-4}$). `mAP` is averaged over all 14 classes.

| Run | Text | Loss / Backbone | Best/Stop Ep. | Val S | Seen AUROC (S) | Unseen AUROC (U) | H | ZSL-only U | mAP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E09` random | — | — | — | 0.494 | 0.500 `[0.493–0.507]` | 0.487 `[0.475–0.498]` | 0.493 | 0.488 | 0.076 |
| `E01` | T1 | BCE / DenseNet-121 | 4/6 | 0.785 | 0.726 `[0.719–0.733]` | 0.563 `[0.554–0.574]` | 0.635 | 0.518 | 0.194 |
| **`E02` (selected)** | **T1** | **ASL / DenseNet-121** | **8/10** | **0.833** | **0.787** `[0.782–0.792]` | **0.621** `[0.612–0.632]` | **0.694** | 0.568 | **0.216** |
| `E03` | T2 | BCE / DenseNet-121 | 8/10 | 0.770 | 0.700 `[0.693–0.707]` | 0.536 `[0.526–0.547]` | 0.607 | 0.570 | 0.177 |
| `E04` | T2 | ASL / DenseNet-121 | 7/9 | 0.831 | 0.780 `[0.774–0.786]` | 0.562 `[0.552–0.573]` | 0.653 | **0.619** | **0.216** |
| `E05` | T3 | BCE / DenseNet-121 | 4/6 | 0.748 | 0.670 `[0.663–0.677]` | 0.572 `[0.562–0.582]` | 0.617 | 0.454 | 0.155 |
| `E06` | T3 | ASL / DenseNet-121 | 5/7 | 0.793 | 0.731 `[0.724–0.737]` | 0.580 `[0.571–0.591]` | 0.647 | 0.467 | 0.195 |
| `E07` | T1 | BCE / ResNet50 | 5/7 | 0.789 | 0.732 `[0.725–0.739]` | 0.540 `[0.530–0.550]` | 0.621 | 0.502 | 0.199 |
| `E08` supervised | 14 labels | BCE / DenseNet-121 | 4/6 | 0.840* | 0.796 `[0.790–0.801]` | 0.814 `[0.805–0.823]` | 0.805 | 0.751 | 0.261 |

<sub>*Computed on the full validation set including unseen classes.</sub>

### 2. Descriptive Reproduction of Hayat et al. (2021)

| Method | Protocol (Best Ep.) | S | U `[95% CI]` | H |
|---|---|---:|---:|---:|
| Hayat et al. (paper) | Random split | 0.79 | 0.66 | 0.72 |
| `B1a`: released weights | Random split | 0.783 | 0.643 | 0.706 |
| `B1b`: re-trained | Random split | 0.789 | 0.619 | 0.694 |
| `B2`: Hayat code* | Patient test (ep. 30) | 0.760 | 0.621 `[0.611–0.631]` | 0.683 |
| `E02` (ours) | Patient test (ep. 8) | 0.787 | 0.621 `[0.612–0.632]` | 0.694 |

<sub>*Descriptive comparison only: `B2` differs from `E02` in training composition (28,448 images, no `No Finding`), batch size (16 vs. 64), epoch budget (30 vs. 10), scheduler val subset, and BioBERT vs. PubMedBERT.</sub>

### 3. Generalized Few-Shot Extension (`N01`, Frozen `E04` Backbone)

Mean unseen AUROC across 20 random support episodes per $k$ (seen AUROC fixed at `0.780`):

| Method | $k = 1$ | $k = 5$ | $k = 10$ | $k = 20$ | $k = 50$ |
|---|---:|---:|---:|---:|---:|
| `N01a` (visual prototype) | 0.575 | 0.618 | 0.614 | 0.621 | 0.630 |
| `N01c` (T2 text + visual prototype, $\alpha = 0.5$) | 0.581 | 0.629 | 0.627 | 0.636 | 0.646 |
| **`N01b` (linear head, ASL)** | **0.615** | **0.693** | **0.718** | **0.736** | **0.750** |

---

## Repository Structure

```text
final_report.pdf      Compiled 9-page IEEE conference paper
final_report.tex      LaTeX source of the final paper
common/               Core modules: labels, dataset, model, losses, train, evaluate, encode_text
configs/              base.yaml + per-run YAML configs (fathur/, fayyazi/, ferri/, seif/)
splits/               Official NIH split lists + patient-level train.csv, val.csv, test.csv
texts/                Verbatim class texts for T1, T2 (ontology), and T3 (LLM raw/validated + prompt)
embeddings/           Frozen PubMedBERT class embeddings (class_emb_T{1,2,3}.pt, 14×768)
results/              Per-run metrics.json, predictions, bootstrap CIs (A04), Grad-CAM (A06), per-disease (A08), N01
scripts/              make_splits.py, merge_results.py, bootstrap_analysis.py, fewshot.py, gradcam.py, gradcam_a06.py, hayat_b1.py, random_baseline.py
notebooks/            Training and analysis notebooks
docs/
  plan/               Original protocol, contracts, and reference list
  papers/             Structured local reviews of 15 reference papers
  experiments/        Per-run experiment logs and summary.md
  report/             Draft report chapters (R01–R05) and method comparison (R06_method_comparison.md)
```

---

## Reproducibility

### 1. Environment & Data
ChestX-ray14 images are not stored in this repository (`data/` and `checkpoints/` are gitignored).
- Resized 224×224 grayscale PNGs used in all runs: [NIH ChestX-ray14 224×224 (Kaggle)](https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized)
- Original NIH ChestX-ray14 dataset & official split lists: [NIH Chest X-rays (Kaggle)](https://www.kaggle.com/datasets/nih-chest-xrays/data)

```bash
pip install -r requirements.txt
```

### 2. Training & Evaluation
```bash
# Train any ZSL / supervised run (e.g., selected config E02: T1 + ASL)
python -m common.train --config configs/fathur/E02_T1_asl_densenet121_s42.yaml

# Uniform random lower bound (E09)
python scripts/random_baseline.py

# Aggregate and validate all run metrics -> results/summary.csv
python scripts/merge_results.py

# Image-level bootstrap CIs & paired bootstrap comparisons (A04)
python scripts/bootstrap_analysis.py
```

### 3. Few-Shot (`N01`) & Grad-CAM (`A06`)
```bash
# Generalized few-shot probing on a frozen ZSL checkpoint
python scripts/fewshot.py --config configs/fayyazi/E04_T2_asl_densenet121_s42.yaml \
    --ckpt checkpoints/E04_T2_asl_densenet121_s42/best.pt --image_dir data/images-224

# Grad-CAM comparison (E01 vs E04 on 25 positive test images per unseen disease)
python scripts/gradcam_a06.py --image_dir data/images-224 \
    --run E01=configs/fathur/E01_T1_bce_densenet121_s42.yaml:checkpoints/E01_T1_bce_densenet121_s42/best.pt \
    --run E04=configs/fayyazi/E04_T2_asl_densenet121_s42.yaml:checkpoints/E04_T2_asl_densenet121_s42/best.pt \
    --n 25 --n_fig 3
```

---

## Authors

- **Ferri Adi Prasetya** (`5054241019@student.its.ac.id`) — Foundation pipeline, T1/T2/T3 texts & embeddings, T3 runs (`E05`, `E06`), report integration
- **Muhammad Fathur Aziz** (`5054241043@student.its.ac.id`) — T1 runs (`E01`, `E02`), protocol & results analysis
- **Mohammad Akmal Fayyazi** (`5054241045@student.its.ac.id`) — T2 runs (`E03`, `E04`), text-geometry & discussion analysis
- **Seifeldein Akbar** (`5054241032@student.its.ac.id`) — Baselines & backbone (`E07`–`E09`, `B1`/`B2`), Grad-CAM (`A06`), related work
- **Imam Mustafa Kamal** (`imamkamal@its.ac.id`) — Advisor, Department of Informatics Engineering, ITS
- **Chastine Fatichah** (`chastine@if.its.ac.id`) — Advisor, Department of Informatics Engineering, ITS

---

## Key References

- Wang, X., et al. (2017). *ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks*. CVPR.
- Hayat, N., Lashen, H., & Shamout, F. E. (2021). *Multi-Label Generalized Zero Shot Learning for the Classification of Disease in Chest Radiographs*. MLHC (PMLR 149).
- Soysal, O. A., et al. (2023). *Common Thorax Diseases Recognition Using Zero-Shot Learning With Ontology in the Multi-Labeled ChestX-ray14 Data Set*. IEEE Access, 11.
- Pellegrini, C., et al. (2023). *Xplainer: From X-Ray Observations to Explainable Zero-Shot Diagnosis*. MICCAI.
- Gu, Y., et al. (2021). *Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing (PubMedBERT)*. ACM HEALTH.
- Ridnik, T., et al. (2021). *Asymmetric Loss for Multi-Label Classification*. ICCV.
- Ethayarajh, K. (2019). *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings*. EMNLP-IJCNLP.
- Montalvo-Lezama, R., & Fuentes-Pineda, G. (2026). *MetaChest: A Benchmark for Multi-Label Generalized Few-Shot Learning in Chest X-Rays*. Visual Computing for Industry, Biomedicine, and Art.
