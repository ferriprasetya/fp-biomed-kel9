"""A04 (bootstrap CI + paired bootstrap) dan A08 (kinerja per penyakit) dari results/<run_id>/scores_test.npy.

    python scripts/bootstrap_analysis.py [--n_boot 1000] [--workers 8]

Tanpa GPU/torch. Untuk tiap run dihitung AUROC 14 label pada setiap resample bootstrap dengan indeks yang sama persis
seperti common.evaluate.bootstrap_ci/paired_bootstrap (default_rng(42), rng.integers(0, n, n) berurutan). Karena
indeksnya sama untuk semua run, paired bootstrap pasangan mana pun = selisih per resample dari array yang sama.
CI per run dicek ulang terhadap metrics.json (harus identik).

Output:
    results/A04_bootstrap/ci_per_run.csv, paired_bootstrap.csv, paired_unseen_per_label.csv, paired_forest.png
    results/A08_per_disease/auroc_per_label.csv, auroc_per_label_wide.csv, unseen_auroc_ci.png, auroc_heatmap.png
Run yang belum ada (mis. E02) dilewati; perbandingan yang memakainya juga dilewati.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.evaluate import per_label  # noqa: E402
from common.labels import LABELS, SEEN_IDX, UNSEEN_IDX  # noqa: E402

# run_id → (nama tampilan, kelompok). Urutan = urutan tampil di tabel/grafik.
RUNS = {
    "E09_random_s42": ("E09 acak", "baseline"),
    "E07_T1_bce_resnet50_s42": ("E07 T1·BCE·ResNet50", "ZSL"),
    "E01_T1_bce_densenet121_s42": ("E01 T1·BCE", "ZSL"),
    "E02_T1_asl_densenet121_s42": ("E02 T1·ASL (terpilih)", "ZSL"),
    "E03_T2_bce_densenet121_s42": ("E03 T2·BCE", "ZSL"),
    "E04_T2_asl_densenet121_s42": ("E04 T2·ASL (basis N01)", "ZSL"),
    "E05_T3_bce_densenet121_s42": ("E05 T3·BCE", "ZSL"),
    "E06_T3_asl_densenet121_s42": ("E06 T3·ASL", "ZSL"),
    "N01a_T2_proto_densenet121_s42": ("N01a prototipe k=10", "few-shot"),
    "N01c_T2_fusion_densenet121_s42": ("N01c fusi k=10", "few-shot"),
    "N01b_T2_linear_densenet121_s42": ("N01b linear k=10", "few-shot"),
    "E08_supervised_bce_densenet121_s42": ("E08 supervised", "supervised"),
}

# (a, b, RQ, variabel yang berbeda). Delta = a − b. Setiap pasangan berbeda tepat satu variabel kecuali ditandai.
COMPARISONS = [
    ("E03_T2_bce_densenet121_s42", "E01_T1_bce_densenet121_s42", "RQ1/H2", "teks T2 vs T1 (BCE)"),
    ("E05_T3_bce_densenet121_s42", "E01_T1_bce_densenet121_s42", "RQ1/H1", "teks T3 vs T1 (BCE)"),
    ("E05_T3_bce_densenet121_s42", "E03_T2_bce_densenet121_s42", "RQ1", "teks T3 vs T2 (BCE)"),
    ("E04_T2_asl_densenet121_s42", "E02_T1_asl_densenet121_s42", "RQ1/H2", "teks T2 vs T1 (ASL)"),
    ("E06_T3_asl_densenet121_s42", "E02_T1_asl_densenet121_s42", "RQ1/H1", "teks T3 vs T1 (ASL)"),
    ("E06_T3_asl_densenet121_s42", "E04_T2_asl_densenet121_s42", "RQ1", "teks T3 vs T2 (ASL)"),
    ("E02_T1_asl_densenet121_s42", "E01_T1_bce_densenet121_s42", "RQ2/H3", "loss ASL vs BCE (T1)"),
    ("E04_T2_asl_densenet121_s42", "E03_T2_bce_densenet121_s42", "RQ2/H3", "loss ASL vs BCE (T2)"),
    ("E06_T3_asl_densenet121_s42", "E05_T3_bce_densenet121_s42", "RQ2/H3", "loss ASL vs BCE (T3)"),
    ("E01_T1_bce_densenet121_s42", "E07_T1_bce_resnet50_s42", "RQ3/H4", "backbone DenseNet-121 vs ResNet50 (T1·BCE)"),
    ("E02_T1_asl_densenet121_s42", "E08_supervised_bce_densenet121_s42", "RQ4/H5", "config terpilih (E02) vs supervised"),
    ("E02_T1_asl_densenet121_s42", "E09_random_s42", "baseline", "config terpilih (E02) vs acak"),
    ("E04_T2_asl_densenet121_s42", "E08_supervised_bce_densenet121_s42", "RQ4/H5", "E04 (basis N01) vs supervised"),
    ("N01b_T2_linear_densenet121_s42", "E04_T2_asl_densenet121_s42", "RQ5", "few-shot N01b (k=10) vs ZSL E04"),
    ("N01c_T2_fusion_densenet121_s42", "N01a_T2_proto_densenet121_s42", "RQ5", "fusi teks+prototipe vs prototipe (k=10)"),
]

OUT4, OUT8 = ROOT / "results" / "A04_bootstrap", ROOT / "results" / "A08_per_disease"
COLORS = {"ZSL": "#257de0", "few-shot": "#f47230", "supervised": "#00b894", "baseline": "#8c8c8c"}
EPS = 1e-9  # selisih skor identik (mis. S pada N01 vs E04) bukan "signifikan" karena noise floating point
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def y_test():
    return pd.read_csv(ROOT / "splits" / "test.csv")[LABELS].values


def boot_auc(args):
    """AUROC 14 label pada n_boot resample; indeks identik dengan common.evaluate.bootstrap_ci."""
    run_id, n_boot, seed = args
    y, s = y_test(), np.load(ROOT / "results" / run_id / "scores_test.npy")
    assert s.shape == y.shape, (run_id, s.shape)
    rng, n = np.random.default_rng(seed), len(y)
    out = np.empty((n_boot, len(LABELS)))
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        out[b] = per_label(roc_auc_score, y[i], s[i])
    return run_id, per_label(roc_auc_score, y, s), out


def suh(auc):
    """auc (..., 14) → S, U, H (nanmean seperti common.evaluate.core)."""
    S, U = np.nanmean(auc[..., SEEN_IDX], -1), np.nanmean(auc[..., UNSEEN_IDX], -1)
    return S, U, 2 * S * U / (S + U)


def ci(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main(n_boot, workers, seed=42):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in RUNS if (ROOT / "results" / r / "scores_test.npy").is_file()]
    print("run:", ", ".join(runs), flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = {r: (pt, bt) for r, pt, bt in ex.map(boot_auc, [(r, n_boot, seed) for r in runs])}
    OUT4.mkdir(parents=True, exist_ok=True)
    OUT8.mkdir(parents=True, exist_ok=True)

    # ---- A04a: CI per run + cek identik dengan metrics.json
    rows = []
    for r in runs:
        pt, bt = res[r]
        m = json.loads((ROOT / "results" / r / "metrics.json").read_text())["test"]
        row = {"run_id": r, "nama": RUNS[r][0], "kelompok": RUNS[r][1]}
        ok = True
        for k, v, d in zip(["mAUROC_S", "mAUROC_U", "H"], suh(pt), suh(bt)):
            lo, hi = ci(d)
            row |= {k: v, f"{k}_ci_lo": lo, f"{k}_ci_hi": hi}
            ok &= np.isclose(v, m[k], atol=1e-6) and np.allclose([lo, hi], m[f"{k}_ci"], atol=1e-6)
        row["cocok_metrics_json"] = bool(ok)
        rows.append(row)
    ci_df = pd.DataFrame(rows)
    ci_df.to_csv(OUT4 / "ci_per_run.csv", index=False, float_format="%.4f")
    bad = ci_df.loc[~ci_df.cocok_metrics_json, "run_id"].tolist()
    print("CI cocok dengan metrics.json:", "semua" if not bad else f"TIDAK untuk {bad}", flush=True)

    # ---- A04b: paired bootstrap
    pr, pl = [], []
    for a, b, rq, var in COMPARISONS:
        if a not in res or b not in res:
            print(f"lewati {a} − {b} (run belum ada)")
            continue
        (pa, ba), (pb, bb) = res[a], res[b]
        for k, va, vb, da, db in zip(["mAUROC_S", "mAUROC_U", "H"], suh(pa), suh(pb), suh(ba), suh(bb)):
            d = da - db
            lo, hi = ci(d)
            pr.append({"a": a, "b": b, "rq": rq, "variabel": var, "metrik": k, "a_nilai": va, "b_nilai": vb,
                       "delta": va - vb, "ci_lo": lo, "ci_hi": hi, "p_le_0": float(np.nanmean(d <= EPS)),
                       "signifikan": bool(lo > EPS or hi < -EPS)})
        for j in UNSEEN_IDX:
            d = ba[:, j] - bb[:, j]
            lo, hi = ci(d)
            pl.append({"a": a, "b": b, "variabel": var, "label": LABELS[j], "a_auroc": pa[j], "b_auroc": pb[j],
                       "delta": pa[j] - pb[j], "ci_lo": lo, "ci_hi": hi, "signifikan": bool(lo > EPS or hi < -EPS)})
    pair_df, pl_df = pd.DataFrame(pr), pd.DataFrame(pl)
    pair_df.to_csv(OUT4 / "paired_bootstrap.csv", index=False, float_format="%.4f")
    pl_df.to_csv(OUT4 / "paired_unseen_per_label.csv", index=False, float_format="%.4f")

    # ---- A08: AUROC per label + CI
    long = []
    for r in runs:
        pt, bt = res[r]
        for j, lab in enumerate(LABELS):
            lo, hi = ci(bt[:, j])
            long.append({"run_id": r, "nama": RUNS[r][0], "kelompok": RUNS[r][1], "label": lab,
                         "jenis": "unseen" if j in UNSEEN_IDX else "seen", "auroc": pt[j], "ci_lo": lo, "ci_hi": hi})
    long_df = pd.DataFrame(long)
    long_df.to_csv(OUT8 / "auroc_per_label.csv", index=False, float_format="%.4f")
    wide = long_df.pivot(index="label", columns="nama", values="auroc").reindex(LABELS)[[RUNS[r][0] for r in runs]]
    wide.to_csv(OUT8 / "auroc_per_label_wide.csv", float_format="%.3f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10})
    names = [RUNS[r][0] for r in runs]

    # Gambar 1: small multiples, AUROC unseen per run dengan 95% CI
    fig, axes = plt.subplots(1, 4, figsize=(12, 0.32 * len(runs) + 1.4), sharey=True)
    ypos = np.arange(len(runs))[::-1]
    for ax, j in zip(axes, UNSEEN_IDX):
        sub = long_df[long_df.label == LABELS[j]].set_index("run_id").loc[runs]
        for y0, (r, row) in zip(ypos, sub.iterrows()):
            c = COLORS[RUNS[r][1]]
            ax.plot([row.ci_lo, row.ci_hi], [y0, y0], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(row.auroc, y0, "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(LABELS[j], color=INK, loc="left", fontweight="bold")
        ax.set_xlim(0.35, 1.0)
        style(ax)
    axes[0].set_yticks(ypos, names)
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2, label=g) for g, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(1, 1.0))
    fig.suptitle("AUROC per penyakit unseen (test, 95% CI bootstrap) · garis putus-putus = acak 0,5",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT8 / "unseen_auroc_ci.png", dpi=200, facecolor="white")
    plt.close(fig)

    # Gambar 2: heatmap AUROC 14 label × run (sequential satu hue)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#9cc4f1", "#257de0", "#0d3f7a"])
    fig, ax = plt.subplots(figsize=(1.0 * len(runs) + 2.5, 6.2))
    vals = wide.values
    im = ax.imshow(vals, cmap=cmap, vmin=0.4, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(runs)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(LABELS)), [f"{l}{' *' if i in UNSEEN_IDX else ''}" for i, l in enumerate(LABELS)])
    for i in range(vals.shape[0]):
        for k in range(vals.shape[1]):
            ax.text(k, i, f"{vals[i, k]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if vals[i, k] > 0.72 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelcolor=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("AUROC test", color=MUTED)
    ax.set_title("AUROC per penyakit (test) · * = unseen", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT8 / "auroc_heatmap.png", dpi=200, facecolor="white")
    plt.close(fig)

    # Gambar 3: forest plot paired bootstrap (ΔU dan ΔH)
    if len(pair_df):
        sub = pair_df[pair_df.metrik.isin(["mAUROC_U", "H"])]
        comps = sub.drop_duplicates(["a", "b"])[["a", "b", "variabel"]].values.tolist()
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.38 * len(comps) + 1.3), sharey=True)
        ypos = np.arange(len(comps))[::-1]
        for ax, k in zip(axes, ["mAUROC_U", "H"]):
            for y0, (a, b, var) in zip(ypos, comps):
                row = sub[(sub.a == a) & (sub.b == b) & (sub.metrik == k)].iloc[0]
                c = COLORS["ZSL"] if row.signifikan else MUTED
                ax.plot([row.ci_lo, row.ci_hi], [y0, y0], color=c, linewidth=2, solid_capstyle="round")
                ax.plot(row.delta, y0, "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
            ax.axvline(0, color=INK, linewidth=1)
            ax.set_title(f"Δ {k} (a − b), 95% CI paired bootstrap", loc="left", color=INK)
            style(ax)
        axes[0].set_yticks(ypos, [f"{RUNS[a][0].split(' ')[0]} − {RUNS[b][0].split(' ')[0]} · {v}" for a, b, v in comps])
        handles = [plt.Line2D([], [], color=COLORS["ZSL"], marker="o", label="CI tidak memuat 0"),
                   plt.Line2D([], [], color=MUTED, marker="o", label="CI memuat 0")]
        fig.legend(handles=handles, loc="lower right", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(OUT4 / "paired_forest.png", dpi=200, facecolor="white")
        plt.close(fig)
    print("selesai:", OUT4, OUT8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    main(a.n_boot, a.workers)
