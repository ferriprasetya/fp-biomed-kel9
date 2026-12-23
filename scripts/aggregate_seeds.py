"""A09: agregasi multi-seed (mean ± std, seed 42/43/44) untuk E02, E04, E06, F1, F2, F3, I01 (ADR-04).

    python scripts/merge_results.py            # perbarui results/summary.csv dulu
    python scripts/aggregate_seeds.py [--results results] [--summary results/summary.csv] [--out results/A09_multiseed]
    python scripts/aggregate_seeds.py --self-check

Tanpa GPU/torch. std = std SAMPEL (ddof=1); kosong (N/A) jika n = 1. H dirata-ratakan dari H tiap seed, bukan dihitung
dari mean S dan mean U. Metrik summary.csv dicek ulang terhadap scores_test.npy; tidak cocok → exit code 1.
Run yang belum ada tidak diisi/ditebak: kelompoknya ditandai belum lengkap. Hanya deskriptif, tanpa p-value (n = 3).

Output (results/A09_multiseed/): per_group.csv, paired_by_seed.csv, multiseed.md, rows.tex, multiseed_suh.png/.pdf
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.evaluate import harmonic, per_label, zsl_scores  # noqa: E402
from common.labels import LABELS, SEEN_IDX, UNSEEN_IDX  # noqa: E402

SEEDS = [42, 43, 44]
BASE = "E02"
# experiment → (teks, nama fusion, nilai `fusion` di config; tanpa kunci = cosine). Urutan = urutan tampil.
GROUPS = {
    "E02": ("T1", "cosine", "cosine"),
    "E04": ("T2", "cosine", "cosine"),
    "E06": ("T3", "cosine", "cosine"),
    "F1": ("T1", "bilinear", "bilinear"),
    "F2": ("T1", "MLP", "mlp_fusion"),
    "F3": ("T1", "cross-attention", "cross_attn"),
    "I01": ("-", "image-only", "cosine"),
}
SUH = ["mAUROC_S", "mAUROC_U", "H"]
METRICS = ["val_mAUROC_S", *SUH, "zsl_mAUROC_U", "mAP"]
AUCS = [f"AUROC_{label}" for label in LABELS]
RUN_KEYS = {"run_id", "seed", "image_dir", "num_workers"}  # boleh beda antar-seed dalam satu kelompok
NA = "N/A"


def stats(x):
    """mean, std (ddof=1), min, max tanpa NaN; std NaN jika n < 2, semua NaN jika kosong."""
    x = pd.Series(x, dtype=float).dropna()
    return x.mean(), x.std(ddof=1), x.min(), x.max()


def select(df):
    """Baris kelompok A09 dengan seed 42/43/44; seed ganda = error."""
    df = df[df.experiment.isin(GROUPS) & df.seed.isin(SEEDS)].copy()
    df["seed"] = df["seed"].astype(int)
    dup = df[df.duplicated(["experiment", "seed"], keep=False)].run_id.tolist()
    if dup:
        raise ValueError(f"seed ganda dalam satu kelompok: {dup}")
    return df.sort_values(["experiment", "seed"])


def per_group(df):
    rows = []
    for g, (text, fusion, _) in GROUPS.items():
        sub = df[df.experiment == g]
        n = len(sub)
        row = {"group": g, "text": text, "fusion": fusion, "n_seeds": n, "seeds": " ".join(map(str, sub.seed)) or "-",
               "status": "lengkap" if n == len(SEEDS) else "belum lengkap" if n else "belum ada"}
        for k in METRICS:
            row |= dict(zip([f"{k}_{s}" for s in ("mean", "std", "min", "max")], stats(sub[k])))
        for k in AUCS:
            row |= dict(zip([f"{k}_mean", f"{k}_std"], stats(sub[k])))
        rows.append(row)
    return pd.DataFrame(rows)


def paired(df):
    """Selisih per seed (kelompok − E02) pada seed yang sama; n_searah = jumlah seed bertanda sama dengan mean."""
    wide, rows = df.set_index(["experiment", "seed"]), []
    for g in GROUPS:
        if g == BASE:
            continue
        for k in SUH:
            d = {s: wide.at[(g, s), k] - wide.at[(BASE, s), k] if (g, s) in wide.index and (BASE, s) in wide.index
                 else np.nan for s in SEEDS}
            ok = np.array([v for v in d.values() if np.isfinite(v)])
            mean, std, _, _ = stats(ok)
            rows.append({"comparison": f"{g}-{BASE}", "metric": k, **{f"d_s{s}": v for s, v in d.items()},
                         "n_shared": len(ok), "mean": mean, "std": std, "n_pos": int((ok > 0).sum()),
                         "n_neg": int((ok < 0).sum()),
                         "n_searah": int((np.sign(ok) == np.sign(mean)).sum()) if len(ok) else 0})
    return pd.DataFrame(rows)


def check_runs(df, results, summary):
    """(peringatan, error): summary.csv vs scores_test.npy, config antar-seed, dan run yang belum masuk summary."""
    warns, errors, cfgs = [], [], {}
    y = pd.read_csv(ROOT / "splits" / "test.csv")[LABELS].values
    for r in df.to_dict("records"):
        d, name = Path(results) / r["run_id"], r["run_id"]
        if not ((d / "scores_test.npy").is_file() and (d / "config.yaml").is_file()):
            errors.append(f"{name}: scores_test.npy atau config.yaml tidak ada")
            continue
        s = np.load(d / "scores_test.npy")
        if s.shape != y.shape:
            errors.append(f"{name}: shape {s.shape}, harus {y.shape}")
            continue
        auc = np.full(len(LABELS), np.nan)
        cols = [c for c in range(len(LABELS)) if np.isfinite(s[:, c]).all()]
        auc[cols] = per_label(roc_auc_score, y[:, cols], s[:, cols])
        S, U = auc[SEEN_IDX].mean(), auc[UNSEEN_IDX].mean()
        full = len(cols) == len(LABELS)
        again = [*auc, S, U, harmonic(S, U) if full else np.nan,
                 per_label(roc_auc_score, y[:, UNSEEN_IDX], zsl_scores(s)).mean() if full else np.nan,
                 per_label(average_precision_score, y, s).mean() if full else np.nan]
        keys = [*AUCS, *SUH, "zsl_mAUROC_U", "mAP"]
        bad = [k for k, a in zip(keys, again) if not np.isclose(a, r[k], atol=1e-4, equal_nan=True)]
        if bad:
            errors.append(f"{name}: summary.csv tidak cocok dengan scores_test.npy pada {bad}")
        cfg = {"fusion": "cosine", **yaml.safe_load((d / "config.yaml").read_text())}  # default common.model
        text, _, fusion = GROUPS[r["experiment"]]
        if (cfg.get("text") or "-", cfg["fusion"]) != (text, fusion):
            errors.append(f"{name}: text/fusion {cfg.get('text')}/{cfg['fusion']} bukan {text}/{fusion}")
        cfgs.setdefault(r["experiment"], []).append((name, {k: v for k, v in cfg.items() if k not in RUN_KEYS}))
    for runs in cfgs.values():
        ref_name, ref = runs[0]
        for name, cfg in runs[1:]:
            diff = sorted(k for k in ref.keys() | cfg.keys() if ref.get(k) != cfg.get(k))
            if diff:
                warns.append(f"{name}: config beda dari {ref_name} pada {diff}; mean/std bukan ulangan seed murni")
    for d in sorted(Path(results).iterdir()):
        if d.name.split("_")[0] in GROUPS and (d / "scores_test.npy").is_file() and d.name not in set(summary.run_id):
            warns.append(f"{d.name} ada di {Path(results).name}/ tetapi tidak di summary; jalankan merge_results.py")
    return warns, errors


def pm(mean, std, d=3, sep=" ± ", sign=""):
    if not np.isfinite(mean):
        return NA
    return f"{mean:{sign}.{d}f}" + (f"{sep}{std:.{d}f}" if np.isfinite(std) else "")


def md_table(head, rows):
    w = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(str(c).ljust(n) for c, n in zip(r, w)) + " |"
    return "\n".join([line(head), "|" + "|".join("-" * (n + 2) for n in w) + "|", *map(line, rows)])


def markdown(pg, pr, warns=()):
    main, lab, pairs = [], [], []
    for r in pg.to_dict("records"):
        head = [r["group"], r["text"], r["fusion"]]
        cell = (lambda k: pm(r[f"{k}_mean"], r[f"{k}_std"])) if r["n_seeds"] else (lambda k: "belum ada")
        main.append([*head, f"{r['n_seeds']}/{len(SEEDS)}", r["seeds"], *[cell(k) for k in METRICS]])
        lab.append([cell(k) for k in AUCS])
    for r in pr.to_dict("records"):
        d = [f"{r[f'd_s{s}']:+.4f}" if np.isfinite(r[f"d_s{s}"]) else NA for s in SEEDS]
        pairs.append([r["comparison"], r["metric"], *d, r["n_shared"], pm(r["mean"], r["std"], 4, sign="+"),
                      f"{r['n_searah']}/{r['n_shared']}" if r["n_shared"] else NA])
    todo = [f"{r.group} ({r.n_seeds}/{len(SEEDS)}, ada: {r.seeds})" for r in pg.itertuples() if r.n_seeds < len(SEEDS)]
    label_rows = [[label + (" *" if i in UNSEEN_IDX else ""), *[c[i] for c in lab]] for i, label in enumerate(LABELS)]
    return "\n\n".join([
        "# A09 Agregasi multi-seed",
        "Dibuat oleh `scripts/aggregate_seeds.py`; jangan diedit manual. Nilai = mean ± std **sampel (ddof = 1)** "
        "lintas seed. Tanpa ± berarti baru 1 seed, jadi std tidak terdefinisi. N/A = metrik tidak ada (I01 tidak "
        "memprediksi unseen) atau tidak ada seed bersama. H dirata-ratakan dari H tiap seed.",
        "**Belum lengkap:** " + ("; ".join(todo) or "tidak ada") + ".",
        "**Peringatan:** " + ("; ".join(warns) or "tidak ada") + ".",
        "## Per kelompok", md_table(["Grup", "Teks", "Fusion", "n", "Seed", *METRICS], main),
        f"## Selisih terhadap {BASE} pada seed yang sama",
        "`searah` = jumlah seed yang tandanya sama dengan mean. Deskriptif saja: n ≤ 3 tidak cukup untuk klaim "
        "signifikansi.",
        md_table(["Selisih", "Metrik", *[f"s{s}" for s in SEEDS], "n", "mean ± std", "searah"], pairs),
        "## AUROC per penyakit", "\\* = unseen.", md_table(["Label", *pg.group], label_rows)]) + "\n"


def latex(pg, warns=()):
    out = [r"% A09, scripts/aggregate_seeds.py. mean$\pm$std sampel (ddof=1) lintas seed; perlu \usepackage{booktabs}.",
           r"% Kolom: ID & Text & Fusion & Seeds & mAUROC_S & mAUROC_U & H \\   (tanpa \pm = baru 1 seed)",
           *[f"% PERINGATAN {w}" for w in warns]]
    for r in pg.to_dict("records"):
        if not r["n_seeds"]:
            out.append(f"% {r['group']}: belum ada run")
            continue
        if r["n_seeds"] < len(SEEDS):
            out.append(f"% {r['group']}: BELUM LENGKAP, seed {r['seeds']}")
        cells = [r["group"], r["text"].replace("-", "--"), r["fusion"], str(r["n_seeds"])]
        cells += [pm(r[f"{k}_mean"], r[f"{k}_std"], sep=r"$\pm$") for k in SUH]
        out.append(" & ".join(cells) + r" \\")
    return "\n".join([*out, r"\bottomrule"]) + "\n"


def figure(df, pg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    rows = pg[pg.n_seeds > 0].to_dict("records")
    ypos = np.arange(len(rows))[::-1]
    # rentang sumbu sama lebar di ketiga panel supaya sebaran antar-seed bisa dibandingkan
    mid = {k: (df[k].min() + df[k].max()) / 2 for k in SUH}
    half = max((df[k].max() - df[k].min()) / 2 for k in SUH if df[k].notna().any()) + 0.012
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.42 * len(rows) + 1.5), sharey=True)
    for ax, k in zip(axes, SUH):
        if np.isfinite(mid[k]):
            ax.set_xlim(mid[k] - half, mid[k] + half)
        for y0, r in zip(ypos, rows):
            m, sd = r[f"{k}_mean"], r[f"{k}_std"]
            if not np.isfinite(m):
                ax.text(0.5, y0, NA, transform=ax.get_yaxis_transform(), ha="center", va="center", color=muted)
                continue
            if np.isfinite(sd):
                ax.plot([m - sd, m + sd], [y0, y0], color=blue, linewidth=2, solid_capstyle="round", zorder=2)
                ax.plot(m, y0, "o", color=blue, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            pts = df.loc[df.experiment == r["group"], k]
            ax.plot(pts, [y0 - 0.25] * len(pts), "o", color="white", markeredgecolor=ink, markersize=4.5, zorder=4)
        ax.set_title({"mAUROC_S": "mAUROC seen (S)", "mAUROC_U": "mAUROC unseen (U)", "H": "Harmonic mean (H)"}[k],
                     loc="left", color=ink, fontsize=10)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(colors=muted, labelcolor=ink, length=0)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylim(-0.6, len(rows) - 0.5)
    axes[0].set_yticks(ypos, [f"{r['group']} · {r['fusion']}{'' if r['text'] == '-' else ' · ' + r['text']}"
                              f" (n={r['n_seeds']})" for r in rows])
    handles = [plt.Line2D([], [], color=blue, marker="o", markersize=8, markeredgecolor="white", linewidth=2,
                          label="mean ± sample SD (n ≥ 2)"),
               plt.Line2D([], [], color="white", marker="o", markeredgecolor=ink, markersize=4.5, linewidth=0,
                          label="individual seed")]
    fig.legend(handles=handles, loc="lower right", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"multiseed_suh.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def write(df, out, warns=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pg, pr = per_group(df), paired(df)
    pg.to_csv(out / "per_group.csv", index=False, float_format="%.6f", na_rep=NA)
    pr.to_csv(out / "paired_by_seed.csv", index=False, float_format="%.6f", na_rep=NA)
    (out / "multiseed.md").write_text(markdown(pg, pr, warns), encoding="utf-8")
    (out / "rows.tex").write_text(latex(pg, warns), encoding="utf-8")
    figure(df, pg, out)
    return pg, pr


def self_check():
    def run(g, seed, S, U, H):
        return {"run_id": f"{g}_s{seed}", "experiment": g, "seed": seed, **dict.fromkeys(METRICS + AUCS, S),
                "mAUROC_U": U, "H": H, **({"zsl_mAUROC_U": np.nan, "mAP": np.nan} if g == "I01" else {})}

    raw = pd.DataFrame([run("E02", 42, .70, .60, .65), run("E02", 43, .72, .58, .64),
                        *[run("E04", s, v, .5, .6) for s, v in zip(SEEDS, (.71, .71, .74))],
                        run("F3", 44, .75, .55, .63), *[run("I01", s, .8, np.nan, np.nan) for s in SEEDS],
                        run("E01", 42, .1, .1, .1), run("E02", 7, .1, .1, .1)])
    df = select(raw)
    pg, pr = per_group(df).set_index("group"), paired(df).set_index(["comparison", "metric"])
    assert pg.n_seeds.to_dict() == {"E02": 2, "E04": 3, "E06": 0, "F1": 0, "F2": 0, "F3": 1, "I01": 3}, pg.n_seeds
    assert np.isclose(pg.at["E02", "mAUROC_S_mean"], .71) and np.isclose(pg.at["E02", "mAUROC_S_std"], .02 / 2 ** .5)
    assert np.isclose(pg.at["E04", "mAUROC_S_std"], np.std([.71, .71, .74], ddof=1))
    assert pg.at["F3", "mAUROC_U_mean"] == .55 and np.isnan(pg.at["F3", "mAUROC_U_std"])
    assert np.isnan(pg.at["I01", "mAUROC_U_mean"]) and np.isnan(pg.at["I01", "H_mean"]), "I01 harus N/A"
    a = pr.loc[("E04-E02", "mAUROC_S")]
    assert a.n_shared == 2 and np.isclose(a.d_s42, .01) and np.isclose(a.d_s43, -.01) and np.isnan(a.d_s44), a
    assert pr.at[("E04-E02", "mAUROC_U"), "n_searah"] == 2
    assert pr.at[("F3-E02", "H"), "n_shared"] == pr.at[("I01-E02", "H"), "n_shared"] == 0
    try:
        select(pd.concat([raw, raw.iloc[[0]]]))
        raise SystemExit("seed ganda lolos")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        write(df, tmp)
        tex, md = (Path(tmp, f).read_text(encoding="utf-8") for f in ("rows.tex", "multiseed.md"))
        assert r"I01 & -- & image-only & 3 & 0.800$\pm$0.000 & N/A & N/A \\" in tex, tex
        assert r"F3 & T1 & cross-attention & 1 & 0.750 & 0.550 & 0.630 \\" in tex and "% F1: belum ada run" in tex, tex
        assert "nan" not in tex + md + Path(tmp, "per_group.csv").read_text(), md
        assert Path(tmp, "multiseed_suh.png").is_file() and Path(tmp, "multiseed_suh.pdf").is_file()
        # hasil tidak ada di folder → error, bukan dilewati diam-diam
        assert len(check_runs(df, tmp, raw)[1]) == len(df)
    print("aggregate_seeds OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # ± di konsol Windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "A09_multiseed"))
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        sys.exit(self_check())
    summary = pd.read_csv(a.summary)
    df = select(summary)
    if df.empty:
        sys.exit(f"tidak ada run kelompok A09 di {a.summary}")
    warns, errors = check_runs(df, a.results, summary)
    for w in warns:
        print("PERINGATAN", w)
    if errors:
        sys.exit("DITOLAK, output tidak ditulis:\n" + "\n".join(errors))
    write(df, a.out, warns)
    print(Path(a.out, "multiseed.md").read_text(encoding="utf-8"))
    print(f"{len(df)} run cocok dengan scores_test.npy; std sampel (ddof=1) → {a.out}")
