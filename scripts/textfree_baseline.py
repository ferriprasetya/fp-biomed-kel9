"""Baseline tanpa teks: satu skor abnormalitas per citra dari 10 probabilitas seen I01, dipakai untuk keempat kelas unseen.

Eksploratif (post-hoc): agregasi utama = rata-rata probabilitas; maksimum dilaporkan sebagai pembanding.
Tanpa training dan tanpa label unseen untuk membentuk skor. Jalankan: python scripts/textfree_baseline.py
Output: results/A10_textfree/{per_seed.csv,textfree.md}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.labels import LABELS, SEEN_IDX, UNSEEN_IDX  # noqa: E402

SEEDS = (42, 43, 44)
N_BOOT = 1000
RUNS = {"E02": "E02_T1_asl_densenet121", "E04": "E04_T2_asl_densenet121", "E06": "E06_T3_asl_densenet121",
        "F1": "F1_T1_asl_bilinear", "F2": "F2_T1_asl_mlp", "F3": "F3_T1_asl_xattn"}
Y = pd.read_csv(ROOT / "splits/test.csv")[LABELS].values
UN = [LABELS[i] for i in UNSEEN_IDX]


def load(run):
    f = ROOT / "results" / run / "scores_test.npy"
    if not f.is_file():
        return None
    s = np.load(f)
    assert s.shape == Y.shape, (run, s.shape)
    return s


def u(score_cols, y=Y):  # score_cols: N×4, urutan UNSEEN_IDX
    return [roc_auc_score(y[:, c], score_cols[:, k]) for k, c in enumerate(UNSEEN_IDX)]


def main():
    rows = []
    for seed in SEEDS:
        i01 = load(f"I01_imgonly_asl_densenet121_s{seed}")
        assert i01 is not None, f"I01 s{seed} tidak ada"
        seen = i01[:, SEEN_IDX]
        assert np.isfinite(seen).all() and seen.min() >= 0 and seen.max() <= 1, "skor I01 bukan probabilitas"
        for name, agg in (("rata-rata", seen.mean(1)), ("maksimum", seen.max(1))):
            tf = np.repeat(agg[:, None], 4, axis=1)
            a = u(tf)
            row = {"seed": seed, "agregasi": name, **dict(zip(UN, a)), "U": np.mean(a)}
            if name == "rata-rata":
                rng = np.random.default_rng(42)
                idx = [rng.integers(0, len(Y), len(Y)) for _ in range(N_BOOT)]
                base = np.array([np.mean(u(tf[i], Y[i])) for i in idx])
                row["U_lo"], row["U_hi"] = np.percentile(base, [2.5, 97.5])
                e02 = load(f"{RUNS['E02']}_s{seed}")
                if e02 is not None:
                    d = np.array([np.mean(u(e02[i][:, UNSEEN_IDX], Y[i])) for i in idx]) - base
                    row["E02_minus"] = np.mean(u(e02[:, UNSEEN_IDX])) - row["U"]
                    row["d_lo"], row["d_hi"] = np.percentile(d, [2.5, 97.5])
            rows.append(row)
    df = pd.DataFrame(rows)
    out = ROOT / "results/A10_textfree"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "per_seed.csv", index=False, float_format="%.6f", lineterminator="\n")

    md = ["# A10 — Baseline tanpa teks dari I01", "",
          "Satu skor per citra (agregasi 10 probabilitas seen I01) dipakai untuk keempat kelas unseen. Analisis eksploratif",
          "(post-hoc), tanpa training. CI 95% = 1.000 resample per citra. Std sampel (ddof = 1).", "",
          "| Agregasi | Seed | U [CI 95%] | " + " | ".join(UN) + " | E02 − baseline [CI 95%] |",
          "|---|---:|---|" + "---:|" * 4 + "---|"]
    for r in df.to_dict("records"):
        ci = f" [{r['U_lo']:.3f}, {r['U_hi']:.3f}]" if r["U_lo"] == r["U_lo"] else ""
        d = f"{r['E02_minus']:+.3f} [{r['d_lo']:+.3f}, {r['d_hi']:+.3f}]" if r["E02_minus"] == r["E02_minus"] else "—"
        md.append(f"| {r['agregasi']} | {r['seed']} | {r['U']:.3f}{ci} | " + " | ".join(f"{r[k]:.3f}" for k in UN) + f" | {d} |")
    md += ["", "## Ringkasan 3 seed", "", "| | U | Rentang | " + " | ".join(UN) + " |", "|---|---|---|" + "---|" * 4]
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
    for name, g in df.groupby("agregasi", sort=False):
        md.append(f"| Tanpa teks ({name}) | {ms(g.U)} | {g.U.min():.3f}–{g.U.max():.3f} | " + " | ".join(ms(g[k]) for k in UN) + " |")
    for k, p in RUNS.items():
        s = [load(f"{p}_s{x}") for x in SEEDS]
        if any(x is None for x in s):
            continue
        a = np.array([u(x[:, UNSEEN_IDX]) for x in s])
        md.append(f"| {k} | {ms(a.mean(1))} | {a.mean(1).min():.3f}–{a.mean(1).max():.3f} | " + " | ".join(ms(a[:, j]) for j in range(4)) + " |")
    text = "\n".join(md) + "\n"
    (out / "textfree.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
