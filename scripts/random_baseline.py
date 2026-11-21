"""E09 lower bound (docs/plan/04_evaluation.md §9.4): skor acak uniform untuk val/test.

    python scripts/random_baseline.py [--seed 42] [--out results]
Hanya membaca label dari splits/*.csv (tidak butuh citra/GPU).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.evaluate import build_metrics, save_run  # noqa: E402
from common.labels import LABELS  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    run_id = f"E09_random_s{a.seed}"
    t0, rng = time.time(), np.random.default_rng(a.seed)
    y = {s: pd.read_csv(ROOT / "splits" / f"{s}.csv")[LABELS].values for s in ["val", "test"]}
    s = {k: rng.random(v.shape) for k, v in y.items()}
    m = build_metrics(run_id, y["val"], s["val"], y["test"], s["test"], best_epoch=None)
    t = m["test"]
    log = f"{run_id}: uniform random scores, seed {a.seed}, {time.time() - t0:.1f}s\n" \
          f"val mAUROC_S {m['val']['mAUROC_S']:.4f} | test S {t['mAUROC_S']:.4f} U {t['mAUROC_U']:.4f} H {t['H']:.4f}\n"
    cfg = f"run_id: {run_id}\nexperiment: E09\nmodel: random\nseed: {a.seed}\n"
    save_run(Path(a.out) / run_id, cfg, m, s["val"], s["test"], log, "none (no model)")
    assert all(abs(t[k] - 0.5) < 0.03 for k in ["mAUROC_S", "mAUROC_U", "H"]), "baseline acak harus ≈ 0.5"
    print(log, end="")
