"""Metrik evaluasi + bootstrap (docs/plan/04_evaluation.md §9, format metrics.json §12.3).

Semua fungsi menerima y (N × 14, 0/1) dan skor (N × 14, probabilitas) berurutan labels.py.
- mAUROC_S / mAUROC_U: rata-rata AUROC seen (10) / unseen (4); H = harmonic mean keduanya.
- zsl_mAUROC_U (sekunder): setting ZSL, kandidat hanya 4 unseen → softmax atas logit antar 4 unseen.
- P/R/F1@k: GZSL top-k dari 14 penyakit per citra, micro-average; `gzsl_at_k_findings` sama tetapi hanya
  citra dengan ≥ 1 label (pembanding kasar Hayat dkk., yang tampaknya membuang No Finding).
- Label tanpa positif (mis. subset smoke) → AUROC NaN, rata-rata pakai nanmean.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from common.labels import LABELS, SEEN_IDX, UNSEEN_IDX

N_BOOT = 1000


def per_label(fn, y, s):
    return np.array([fn(y[:, c], s[:, c]) if 0 < y[:, c].sum() < len(y) else np.nan for c in range(y.shape[1])])


def harmonic(S, U):
    return 2 * S * U / (S + U) if S + U > 0 else 0.0


def zsl_scores(s):
    p = np.clip(s[:, UNSEEN_IDX], 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))  # skor tersimpan = sigmoid → kembalikan ke logit sebelum softmax
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def core(y, s):
    """Metrik utama yang di-bootstrap: (mAUROC_S, mAUROC_U, H)."""
    auc = per_label(roc_auc_score, y, s)
    S, U = np.nanmean(auc[SEEN_IDX]), np.nanmean(auc[UNSEEN_IDX])
    return S, U, harmonic(S, U)


def topk_prf(y, s, k):
    top = np.argsort(-s, axis=1)[:, :k]
    hit = np.take_along_axis(y, top, axis=1).sum()
    P, R = hit / (k * len(y)), hit / max(y.sum(), 1)
    return {"P": float(P), "R": float(R), "F1": float(harmonic(P, R))}


def bootstrap_ci(y, s, n_boot=N_BOOT, seed=42):
    """95% CI percentile untuk (mAUROC_S, mAUROC_U, H) dengan resample citra."""
    rng, n = np.random.default_rng(seed), len(y)
    stats = np.array([core(y[i], s[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return np.nanpercentile(stats, [2.5, 97.5], axis=0).T  # 3 × 2


def paired_bootstrap(y, s_a, s_b, metric="mAUROC_U", n_boot=N_BOOT, seed=42):
    """Selisih metrik (a − b) pada resample citra yang sama; return dict delta, ci, p (proporsi delta ≤ 0)."""
    j = ["mAUROC_S", "mAUROC_U", "H"].index(metric)
    rng, n = np.random.default_rng(seed), len(y)
    d = np.array([core(y[i], s_a[i])[j] - core(y[i], s_b[i])[j] for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return {"delta": float(core(y, s_a)[j] - core(y, s_b)[j]), "ci": np.nanpercentile(d, [2.5, 97.5]).tolist(),
            "p_le_0": float(np.nanmean(d <= 0))}


def test_metrics(y, s, n_boot=N_BOOT, seen_only=False):
    if seen_only:
        return seen_only_metrics(y, s, n_boot)
    auc = per_label(roc_auc_score, y, s)
    S, U, H = core(y, s)
    ci = bootstrap_ci(y, s, n_boot)
    return {
        "auroc": {l: float(a) for l, a in zip(LABELS, auc)},
        "mAUROC_S": float(S), "mAUROC_U": float(U), "H": float(H),
        "mAUROC_S_ci": ci[0].tolist(), "mAUROC_U_ci": ci[1].tolist(), "H_ci": ci[2].tolist(),
        "zsl_mAUROC_U": float(np.nanmean(per_label(roc_auc_score, y[:, UNSEEN_IDX], zsl_scores(s)))),
        "gzsl_at_k": {f"k{k}": topk_prf(y, s, k) for k in (2, 3)},
        "gzsl_at_k_findings": {f"k{k}": topk_prf(y[y.sum(1) > 0], s[y.sum(1) > 0], k) for k in (2, 3)},
        "mAP": float(np.nanmean(per_label(average_precision_score, y, s))),
    }


def val_mauroc_s(y, s):
    """Kriteria pemilihan model (§8.3): hanya label seen."""
    return float(np.nanmean(per_label(roc_auc_score, y[:, SEEN_IDX], s[:, SEEN_IDX])))


def seen_only_metrics(y, s, n_boot=N_BOOT):
    auc = per_label(roc_auc_score, y[:, SEEN_IDX], s[:, SEEN_IDX])
    rng = np.random.default_rng(42)
    samples = [val_mauroc_s(y[i], s[i]) for i in
               (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return {"auroc": {label: float(auc[SEEN_IDX.index(c)]) if c in SEEN_IDX else None
                      for c, label in enumerate(LABELS)},
            "mAUROC_S": float(np.nanmean(auc)), "mAUROC_S_ci": np.nanpercentile(samples, [2.5, 97.5]).tolist(),
            "mAUROC_U": None, "H": None, "mAUROC_U_ci": [None, None], "H_ci": [None, None],
            "zsl_mAUROC_U": None, "mAP": None,
            "gzsl_at_k": {f"k{k}": dict.fromkeys(("P", "R", "F1")) for k in (2, 3)},
            "gzsl_at_k_findings": {f"k{k}": dict.fromkeys(("P", "R", "F1")) for k in (2, 3)}}


def build_metrics(run_id, y_val, s_val, y_test, s_test, best_epoch=None, train_time_min=0.0, n_boot=N_BOOT,
                  seen_only=False):
    return {"run_id": run_id, "best_epoch": best_epoch, "val": {"mAUROC_S": val_mauroc_s(y_val, s_val)},
            "test": test_metrics(y_test, s_test, n_boot, seen_only=seen_only),
            "train_time_min": round(float(train_time_min), 2)}


def save_run(out_dir, config_text, metrics, s_val, s_test, log_text, checkpoint_link):
    """Tulis 6 file results/<run_id>/ (§12.3)."""
    import json
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(config_text)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.save(out / "scores_val.npy", s_val.astype(np.float32))
    np.save(out / "scores_test.npy", s_test.astype(np.float32))
    (out / "log.txt").write_text(log_text)
    (out / "checkpoint_link.txt").write_text(checkpoint_link + "\n")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = (rng.random((2000, 14)) < 0.2).astype(int)
    perfect, rand = y + rng.random(y.shape) * 0.5, rng.random(y.shape)
    m = build_metrics("selfcheck", y, perfect, y, perfect, 1, n_boot=50)["test"]
    assert m["mAUROC_S"] == m["mAUROC_U"] == m["H"] == 1.0 and m["zsl_mAUROC_U"] > 0.9, m
    r = test_metrics(y, rand, n_boot=50)
    assert abs(r["mAUROC_S"] - 0.5) < 0.03 and abs(r["mAUROC_U"] - 0.5) < 0.05, r
    assert r["mAUROC_U_ci"][0] < r["mAUROC_U"] < r["mAUROC_U_ci"][1]
    assert set(m) == {"auroc", "mAUROC_S", "mAUROC_U", "H", "mAUROC_S_ci", "mAUROC_U_ci", "H_ci",
                      "zsl_mAUROC_U", "gzsl_at_k", "gzsl_at_k_findings", "mAP"} and list(m["auroc"]) == LABELS
    pb = paired_bootstrap(y, perfect, rand, n_boot=50)
    assert pb["delta"] > 0.4 and pb["ci"][0] > 0 and pb["p_le_0"] == 0, pb
    yk = np.zeros((1, 14), int); yk[0, [0, 1]] = 1
    assert topk_prf(yk, np.arange(14)[::-1][None].astype(float), 2) == {"P": 1.0, "R": 1.0, "F1": 1.0}
    yf = np.zeros((2, 14), int); yf[1, [0, 1]] = 1  # baris 0 = No Finding
    sf = np.tile(np.arange(14)[::-1].astype(float), (2, 1))
    mf = test_metrics(yf, sf, n_boot=2)
    assert mf["gzsl_at_k"]["k2"]["P"] == 0.5 and mf["gzsl_at_k_findings"]["k2"]["P"] == 1.0, mf
    y1 = y.copy(); y1[:, 13] = 0  # label tanpa positif → NaN, tidak merusak rata-rata
    assert np.isnan(test_metrics(y1, rand, n_boot=10)["auroc"]["Hernia"])
    print("evaluate OK", {k: round(r[k], 3) for k in ["mAUROC_S", "mAUROC_U", "H", "zsl_mAUROC_U", "mAP"]})
