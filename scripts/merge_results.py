"""Tabel gabungan semua run penuh: results/<run_id>/ → results/summary.csv (docs/plan/06_repo_contracts.md §12.2).

    python scripts/merge_results.py [--results results] [--out results/summary.csv]
    python scripts/merge_results.py --self-check
Tanpa GPU/torch. SMOKE_* dilewati. Urut run_id, bukan ranking. Run tidak valid tidak masuk tabel (exit code 1).
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.evaluate import core, val_mauroc_s  # noqa: E402
from common.labels import LABELS, SEEN_IDX, UNSEEN_IDX  # noqa: E402

FILES = ["config.yaml", "metrics.json", "scores_val.npy", "scores_test.npy", "log.txt", "checkpoint_link.txt"]
ENV_KEYS = {"image_dir", "num_workers"}  # beda mesin, tidak memengaruhi perbandingan


def planned_configs():
    """run_id → config yang seharusnya dipakai (merge seperti common.train.load_config, tanpa impor torch)."""
    base, out = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text()), {}
    for f in (ROOT / "configs").glob("*/*.yaml"):
        run = yaml.safe_load(f.read_text())
        out[run["run_id"]] = {"seed": base["seed"], **run} if run.get("model") == "random" else {**base, **run}
    return out


def read_labels(split, cache={}):
    if split not in cache:
        cache[split] = pd.read_csv(ROOT / "splits" / f"{split}.csv")[LABELS].values
    return cache[split]


def load_run(d, plan):
    """Return (baris tabel, daftar peringatan); ValueError/KeyError jika run tidak valid."""
    # P01 hanya mengukur transfer pada test, tanpa pemilihan checkpoint lewat validasi.
    p01 = d.name == "P01_biovil_xplainer_test"
    p02 = d.name == "P02_chexzero_test"
    inference_only = p01 or p02
    required = (set(FILES) - {"scores_val.npy"}) | {"prompts.json"} if inference_only else FILES
    missing = [f for f in required if not (d / f).is_file()]
    if missing:
        raise ValueError(f"file hilang: {missing}")
    cfg, m = yaml.safe_load((d / "config.yaml").read_text()), json.loads((d / "metrics.json").read_text())
    if not d.name == cfg["run_id"] == m["run_id"]:
        raise ValueError(f"run_id tidak cocok: folder {d.name}, config {cfg['run_id']}, metrics {m['run_id']}")
    if cfg.get("frac", 1.0) != 1.0:
        raise ValueError(f"frac {cfg['frac']}, bukan run penuh")

    model, t, zsl = cfg.get("model"), m["test"], cfg.get("model") == "zsl"
    if p01 and (model != "biovil" or cfg["experiment"] != "P01" or cfg["labels"] != LABELS):
        raise ValueError("config P01 tidak sesuai model atau urutan label")
    seen_only = model == "image_only_seen"
    if p02 and (model != "chexzero" or cfg["experiment"] != "P02" or cfg["labels"] != LABELS):
        raise ValueError("config P02 tidak sesuai model atau urutan label")
    row = {"run_id": d.name, "experiment": cfg["experiment"], "model": model, "text": cfg["text"] if zsl or inference_only else None,
           "loss": cfg.get("loss"), "backbone": cfg.get("backbone"), "center_emb": cfg["center_emb"] if zsl else None,
           "seed": None if inference_only else cfg["seed"], "val_split": None if inference_only else cfg.get("val_split", "val"),
           "best_epoch": None if inference_only else m["best_epoch"], "train_time_min": None if inference_only else m["train_time_min"],
           "val_mAUROC_S": None if inference_only else m["val"]["mAUROC_S"]}
    for k in ["mAUROC_S", "mAUROC_U", "H"]:
        row[k], (row[f"{k}_ci_lo"], row[f"{k}_ci_hi"]) = t[k], t[f"{k}_ci"]
    row |= {"zsl_mAUROC_U": t["zsl_mAUROC_U"], "mAP": t["mAP"]}
    for group, prefix in [("gzsl_at_k", ""), ("gzsl_at_k_findings", "findings_")]:
        row |= {f"{prefix}{s}@{k}": t[group][f"k{k}"][s] for k in (2, 3) for s in ("P", "R", "F1")}
    row |= {f"AUROC_{label}": t["auroc"][label] for label in LABELS}
    bad = [k for k, v in row.items() if isinstance(v, float) and not np.isfinite(v)]
    if bad:
        raise ValueError(f"nilai bukan angka: {bad}")

    scores = {}
    splits = [("test", "test")] if inference_only else [("val", row["val_split"]), ("test", "test")]
    for name, split in splits:
        y, s = read_labels(split), np.load(d / f"scores_{name}.npy")
        if s.shape != y.shape:
            raise ValueError(f"scores_{name}.npy: shape {s.shape} (harus {y.shape})")
        values = s[:, SEEN_IDX] if seen_only else s
        if seen_only and not np.isnan(s[:, UNSEEN_IDX]).all():
            raise ValueError("I01: skor unseen harus NaN")
        if not (np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1):
            raise ValueError(f"scores_{name}.npy: shape {s.shape} (harus {y.shape}) atau nilai di luar 0–1")
        scores[name] = y, s
    if seen_only:
        again, saved = [val_mauroc_s(*scores["test"])], [row["mAUROC_S"]]
        if any(row[k] is not None for k in ("mAUROC_U", "H", "zsl_mAUROC_U")):
            raise ValueError("I01: metrik unseen harus N/A")
    else:
        again = list(core(*scores["test"]))
        saved = [row["mAUROC_S"], row["mAUROC_U"], row["H"]]
    if not inference_only:
        again.append(val_mauroc_s(*scores["val"]))
        saved.append(row["val_mAUROC_S"])
    if not np.allclose(again, saved, atol=1e-4):
        raise ValueError(f"metrics.json {saved} tidak cocok dengan skor {again}")

    warn, want = [], plan.get(d.name)
    if p01:
        if "huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized" not in (d / "checkpoint_link.txt").read_text():
            warn.append("Periksa URL checkpoint BioViL")
        return row, warn
    if p02:
        return row, warn
    if want is None:
        warn.append("tidak ada config dengan run_id ini di configs/")
    else:
        warn += [f"config {k}: {cfg.get(k)!r}, seharusnya {want.get(k)!r}"
                 for k in sorted((cfg.keys() | want.keys()) - ENV_KEYS) if cfg.get(k) != want.get(k)]
    if model != "random" and "kaggle.com/" not in (d / "checkpoint_link.txt").read_text():
        warn.append("checkpoint_link.txt bukan URL Kaggle Dataset")
    return row, warn


def merge(results, plan):
    rows, warns, errors = [], {}, {}
    for d in sorted(p for p in Path(results).iterdir() if p.is_dir() and not p.name.startswith("SMOKE_")):
        try:
            row, w = load_run(d, plan)
        except (ValueError, KeyError, TypeError, AttributeError, OSError, EOFError, yaml.YAMLError) as e:
            errors[d.name] = f"{type(e).__name__}: {e}"
            continue
        rows.append(row)
        if w:
            warns[d.name] = w
    df = pd.DataFrame(rows)
    if rows:
        df["best_epoch"] = df["best_epoch"].astype("Int64")  # E09 kosong, jangan jadi 8.0
        df["seed"] = df["seed"].astype("Int64")
    return df, warns, errors


def self_check():
    src, plan = ROOT / "results" / "E09_random_s42", planned_configs()
    with tempfile.TemporaryDirectory() as tmp:
        def copy(name):
            return Path(shutil.copytree(src, Path(tmp) / name))

        copy("E09_random_s42")
        copy("SMOKE_E09_random_s42")
        copy("salah_nama")
        (copy("file_hilang") / "log.txt").unlink()
        d = copy("metrik_salah")
        (d / "config.yaml").write_text((d / "config.yaml").read_text().replace(src.name, d.name))
        m = json.loads((d / "metrics.json").read_text())
        m["run_id"], m["test"]["mAUROC_U"] = d.name, 0.9
        (d / "metrics.json").write_text(json.dumps(m))
        d = copy("kunci_hilang")
        (d / "config.yaml").write_text((d / "config.yaml").read_text().replace(src.name, d.name))
        m["run_id"] = d.name
        del m["test"]["mAP"]
        (d / "metrics.json").write_text(json.dumps(m))
        df, warns, errors = merge(tmp, plan)
        assert list(df.run_id) == [src.name] and not warns, (df, warns)
        assert set(errors) == {"salah_nama", "file_hilang", "metrik_salah", "kunci_hilang"}, errors
        assert "run_id" in errors["salah_nama"] and "log.txt" in errors["file_hilang"], errors
        assert "tidak cocok dengan skor" in errors["metrik_salah"] and "mAP" in errors["kunci_hilang"], errors
        _, warns, _ = merge(tmp, {src.name: {**plan[src.name], "seed": 1}})
        assert warns[src.name] == ["config seed: 42, seharusnya 1"], warns
    print("merge_results OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary.csv"))
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        sys.exit(self_check())
    plan = planned_configs()
    df, warns, errors = merge(a.results, plan)
    if df.empty:
        sys.exit(f"tidak ada run valid di {a.results}; {errors}")
    df.to_csv(a.out, index=False)
    print(df[["run_id", "val_mAUROC_S", "mAUROC_S", "mAUROC_U", "H"]].round(3).to_string(index=False))
    for name, ws in warns.items():
        print(f"PERINGATAN {name}: {'; '.join(ws)}")
    for name, e in errors.items():
        print(f"DITOLAK {name}: {e}")
    print("Belum ada:", ", ".join(sorted(plan.keys() - set(df.run_id) - errors.keys())) or "-")
    print(f"{len(df)} run → {a.out}")
    sys.exit(1 if errors else 0)
