"""F04: split per pasien + filter unseen (docs/plan/01_data.md §5.3–5.5).

python scripts/make_splits.py --csv data/Data_Entry_2017.csv
Output: splits/{train,val,test}.csv, results/data_stats.json
        splits/{train,val}_full.csv: pasien sama tanpa filter unseen, hanya untuk upper bound supervised (E08)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.labels import LABELS, SEEN, UNSEEN  # noqa: E402

VAL_FRAC, SEED = 0.10, 42


def main(csv_path):
    df = pd.read_csv(csv_path, usecols=["Image Index", "Finding Labels", "Patient ID"])
    found = set("|".join(df["Finding Labels"]).split("|")) - {"No Finding"}
    assert found == set(LABELS), f"label CSV tidak cocok dengan labels.py: {found ^ set(LABELS)}"
    for l in LABELS:
        df[l] = df["Finding Labels"].str.split("|").apply(lambda s: int(l in s))
    df = df.drop(columns="Finding Labels")

    trval_ids = (ROOT / "splits/train_val_list.txt").read_text().split()
    test_ids = (ROOT / "splits/test_list.txt").read_text().split()
    assert not set(trval_ids) & set(test_ids)
    df = df.set_index("Image Index")
    missing = set(trval_ids + test_ids) - set(df.index)
    assert not missing, f"{len(missing)} citra di split list tidak ada di CSV"
    trval, test = df.loc[trval_ids].reset_index(), df.loc[test_ids].reset_index()

    patients = np.sort(trval["Patient ID"].unique())
    rng = np.random.default_rng(SEED)
    val_pat = set(rng.choice(patients, size=round(VAL_FRAC * len(patients)), replace=False))
    is_val = trval["Patient ID"].isin(val_pat)
    train_all, val_all = trval[~is_val], trval[is_val]

    # inductive ZSL: buang citra train/val yang memiliki label unseen apa pun
    train = train_all[train_all[UNSEEN].sum(axis=1) == 0]
    val = val_all[val_all[UNSEEN].sum(axis=1) == 0]

    p = {k: set(v["Patient ID"]) for k, v in [("train", train), ("val", val), ("test", test)]}
    assert not (p["train"] & p["val"] or p["train"] & p["test"] or p["val"] & p["test"]), "pasien bocor"
    assert train[UNSEEN].values.sum() == 0 and val[UNSEEN].values.sum() == 0

    cols = ["Image Index", "Patient ID"] + LABELS
    stats = {"seed": SEED, "val_frac_patients": VAL_FRAC, "seen": SEEN, "unseen": UNSEEN}
    for name, d, before in [("train", train, train_all), ("val", val, val_all), ("test", test, test),
                            ("train_full", train_all, train_all), ("val_full", val_all, val_all)]:
        d[cols].to_csv(ROOT / f"splits/{name}.csv", index=False)
        stats[name] = {
            "n_images": len(d), "n_patients": d["Patient ID"].nunique(),
            "n_removed_unseen": len(before) - len(d),
            "n_no_finding": int((d[LABELS].sum(axis=1) == 0).sum()),
            "label_counts": {l: int(d[l].sum()) for l in LABELS},
        }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ["train", "val", "test"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data/Data_Entry_2017.csv"))
    main(ap.parse_args().csv)
