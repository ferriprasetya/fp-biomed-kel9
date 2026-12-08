"""B1: evaluasi checkpoint kode resmi Hayat dkk. (2021) pada split & protokol paper (docs/plan/05_experiments.md §10.1).

    python scripts/hayat_b1.py --hayat_dir <clone CXR-ML-GZSL ter-patch> --ckpt <best_auroc_checkpoint.pth.tar> \
        --data_root <folder berisi Data_Entry_2017.csv dan */images/*.png> --run_id B1a_hayat_released \
        [--train_log <log training>] [--best_epoch N] [--train_time_min M] [--checkpoint_link URL]

Model, transform (Resize 256 + TenCrop 224), dataset (split acak dataset_splits/*.txt, tanpa citra No Finding;
val hanya citra yang semua labelnya seen; test semua kelas) semuanya diambil dari kode Hayat tanpa diubah.
Skrip ini hanya mengumpulkan skor (cosine similarity, 14 kolom; urutan CLASSES Hayat = common.labels.LABELS)
dan menghitung metrik kita (common.evaluate.build_metrics), sehingga angkanya sebanding dengan Tabel 1 paper
(S/U/H) dan bisa ditulis ke results/<run_id>/ sesuai kontrak §12.3. Patch kompatibilitas: docs/experiments/B1/.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.evaluate import build_metrics, save_run  # noqa: E402
from common.labels import LABELS  # noqa: E402


@torch.no_grad()
def collect(model, dl, device):
    """Skor 14 kelas rata-rata TenCrop (sama dengan ChexnetTrainer.test) + label."""
    model.eval()
    ys, ss = [], []
    for x, y in tqdm(dl):
        bs, n_crops, c, h, w = x.size()
        out, _ = model(x.view(-1, c, h, w).to(device), n_crops=n_crops, bs=bs)
        ss.append(out.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys).astype(int), np.concatenate(ss)


def main(a):
    hayat = Path(a.hayat_dir).resolve()
    sys.path.insert(0, str(hayat))
    cwd = os.getcwd()
    os.chdir(hayat)  # path relatif kode Hayat (dataset_splits/, embeddings/)
    try:
        from arguments import parse_args
        from ChexnetTrainer import ChexnetTrainer
        argv = sys.argv
        sys.argv = ["train.py", "--vision-backbone", "densenet121", "--data-root", str(Path(a.data_root).resolve()),
                    "--textual-embeddings", "embeddings/nih_chest_xray_biobert.npy",
                    "--load-from", str(Path(a.ckpt).resolve()), "--batch-size", str(a.batch_size)]
        hargs = parse_args()
        sys.argv = argv
        t0 = time.time()
        trainer = ChexnetTrainer(hargs)
        assert trainer.test_dl.dataset.CLASSES == LABELS, "urutan kelas Hayat berbeda dari common.labels"
        y_val, s_val = collect(trainer.model, trainer.val_dl, trainer.device)
        y_test, s_test = collect(trainer.model, trainer.test_dl, trainer.device)
    finally:
        os.chdir(cwd)

    m = build_metrics(a.run_id, y_val, s_val, y_test, s_test, best_epoch=a.best_epoch,
                      train_time_min=a.train_time_min, n_boot=a.n_boot)
    t = m["test"]
    lines = [f"{a.run_id}: kode resmi Hayat dkk. (CXR-ML-GZSL), checkpoint {Path(a.ckpt).name}",
             f"split Hayat: val {len(y_val)} citra (hanya seen), test {len(y_test)} citra (tanpa No Finding)",
             f"eval {time.time() - t0:.0f}s",
             f"val mAUROC_S {m['val']['mAUROC_S']:.4f}",
             f"test S {t['mAUROC_S']:.4f} {t['mAUROC_S_ci']} | U {t['mAUROC_U']:.4f} {t['mAUROC_U_ci']} | H {t['H']:.4f}",
             "paper (Tabel 1): S 0.79 | U 0.66 | H 0.72"]
    lines += [f"  {k:20s} {v:.4f}" for k, v in t["auroc"].items()]
    log = "\n".join(lines) + "\n"
    if a.train_log:
        log = Path(a.train_log).read_text(encoding="utf-8", errors="replace") + "\n===== evaluasi =====\n" + log
    cfg = yaml.safe_dump({
        "run_id": a.run_id, "experiment": "B1", "model": "hayat_cxr_ml_gzsl", "backbone": "densenet121",
        "text": "BioBERT nama label (embeddings/nih_chest_xray_biobert.npy, repo Hayat)",
        "loss": "beta_rank*rank + beta_con*con; L_align dihitung tetapi dikali 0.0 di zsl_models.py",
        "beta_rank": 1, "beta_map": 0.01, "beta_con": 0.01, "neg_penalty": 0.20, "lr": 1.0e-4, "batch_size": 16,
        "epochs": 40, "optimizer": "Adam wd 1e-5, ReduceLROnPlateau(val loss, factor 0.1, patience 5)",
        "seed": a.seed, "split": "dataset_splits/{train,val,test}.txt repo Hayat (acak, bukan per pasien)",
        "selection": "best_auroc = mean AUROC val; val hanya citra yang semua labelnya seen",
        "resize": 256, "crop": 224, "eval_crops": "TenCrop",
        "image_source": "khanfashee/nih-chest-x-ray-14-224x224-resized (224 di-resize ke 256)",
        "ckpt": Path(a.ckpt).name}, sort_keys=False, allow_unicode=True)
    save_run(Path(a.out) / a.run_id, cfg, m, s_val, s_test, log, a.checkpoint_link)
    np.save(Path(a.out) / a.run_id / "labels_val.npy", y_val.astype(np.int8))
    np.save(Path(a.out) / a.run_id / "labels_test.npy", y_test.astype(np.int8))
    print(log, end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hayat_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--train_log", default=None)
    ap.add_argument("--best_epoch", type=int, default=None)
    ap.add_argument("--train_time_min", type=float, default=0.0)
    ap.add_argument("--checkpoint_link", default="none")
    ap.add_argument("--seed", default="1002 (hardcoded di train.py Hayat)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "results"))
    main(ap.parse_args())
