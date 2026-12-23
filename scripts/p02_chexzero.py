"""P02 · CheXzero zero-shot transfer (MIMIC-CXR pretrained CLIP ViT-B/32, Tiu et al., 2022).

    python -m pip install -r scripts/requirements-p02.txt
    python scripts/p02_chexzero.py --weights /path/to/best_64_5e-05_original_22000_0.864.pt --smoke
    python scripts/p02_chexzero.py --weights /path/to/chexzero_checkpoints/ --out /kaggle/working/results

Tanpa training atau pemilihan model. Mendukung satu file checkpoint .pt atau folder berisi
beberapa checkpoint .pt (ensemble rata-rata probabilitas seperti paper asli).
Prompt mengikuti Tiu et al. (2022): "{label}" vs "no {label}" dengan softmax berpasangan.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import find_image_dir
from common.evaluate import test_metrics, N_BOOT
from common.labels import LABELS

RUN = "P02_chexzero_test"
REPO_URL = "https://github.com/rajpurkarlab/CheXzero"


def prompt_pairs():
    """Pasangan prompt positif/negatif CheXzero dari nama klinis T1."""
    names = json.loads((ROOT / "texts/T1/labels.json").read_text())
    if set(names) != set(LABELS):
        raise ValueError("Label T1 tidak sesuai common.labels")
    return {label: [names[label], f"no {names[label]}"] for label in LABELS}


def list_checkpoints(path: Path):
    if path.is_file():
        return [path]
    ckpts = sorted(path.glob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"Tidak ada file .pt di {path}")
    return ckpts


class TestImages(Dataset):
    def __init__(self, paths, preprocess):
        self.paths, self.preprocess = paths, preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.preprocess(Image.open(self.paths[i]).convert("RGB"))


def load_clip_model(ckpt_path: Path, device):
    import clip
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, preprocess


def predict_single(paths, pairs, ckpt_path: Path, device, batch_size, workers):
    import clip
    model, preprocess = load_clip_model(ckpt_path, device)
    pos_tokens = clip.tokenize([pairs[l][0] for l in LABELS]).to(device)
    neg_tokens = clip.tokenize([pairs[l][1] for l in LABELS]).to(device)
    with torch.inference_mode():
        pos_emb = model.encode_text(pos_tokens).float()
        neg_emb = model.encode_text(neg_tokens).float()
        pos_emb = pos_emb / pos_emb.norm(dim=-1, keepdim=True)
        neg_emb = neg_emb / neg_emb.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp().float()

    loader = DataLoader(TestImages(paths, preprocess), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    batches = []
    with torch.inference_mode():
        for i, images in enumerate(loader, 1):
            img_emb = model.encode_image(images.to(device, non_blocking=True)).float()
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            pos_logits = logit_scale * (img_emb @ pos_emb.T)
            neg_logits = logit_scale * (img_emb @ neg_emb.T)
            # Softmax berpasangan [pos, neg] → probabilitas kelas positif di [0, 1]
            probs = torch.softmax(torch.stack([pos_logits, neg_logits], dim=-1), dim=-1)[..., 0]
            batches.append(probs.cpu())
            if i == 1 or i % 100 == 0 or i == len(loader):
                print(f"CheXzero ({ckpt_path.name}) batch {i}/{len(loader)}", flush=True)
    return torch.cat(batches).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True,
                        help="Path ke file .pt CheXzero atau folder berisi beberapa .pt (ensemble)")
    parser.add_argument("--checkpoint-url", default=REPO_URL,
                        help="URL rujukan checkpoint CheXzero untuk checkpoint_link.txt")
    parser.add_argument("--image-dir", type=Path, help="Direktori PNG NIH")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Uji 8 citra tanpa menyimpan hasil final")
    args = parser.parse_args()

    dest = args.out / RUN
    if not args.smoke and (dest.exists() or dest.with_suffix(".zip").exists()):
        parser.error(f"Hasil sudah ada di {args.out}. Gunakan --out lain agar tidak tertimpa.")

    df = pd.read_csv(ROOT / "splits/test.csv")
    if len(df) != 25596 or not df["Image Index"].is_unique or not df[LABELS].isin([0, 1]).all().all():
        raise ValueError("Periksa split test NIH dan 14 label")
    if args.smoke:
        df = df.head(8)

    images = args.image_dir or find_image_dir()
    paths = [images / filename for filename in df["Image Index"]]
    if not paths[0].is_file():
        raise FileNotFoundError(paths[0])

    ckpts = list_checkpoints(args.weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = prompt_pairs()
    print(f"{RUN} | {device} | {len(paths)} citra | {len(ckpts)} checkpoint", flush=True)

    start = time.monotonic()
    all_scores = [predict_single(paths, pairs, c, device, args.batch_size, args.workers) for c in ckpts]
    scores = np.mean(all_scores, axis=0).astype(np.float32)
    elapsed = (time.monotonic() - start) / 60
    if scores.shape != (len(paths), len(LABELS)) or not np.isfinite(scores).all():
        raise ValueError("Skor CheXzero tidak valid")
    if args.smoke:
        print("Smoke OK", scores.shape, "rentang skor", float(scores.min()), float(scores.max()))
        return

    print("Menghitung bootstrap 95% per citra...", flush=True)
    test = test_metrics(df[LABELS].to_numpy(), scores, n_boot=N_BOOT)
    metrics = dict(run_id=RUN, test=test, inference_time_min=round(elapsed, 3))
    config = dict(run_id=RUN, experiment="P02", model="chexzero", backbone="ViT-B/32",
                  protocol="VLP Zero-Shot Transfer (MIMIC-CXR pretrained)",
                  checkpoints=[c.name for c in ckpts], test_split="test", n_test=len(df),
                  labels=LABELS, text="T1 pos/neg prompt ('{label}' vs 'no {label}')",
                  aggregation="pairwise softmax" + (" ensemble mean" if len(ckpts) > 1 else ""),
                  batch_size=args.batch_size, num_workers=args.workers, image_dir=str(images),
                  n_boot=N_BOOT, bootstrap_seed=42, device=str(device))
    summary = " ".join(f"{k}={test[k]:.5f}" for k in ("mAUROC_S", "mAUROC_U", "H"))
    log = f"{RUN} | {device} | test {len(df)} | {len(ckpts)} ckpt | inference {elapsed:.2f} min | {summary}"
    dest.mkdir(parents=True)
    np.save(dest / "scores_test.npy", scores)
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    (dest / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (dest / "prompts.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (dest / "checkpoint_link.txt").write_text(args.checkpoint_url + "\n")
    (dest / "log.txt").write_text(log + "\n")
    print(log)
    print(shutil.make_archive(str(dest), "zip", root_dir=args.out, base_dir=RUN))


if __name__ == "__main__":
    main()

