"""P01 · VLP zero-shot transfer (MIMIC-CXR), adaptasi Xplainer dengan observasi T3.

    python -m pip install -r scripts/requirements-p01.txt
    python scripts/p01_biovil.py --smoke
    python scripts/p01_biovil.py --out /kaggle/working/results

Tanpa training atau pemilihan model. S/U hanya pengelompokan label untuk evaluasi.
Rujukan: https://arxiv.org/abs/2303.13391 (persamaan 1).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import find_image_dir
from common.evaluate import test_metrics, N_BOOT
from common.labels import LABELS

RUN = "P01_biovil_xplainer_test"
MODEL = "microsoft/BiomedVLP-CXR-BERT-specialized"
REV = "d233f2f4e145bba80c80c60af67349873b81c623"  # v1.1
IMAGE_WEIGHTS = "biovil_image_resnet50_proj_size_128.pt"


def prompt_pairs():
    observations = json.loads((ROOT / "texts/T3/validated.json").read_text())
    names = json.loads((ROOT / "texts/T1/labels.json").read_text())
    if set(observations) != set(LABELS) or set(names) != set(LABELS):
        raise ValueError("Label prompt tidak sesuai common.labels")
    pairs = {}
    for label in LABELS:
        # Setiap observasi T3 berupa kalimat lengkap, bukan frasa nominal.
        findings = observations[label]
        if not findings or any(not s.strip() for s in findings):
            raise ValueError(f"Observasi kosong untuk {label}")
        pairs[label] = [
            [f"{s.strip()} This finding indicating {names[label]} is {state}."
             for state in ("present", "absent")]
            for s in findings
        ]
    return pairs


def weights_dir(local):
    if local:
        return local
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        MODEL, revision=REV, allow_patterns=[IMAGE_WEIGHTS, "pytorch_model.bin", "config.json",
                                            "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]
    ))


def encode_prompts(pairs, weights, device):
    from health_multimodal.text.model import CXRBertTokenizer, CXRBertModel
    tokenizer = CXRBertTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = CXRBertModel.from_pretrained(str(weights), local_files_only=True).eval().to(device)
    prompts = [s for label in LABELS for pair in pairs[label] for s in pair]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 16):
            batch = tokenizer(prompts[start:start+16], padding=True, return_tensors="pt")
            vectors.append(model.get_projected_text_embeddings(
                batch.input_ids.to(device), batch.attention_mask.to(device), normalize_embeddings=True))
    return torch.cat(vectors).reshape(-1, 2, 128)


class TestImages(Dataset):
    def __init__(self, paths):
        from health_multimodal.image.data.transforms import create_chest_xray_transform_for_inference
        self.transform = create_chest_xray_transform_for_inference(resize=512, center_crop_size=480)
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from health_multimodal.image.data.io import load_image
        return self.transform(load_image(self.paths[i]))


def aggregate(features, text, counts):
    # Softmax positif vs negatif per observasi. Eksponensial mempertahankan
    # urutan skor mean log-probability Xplainer dan memberi rentang [0, 1].
    cosine = torch.einsum("bd,opd->bop", F.normalize(features.float(), dim=-1), text)
    logp = F.log_softmax(cosine, dim=-1)[:, :, 0]
    return torch.stack([group.mean(1).exp() for group in logp.split(counts, dim=1)], dim=1)


def predict(paths, pairs, weights, device, batch_size, workers):
    from health_multimodal.image.model.pretrained import get_biovil_image_encoder
    text = encode_prompts(pairs, weights, device)
    counts = [len(pairs[k]) for k in LABELS]
    model = get_biovil_image_encoder(pretrained=False)
    model.load_state_dict(torch.load(weights / IMAGE_WEIGHTS, map_location="cpu", weights_only=True))
    model.eval().to(device)
    loader = DataLoader(TestImages(paths), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    batches = []
    with torch.inference_mode():
        for i, images in enumerate(loader, 1):
            output = model(images.to(device, non_blocking=True))
            batch = aggregate(output.projected_global_embedding, text, counts)
            batches.append(batch.cpu())
            if i == 1 or i % 50 == 0 or i == len(loader):
                print(f"BioViL batch {i}/{len(loader)}", flush=True)
    scores = torch.cat(batches).numpy()
    if scores.shape != (len(paths), len(LABELS)) or not np.isfinite(scores).all():
        raise ValueError("Skor BioViL tidak valid")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, help="Direktori PNG NIH seperti E04")
    parser.add_argument("--weights-dir", type=Path, help="Snapshot BioViL v1.1 lokal untuk mode offline")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = prompt_pairs()
    print(RUN, device, len(paths), "citra", flush=True)
    weights = weights_dir(args.weights_dir)
    start = time.monotonic()
    scores = predict(paths, pairs, weights, device, args.batch_size, args.workers)
    elapsed = (time.monotonic() - start) / 60
    if args.smoke:
        print("Smoke OK", scores.shape, "rentang skor", scores.min(), scores.max())
        return

    print("Menghitung bootstrap 95% per citra...", flush=True)
    test = test_metrics(df[LABELS].to_numpy(), scores, n_boot=N_BOOT)
    metrics = dict(run_id=RUN, test=test, inference_time_min=round(elapsed, 3))
    config = dict(run_id=RUN, experiment="P01", model="biovil", backbone="resnet50",
                  protocol="VLP Zero-Shot Transfer (MIMIC-CXR pretrained)", checkpoint=MODEL,
                  revision=REV, test_split="test", n_test=len(df), labels=LABELS,
                  text="T3 validated + T1 label names", aggregation="geometric mean of pairwise softmax",
                  resize=512, center_crop=480, batch_size=args.batch_size, num_workers=args.workers,
                  image_dir=str(images), n_boot=N_BOOT, bootstrap_seed=42, device=str(device))
    summary = " ".join(f"{k}={test[k]:.5f}" for k in ("mAUROC_S", "mAUROC_U", "H"))
    log = f"{RUN} | {device} | test {len(df)} | inference {elapsed:.2f} min | {summary}"
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    dest.mkdir(parents=True)
    np.save(dest / "scores_test.npy", scores)
    (dest / "metrics.json").write_text(payload + "\n")
    (dest / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (dest / "prompts.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (dest / "checkpoint_link.txt").write_text(f"https://huggingface.co/{MODEL}/tree/{REV}\n")
    (dest / "log.txt").write_text(log + "\n")
    print(log)
    print(shutil.make_archive(str(dest), "zip", root_dir=args.out, base_dir=RUN))


if __name__ == "__main__":
    main()
