"""P02: CheXzero single-checkpoint zero-shot transfer on the fixed NIH test split."""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import find_image_dir
from common.evaluate import test_metrics
from common.labels import LABELS

RUN = "P02_chexzero_test"
SOURCE = "https://drive.google.com/drive/folders/1makFLiEMbSleYltaRxw81aBhEDMpVwno"


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            pixels = TF.pil_to_tensor(image.convert("L")).float().expand(3, -1, -1)
        pixels = (pixels - 101.48761) / 83.43944
        return TF.resize(pixels, [224, 224], interpolation=TF.InterpolationMode.BICUBIC,
                         antialias=True)


def main():
    import clip
    from clip.model import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--weights", required=True, type=Path,
                        help="Single CheXzero .pt checkpoint or directory of checkpoints")
    parser.add_argument("--checkpoint-url", default=SOURCE)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    checkpoints = [args.checkpoint] if args.checkpoint.is_file() else sorted(args.checkpoint.glob("*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No CheXzero checkpoints in {args.checkpoint}")
    dest = args.out / RUN
    if not args.smoke and (dest.exists() or dest.with_suffix(".zip").exists()):
        raise FileExistsError(dest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = json.loads((ROOT / "texts/T1/labels.json").read_text())
    pairs = {label: [names[label], "no " + names[label]] for label in LABELS}
    tokens = clip.tokenize([prompt for pair in pairs.values() for prompt in pair]).to(device)

    df = pd.read_csv(ROOT / "splits/test.csv")
    assert len(df) == 25596 and df["Image Index"].is_unique
    if args.smoke:
        df = df.head(8)
    image_dir = args.image_dir or find_image_dir()
    loader = DataLoader(Images([image_dir / f for f in df["Image Index"]]),
                        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    start = time.monotonic()
    predictions = []
    for checkpoint in checkpoints:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        model = build_model(state).to(device).eval()
        if device.type == "cpu":
            model.float()
        assert model.visual.input_resolution == 224 and model.visual.conv1.kernel_size == (32, 32)
        batches = []
        with torch.inference_mode():
            text = F.normalize(model.encode_text(tokens).float(), dim=-1)
            for i, images in enumerate(loader, 1):
                visual = F.normalize(model.encode_image(images.to(device, non_blocking=True)).float(), dim=-1)
                cosine = (visual @ text.T).reshape(-1, len(LABELS), 2)
                batches.append(cosine.softmax(dim=-1)[:, :, 0].cpu())
                if i % 50 == 0 or i == len(loader):
                    print(f"CheXzero ({checkpoint.name}) batch {i}/{len(loader)}", flush=True)
        predictions.append(torch.cat(batches).numpy())
        del model, state
    scores = predictions[0] if len(predictions) == 1 else np.mean(predictions, axis=0)
    elapsed = (time.monotonic() - start) / 60
    assert scores.shape == (len(df), len(LABELS)) and np.isfinite(scores).all()
    if args.smoke:
        print("Smoke OK:", scores.shape, scores.min(), scores.max())
        return
    print("Computing test metrics and 1000 bootstrap resamples...", flush=True)
    test = test_metrics(df[LABELS].to_numpy(), scores, n_boot=1000)
    digests = {}
    for checkpoint in checkpoints:
        with checkpoint.open("rb") as f:
            digests[checkpoint.name] = hashlib.file_digest(f, "sha256").hexdigest()
    cfg = dict(run_id=RUN, experiment="P02", model="chexzero", backbone="ViT-B/32",
               protocol="VLP Zero-Shot Transfer (MIMIC-CXR pretrained)",
               checkpoints=[checkpoint.name for checkpoint in checkpoints],
               checkpoint_sha256=digests, text="T1 positive/negative prompts", labels=LABELS,
               test_split="test", n_test=len(df), resize=224, mean=101.48761, std=83.43944,
               aggregation="positive probability from unscaled pairwise cosine softmax",
               batch_size=args.batch_size, num_workers=args.workers, image_dir=str(image_dir),
               n_boot=1000, bootstrap_seed=42, device=str(device))
    dest.mkdir(parents=True)
    np.save(dest / "scores_test.npy", scores)
    (dest / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (dest / "metrics.json").write_text(json.dumps(dict(run_id=RUN, test=test, inference_time_min=elapsed),
                                                   indent=2, allow_nan=False) + "\n")
    (dest / "prompts.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (dest / "checkpoint_link.txt").write_text(args.checkpoint_url + "\n")
    message = f"{RUN} | {device} | {len(df)} images | {elapsed:.2f} min | " + " ".join(
        f"{k}={test[k]:.5f}" for k in ("mAUROC_S", "mAUROC_U", "H"))
    (dest / "log.txt").write_text(message + "\n")
    print(message)
    print(shutil.make_archive(str(dest), "zip", root_dir=args.out, base_dir=RUN))


if __name__ == "__main__":
    main()
