"""Grad-CAM pada citra test positif penyakit unseen (docs/plan/04_evaluation.md, task F17 / A06).

    python scripts/gradcam.py --config configs/fathur/E01_T1_bce_densenet121_s42.yaml \
        --ckpt checkpoints/E01_T1_bce_densenet121_s42/best.pt [--n 5] [--image_dir data/images-224]

Target = logit ZSL kelas c (cos(v, T_c)/τ + b), jadi peta menjelaskan skor dari embedding teks, bukan classifier.
Target layer: blok fitur terakhir (DenseNet `features`, ResNet `layer4`). Citra = n positif per label unseen,
diambil acak (seed config) dari split test; hanya analisis, tidak menyentuh training/pemilihan model.
Output: results/<run_id>/gradcam/<Label>.png (baris atas citra, baris bawah overlay) + scores.csv.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import build_transform, find_image_dir  # noqa: E402
from common.labels import LABELS, UNSEEN, UNSEEN_IDX  # noqa: E402
from common.model import build_model  # noqa: E402
from common.train import load_config  # noqa: E402


def target_layer(model):
    bb = model.backbone
    return bb.features if hasattr(bb, "features") else bb.layer4


def gradcam(model, x, cls):
    """x 1×3×H×W, cls indeks label → (cam H×W di [0,1], logit 14)."""
    acts = {}

    def hook(m, i, o):
        o.retain_grad()
        acts["a"] = o
        return o.clone()  # DenseNet memanggil relu(inplace) pada output ini; clone menjaga aktivasi asli

    h = target_layer(model).register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, cls].backward()
    finally:
        h.remove()
    a = acts["a"]
    w = a.grad.mean((2, 3), keepdim=True)  # bobot channel = rata-rata gradien spasial
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy()
    assert cam.shape == x.shape[-2:] and np.isfinite(cam).all() and 0 <= cam.min() and cam.max() <= 1
    return cam, logits.detach()[0]


def main(a):
    cfg = load_config(a.config)
    assert cfg["model"] == "zsl", "Grad-CAM unseen hanya untuk model ZSL"
    emb = torch.load(ROOT / "embeddings" / f"class_emb_{cfg['text']}.pt")
    model = build_model(cfg, emb, pretrained=False)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()  # dropout off; gradien tetap mengalir

    image_dir = Path(a.image_dir or cfg.get("image_dir") or find_image_dir())
    out = Path(a.out) / cfg["run_id"] / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    df, tf, rows = pd.read_csv(ROOT / "splits" / "test.csv"), build_transform(False), []
    for label, cls in zip(UNSEEN, UNSEEN_IDX):
        pick = df[df[label] == 1].sample(a.n, random_state=cfg["seed"])
        fig, ax = plt.subplots(2, a.n, figsize=(2.6 * a.n, 5.6), squeeze=False)
        for j, (_, r) in enumerate(pick.iterrows()):
            img = Image.open(image_dir / r["Image Index"]).convert("RGB")
            cam, logit = gradcam(model, tf(img)[None], cls)
            u = torch.softmax(logit[UNSEEN_IDX], 0)  # sama dengan zsl_mAUROC_U: softmax antar 4 unseen
            p = torch.sigmoid(logit[cls]).item()
            others = [l for l in LABELS if r[l] == 1 and l != label]
            rows.append({"label": label, "image": r["Image Index"], "sigmoid": round(p, 4),
                         "softmax_U": round(u[UNSEEN.index(label)].item(), 4),
                         "top_unseen": UNSEEN[u.argmax().item()], "other_labels": "|".join(others)})
            g = np.asarray(img.resize((224, 224)).convert("L"))
            ax[0, j].imshow(g, cmap="gray")
            ax[0, j].set_title(f"{r['Image Index']}\n+{','.join(others) or '-'}", fontsize=7)
            ax[1, j].imshow(g, cmap="gray")
            ax[1, j].imshow(cam, cmap="jet", alpha=0.4)
            ax[1, j].set_title(f"p={p:.2f} softmaxU={rows[-1]['softmax_U']:.2f}\ntop U: {rows[-1]['top_unseen']}",
                               fontsize=7)
        for x_ in ax.flat:
            x_.axis("off")
        fig.suptitle(f"{cfg['run_id']} | Grad-CAM {label}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{label}.png", dpi=120)
        plt.close(fig)
        print(f"{label}: {out / f'{label}.png'}")
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print(f"scores: {out / 'scores.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=5, help="citra per label unseen (rencana: 3–5)")
    ap.add_argument("--image_dir", default=None, help="default: config image_dir atau dicari di /kaggle/input")
    ap.add_argument("--out", default=str(ROOT / "results"))
    main(ap.parse_args())
