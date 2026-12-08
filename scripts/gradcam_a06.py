"""A06: Grad-CAM final, perbandingan model T1 (E01) dan config terpilih (E04) (docs/plan/04_evaluation.md).

    python scripts/gradcam_a06.py --image_dir <images-224> \
        --run E01=configs/fathur/E01_T1_bce_densenet121_s42.yaml:<ckpt E01> \
        --run E04=configs/fayyazi/E04_T2_asl_densenet121_s42.yaml:<ckpt E04> [--n 25] [--n_fig 3]

Melengkapi scripts/gradcam.py (yang menulis results/<run_id>/gradcam/<Label>.png per model). Untuk n citra
positif per label unseen dari split test (sampel acak seed config, citra sama untuk semua model):
- CAM untuk ke-4 kelas unseen pada citra yang sama → korelasi Pearson rata-rata antar-pasangan CAM
  (≈ 1 berarti heatmap tidak spesifik kelas: model melihat area yang sama apa pun teks kelasnya);
- prediksi unseen teratas (softmax antar 4 unseen, sama dengan zsl_mAUROC_U) → matriks "label benar × top unseen";
- figur n_fig citra per label: kolom = citra + CAM 4 kelas unseen, satu baris per model.
Output: results/A06_gradcam/ (cam_stats.csv, summary.csv, confusion_<model>.csv, compare_<Label>.png).
Hanya analisis pada test; tidak menyentuh training/pemilihan model.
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
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from common.dataset import build_transform  # noqa: E402
from common.labels import LABELS, UNSEEN, UNSEEN_IDX  # noqa: E402
from common.model import build_model  # noqa: E402
from common.train import load_config  # noqa: E402
from gradcam import gradcam  # noqa: E402


def load(cfg_path, ckpt, device):
    cfg = load_config(cfg_path)
    assert cfg["model"] == "zsl"
    emb = torch.load(ROOT / "embeddings" / f"class_emb_{cfg['text']}.pt")
    model = build_model(cfg, emb, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return cfg, model.to(device).eval()


def mean_pair_corr(cams):
    """cams 4×H×W → rata-rata korelasi Pearson 6 pasangan (nan jika CAM konstan)."""
    f = cams.reshape(len(cams), -1)
    c = np.corrcoef(f)
    iu = np.triu_indices(len(cams), 1)
    return float(np.nanmean(c[iu]))


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = {}
    for spec in a.run:
        name, rest = spec.split("=", 1)
        cfg_path, ckpt = rest.split(".yaml:", 1)  # path Windows boleh mengandung "C:"
        cfg_path += ".yaml"
        runs[name] = load(cfg_path, ckpt, device)
    seed = next(iter(runs.values()))[0]["seed"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, tf = pd.read_csv(ROOT / "splits" / "test.csv"), build_transform(False)
    image_dir = Path(a.image_dir)

    rows, figs = [], {}
    for label in UNSEEN:
        pick = df[df[label] == 1].sample(a.n, random_state=seed)
        for j, (_, r) in enumerate(pick.iterrows()):
            img = Image.open(image_dir / r["Image Index"]).convert("RGB")
            x = tf(img)[None].to(device)
            others = [l for l in LABELS if r[l] == 1 and l != label]
            for name, (cfg, model) in runs.items():
                cams, logit = [], None
                for cls in UNSEEN_IDX:
                    cam, logit = gradcam(model, x, cls)
                    cams.append(cam)
                cams = np.stack(cams)
                u = torch.softmax(logit[UNSEEN_IDX].float(), 0).cpu().numpy()
                rows.append({"model": name, "run_id": cfg["run_id"], "label": label, "image": r["Image Index"],
                             "other_labels": "|".join(others), "top_unseen": UNSEEN[int(u.argmax())],
                             "softmax_U_true": round(float(u[UNSEEN.index(label)]), 4),
                             "cam_pair_corr": round(mean_pair_corr(cams), 4),
                             **{f"softmax_{l}": round(float(p), 4) for l, p in zip(UNSEEN, u)}})
                if j < a.n_fig:
                    figs.setdefault(label, []).append((r["Image Index"], others, name, cams, u,
                                                       np.asarray(img.resize((224, 224)).convert("L"))))
        print(f"{label}: {a.n} citra × {len(runs)} model")

    res = pd.DataFrame(rows)
    res.to_csv(out / "cam_stats.csv", index=False)
    summ = (res.assign(hit=res.top_unseen == res.label)
            .groupby(["model", "label"])
            .agg(n=("image", "size"), top1_unseen_acc=("hit", "mean"), softmax_U_true=("softmax_U_true", "mean"),
                 cam_pair_corr=("cam_pair_corr", "mean"))
            .round(3).reset_index())
    tot = (res.assign(hit=res.top_unseen == res.label).groupby("model")
           .agg(n=("image", "size"), top1_unseen_acc=("hit", "mean"), softmax_U_true=("softmax_U_true", "mean"),
                cam_pair_corr=("cam_pair_corr", "mean")).round(3).reset_index().assign(label="ALL"))
    summ = pd.concat([summ, tot], ignore_index=True)
    summ.to_csv(out / "summary.csv", index=False)
    for name in runs:
        pd.crosstab(res[res.model == name].label, res[res.model == name].top_unseen) \
            .reindex(index=UNSEEN, columns=UNSEEN, fill_value=0).to_csv(out / f"confusion_{name}.csv")

    for label, items in figs.items():
        n_rows = len(items)
        fig, ax = plt.subplots(n_rows, 5, figsize=(12, 2.7 * n_rows), squeeze=False)
        for i, (im_name, others, name, cams, u, g) in enumerate(items):
            ax[i, 0].imshow(g, cmap="gray")
            ax[i, 0].set_title(f"{name} | {im_name}\n+{','.join(others) or '-'}", fontsize=7)
            for k, l in enumerate(UNSEEN):
                ax[i, k + 1].imshow(g, cmap="gray")
                ax[i, k + 1].imshow(cams[k], cmap="jet", alpha=0.4)
                mark = " *" if l == label else ""
                ax[i, k + 1].set_title(f"CAM {l}{mark}\nsoftmaxU={u[k]:.2f}", fontsize=7)
        for x_ in ax.flat:
            x_.axis("off")
        fig.suptitle(f"A06 Grad-CAM | positif {label} | kolom = target kelas unseen (* = label benar)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"compare_{label}.png", dpi=110)
        plt.close(fig)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="nama=config.yaml:checkpoint.pt (boleh berulang)")
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--n", type=int, default=25, help="citra positif per label unseen untuk statistik")
    ap.add_argument("--n_fig", type=int, default=3, help="citra per label yang digambar")
    ap.add_argument("--out", default=str(ROOT / "results" / "A06_gradcam"))
    main(ap.parse_args())
