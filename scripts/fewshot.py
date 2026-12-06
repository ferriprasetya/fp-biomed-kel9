"""N01 generalized few-shot (docs/plan/09_n01_metode_selain_zsl.md §4–5, keputusan implementasi §10).

    python scripts/fewshot.py --config configs/ferri/N01a_....yaml configs/ferri/N01b_....yaml ... \
        [--set image_dir=data/images-224 only_existing=true n_boot=50] [--out results]

Backbone + proyeksi checkpoint `source_run` beku; embedding v (768, L2) diekstrak sekali untuk val, test, pool
support (train_full minus train, pasien train saja) dan negatif (train), lalu semua config dijalankan dari cache.
Skor seen = model asal (S identik). Skor unseen per varian (`fewshot`):
  proto  (N01a) sigmoid(cos(v, proto_c)/τ + b), proto_c = mean v dari k support
  linear (N01b) head linear 768→4 baru, `head_steps` langkah, tiap langkah 50% support + `n_neg_step` negatif
  fusion (N01c) seperti proto, bobot kelas L2(λ·T_c + (1−λ)·proto_c)
Episode i memakai seed `seed + i` dan support yang sama untuk semua varian (perbandingan berpasangan).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score  # noqa: E402

from common.dataset import CXRDataset  # noqa: E402
from common.evaluate import build_metrics, core, per_label, save_run  # noqa: E402
from common.labels import LABELS, UNSEEN, UNSEEN_IDX  # noqa: E402
from common.losses import build_loss  # noqa: E402
from common.model import build_model  # noqa: E402
from common.train import load_config, seed_all  # noqa: E402


def dataset(split, cfg, rows=None):
    ds = CXRDataset(split, image_dir=cfg.get("image_dir"), train=False, check_files=False)
    keep = np.ones(len(ds), bool) if rows is None else rows.copy()
    if cfg.get("only_existing"):  # uji lokal pada subset citra yang sudah diunduh
        keep &= np.array([p.exists() for p in ds.paths])
    idx = np.flatnonzero(keep)
    missing = [ds.paths[i].name for i in idx if not ds.paths[i].exists()]
    assert not missing, f"{len(missing)} citra {split} tidak ada, mis. {missing[:3]}"
    return torch.utils.data.Subset(ds, idx), ds.labels[idx].numpy(), ds.df["Image Index"].values[idx]


@torch.no_grad()
def embed(model, ds, cfg, device, amp):
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    out = []
    for x, _ in dl:
        with torch.autocast(device.type, enabled=amp):
            out.append(F.normalize(model.proj(model.backbone(x.to(device))).float(), dim=-1).cpu())
    return torch.cat(out)


def zsl_scores(v, model):
    """Skor 14 label model asal dari v (sama dengan common.train.predict)."""
    return torch.sigmoid(v @ model.class_emb.cpu().T / model.tau + model.bias.detach().cpu()).numpy()


def sample_support(y_pool, k, rng):
    """k indeks pool positif per kelas unseen (tanpa pengembalian; boleh tumpang tindih antarkelas)."""
    return [rng.choice(np.flatnonzero(y_pool[:, c] == 1), k, replace=False) for c in UNSEEN_IDX]


def unseen_weights(v_pool, sup, text_unseen, lam):
    proto = F.normalize(torch.stack([v_pool[s].mean(0) for s in sup]), dim=-1)
    return F.normalize(lam * text_unseen + (1 - lam) * proto, dim=-1)


def fit_linear(v_pool, y_pool, v_neg, sup, cfg, seed):
    """N01b BatchBased: head baru 768→4, Adam, ASL/BCE pada 4 kolom unseen."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    head = torch.nn.Linear(v_pool.shape[1], len(UNSEEN_IDX))
    opt = torch.optim.Adam(head.parameters(), lr=float(cfg["head_lr"]))
    loss_fn = build_loss(cfg["head_loss"], idx=range(len(UNSEEN_IDX)))
    s = np.unique(np.concatenate(sup))
    vs, ys = v_pool[s], torch.from_numpy(y_pool[s][:, UNSEEN_IDX]).float()  # label unseen asli support
    for _ in range(cfg["head_steps"]):
        pi = torch.randperm(len(s), generator=g)[: max(1, len(s) // 2)]
        ni = torch.randint(len(v_neg), (cfg["n_neg_step"],), generator=g)
        x = torch.cat([vs[pi], v_neg[ni]])
        y = torch.cat([ys[pi], torch.zeros(len(ni), len(UNSEEN_IDX))])
        opt.zero_grad()
        loss_fn(head(x), y).backward()
        opt.step()
    return head.eval()


def scores(cfg, v, base, model, v_pool, y_pool, v_neg, sup, seed, lam=None):
    s = base.copy()
    if cfg["fewshot"] == "linear":
        head = fit_linear(v_pool, y_pool, v_neg, sup, cfg, seed)
        with torch.no_grad():
            s[:, UNSEEN_IDX] = torch.sigmoid(head(v)).numpy()
        return s
    lam = (cfg["lam"] if cfg["fewshot"] == "fusion" else 0.0) if lam is None else lam
    w = unseen_weights(v_pool, sup, model.class_emb.cpu()[UNSEEN_IDX], lam)
    s[:, UNSEEN_IDX] = torch.sigmoid(v @ w.T / model.tau + model.bias.detach().cpu()).numpy()
    return s


def summarize(rows):
    a = np.array(rows)  # episode × (S, U, H, AUROC 4 unseen)
    lo, hi = np.nanpercentile(a, [2.5, 97.5], axis=0)
    names = ["S", "U", "H"] + UNSEEN
    return {**{f"{n}_mean": float(m) for n, m in zip(names, np.nanmean(a, 0))},
            **{f"{n}_p2.5_p97.5": [float(l), float(h)] for n, l, h in zip(names, lo, hi)},
            "U_episodes": a[:, 1].round(4).tolist()}


def episode_metrics(y, s):
    S, U, H = core(y, s)
    return [S, U, H, *per_label(roc_auc_score, y[:, UNSEEN_IDX], s[:, UNSEEN_IDX])]


def main(cfgs, out_root):
    t0, c0 = time.time(), cfgs[0]
    keys = ["source_run", "text", "backbone", "image_dir", "only_existing", "n_neg_pool", "seed"]
    assert all(all(c.get(k) == c0.get(k) for k in keys) for c in cfgs), f"config harus sama di {keys}"
    seed_all(c0["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(c0["amp"]) and device.type == "cuda"
    src = yaml.safe_load((ROOT / "results" / c0["source_run"] / "config.yaml").read_text())
    assert (src["text"], src["backbone"]) == (c0["text"], c0["backbone"]), "text/backbone harus = source_run"
    emb = torch.load(ROOT / "embeddings" / f"class_emb_{c0['text']}.pt")
    model = build_model(src, emb, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(ROOT / c0["checkpoint"], map_location=device))

    train_names = set(pd.read_csv(ROOT / "splits" / "train.csv")["Image Index"])
    full = pd.read_csv(ROOT / "splits" / "train_full.csv")
    pool_rows = ~full["Image Index"].isin(train_names).values  # citra yang dibuang filter unseen (§4.1)
    rng = np.random.default_rng(c0["seed"])
    n_train = len(train_names)
    neg_rows = np.zeros(n_train, bool)
    neg_rows[rng.choice(n_train, min(c0["n_neg_pool"], n_train), replace=False)] = True
    if c0.get("only_existing"):
        neg_rows = None  # uji lokal: semua citra train yang sudah diunduh

    data = {}
    for name, split, rows in [("val", c0["val_split"], None), ("test", "test", None),
                              ("pool", "train_full", pool_rows), ("neg", "train", neg_rows)]:
        ds, y, img = dataset(split, c0, rows)
        t = time.time()
        data[name] = (embed(model, ds, c0, device, amp), y, img)
        print(f"embed {name}: {len(ds)} citra ({(time.time() - t) / 60:.1f} min)", flush=True)
    v_val, y_val, _ = data["val"]
    v_test, y_test, img_test = data["test"]
    v_pool, y_pool, _ = data["pool"]
    v_neg, y_neg, _ = data["neg"]
    assert y_neg[:, UNSEEN_IDX].sum() == 0 and y_pool[:, UNSEEN_IDX].sum(1).min() >= 1
    assert not set(data["pool"][2]) & (set(img_test) | set(data["val"][2])), "pool bocor ke val/test"
    base_val, base_test = zsl_scores(v_val, model), zsl_scores(v_test, model)

    # self-check: skor seen dari cache = scores_test.npy run asal (selisih hanya dari AMP fp16 saat training)
    ref = np.load(ROOT / "results" / c0["source_run"] / "scores_test.npy")
    test_all = pd.read_csv(ROOT / "splits" / "test.csv")["Image Index"]
    pos = test_all.reset_index().set_index("Image Index").loc[img_test, "index"].values
    diff = np.abs(ref[pos] - base_test).max()
    print(f"self-check vs {c0['source_run']}/scores_test.npy: max |Δ| = {diff:.4f}", flush=True)
    assert diff < 0.02, diff

    for cfg in cfgs:
        lines = [f"{cfg['run_id']} | {cfg['fewshot']} | source {cfg['source_run']} | device {device} | "
                 f"val {len(y_val)} test {len(y_test)} pool {len(y_pool)} neg {len(y_neg)}"]
        fs, reps = {}, {}
        for k in cfg["shots"]:
            k_ok = min(k, int(y_pool[:, UNSEEN_IDX].sum(0).min()))
            rows, sups = [], []
            for i in range(cfg["episodes"]):
                sup = sample_support(y_pool, k_ok, np.random.default_rng(cfg["seed"] + i))
                sups.append(sup)
                rows.append(episode_metrics(y_test, scores(cfg, v_test, base_test, model, v_pool, y_pool, v_neg,
                                                           sup, cfg["seed"] + i)))
            fs[f"k{k}"] = {"k_used": k_ok, **summarize(rows)}
            u = np.array(rows)[:, 1]
            med = int(np.argsort(u)[len(u) // 2])  # episode representatif = U median (§10 D3)
            reps[k] = (med, sups[med])
            r = fs[f"k{k}"]
            lines.append(f"k={k} (dipakai {k_ok}) | S {r['S_mean']:.4f} U {r['U_mean']:.4f} "
                         f"[{r['U_p2.5_p97.5'][0]:.4f}, {r['U_p2.5_p97.5'][1]:.4f}] H {r['H_mean']:.4f}")
            print(lines[-1], flush=True)
        if cfg["fewshot"] == "fusion":  # analisis saja, λ tidak dipilih dari test (§5)
            sweep = {}
            for lam in cfg["lam_sweep"]:
                for k in cfg["shots"]:
                    sweep[f"lam{lam}_k{k}"] = summarize([episode_metrics(y_test, scores(
                        cfg, v_test, base_test, model, v_pool, y_pool, v_neg,
                        sample_support(y_pool, fs[f"k{k}"]["k_used"], np.random.default_rng(cfg["seed"] + i)),
                        cfg["seed"] + i, lam)) for i in range(cfg["episodes"])])
            fs["lam_sweep"] = sweep
        km = cfg["k_main"]
        med, sup = reps[km]
        sd = cfg["seed"] + med
        s_val = scores(cfg, v_val, base_val, model, v_pool, y_pool, v_neg, sup, sd)
        s_test = scores(cfg, v_test, base_test, model, v_pool, y_pool, v_neg, sup, sd)
        m = build_metrics(cfg["run_id"], y_val, s_val, y_test, s_test, None, (time.time() - t0) / 60, cfg["n_boot"])
        m["fewshot"] = {"method": cfg["fewshot"], "k_main": km, "episode_main": med, **fs}
        t = m["test"]
        lines.append(f"k_main {km} episode {med} | val S {m['val']['mAUROC_S']:.4f} | test S {t['mAUROC_S']:.4f} "
                     f"U {t['mAUROC_U']:.4f} H {t['H']:.4f} | total {(time.time() - t0) / 60:.1f} min")
        print(lines[-1], flush=True)
        save_run(Path(out_root) / cfg["run_id"], yaml.safe_dump(cfg, sort_keys=False), m, s_val, s_test,
                 "\n".join(lines) + "\n", f"{cfg['checkpoint']} (beku, dari {cfg['source_run']}; tanpa checkpoint baru)")


def selfcheck():
    """Identitas fusi: λ = 1 → ZSL run asal, λ = 0 → N01a; k = 1 proto = v support itu sendiri."""
    torch.manual_seed(0)
    v = F.normalize(torch.randn(30, 768), dim=-1)
    y = (torch.rand(30, 14) < 0.3).numpy().astype(int)
    y[:4, UNSEEN_IDX] = np.eye(4, dtype=int)
    text = F.normalize(torch.randn(4, 768), dim=-1)
    sup = sample_support(y, 1, np.random.default_rng(0))
    assert torch.allclose(unseen_weights(v, sup, text, 1.0), text, atol=1e-6)
    assert torch.allclose(unseen_weights(v, sup, text, 0.0), torch.stack([v[s[0]] for s in sup]), atol=1e-6)
    assert all(y[s, c].all() for s, c in zip(sample_support(y, 1, np.random.default_rng(1)), UNSEEN_IDX))
    print("fewshot selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], help="override key=value untuk semua config")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    selfcheck()
    if not a.selfcheck:
        main([load_config(c, a.set) for c in a.config], a.out)
