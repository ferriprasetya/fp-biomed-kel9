"""Training + pemilihan model + evaluasi test sekali (docs/plan/03_model_training.md §8, output §12.3).

    python -m common.train --config configs/fathur/E01.yaml [--set frac=0.02 epochs=1] \
        [--out results] [--ckpt_dir checkpoints]

Config = configs/base.yaml di-merge dengan config run (key run menimpa base), lalu --set.
Checkpoint terbaik = val mAUROC_S tertinggi; test dievaluasi sekali dari checkpoint itu.
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from common.dataset import make_loader
from common.evaluate import build_metrics, save_run, val_mauroc_s
from common.labels import NUM_LABELS, SEEN_IDX
from common.losses import build_loss
from common.model import build_model

ROOT = Path(__file__).resolve().parents[1]


def load_config(path, overrides=()):
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    for kv in overrides:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    assert cfg.get("run_id"), "config run wajib punya run_id"
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=amp):
            scores = torch.sigmoid(model(x.to(device, non_blocking=True)).float()).cpu()
            if scores.shape[1] == len(SEEN_IDX):
                aligned = torch.full((len(scores), NUM_LABELS), float("nan"))
                aligned[:, SEEN_IDX] = scores
                scores = aligned
            ps.append(scores)
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main(cfg, out_root, ckpt_dir):
    t_start, lines = time.time(), []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    seed_all(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], frac=cfg["frac"], seed=cfg["seed"],
              image_dir=cfg.get("image_dir"))
    train_dl = make_loader(cfg["train_split"], train=True, **kw)
    val_dl = make_loader(cfg["val_split"], train=False, **kw)
    test_dl = make_loader("test", train=False, **kw)
    log(f"{cfg['run_id']} | device {device} amp {amp} | train {len(train_dl.dataset)} val {len(val_dl.dataset)} "
        f"test {len(test_dl.dataset)}")

    image_only = cfg["model"] == "image_only_seen"
    class_emb = torch.load(ROOT / "embeddings" / f"class_emb_{cfg['text']}.pt") if cfg["model"] == "zsl" else None
    model = build_model(cfg, class_emb).to(device)
    # supervised (E08) memakai 14 label; ZSL hanya seen (inductive)
    loss_fn = build_loss(cfg["loss"], idx=range(NUM_LABELS)) if cfg["model"] == "supervised" else build_loss(cfg["loss"])
    if image_only:
        loss_fn = build_loss(cfg["loss"], idx=range(len(SEEN_IDX)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=cfg["lr_factor"], patience=cfg["lr_patience"])
    scaler = torch.amp.GradScaler(enabled=amp)

    ckpt = Path(ckpt_dir) / cfg["run_id"] / "best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, best_epoch, bad = -1.0, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for batch, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if image_only:
                y = y[:, SEEN_IDX]
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n = total + loss.item() * len(x), n + len(x)
            if batch % 100 == 0 or batch == len(train_dl):
                log(f"epoch {epoch} | batch {batch}/{len(train_dl)} | loss {total / n:.4f} | "
                    f"{(time.time() - t0) / 60:.2f} min")
        y_val, s_val = predict(model, val_dl, device, amp)
        score = val_mauroc_s(y_val, s_val)
        sched.step(score)
        log(f"epoch {epoch} | loss {total / n:.4f} | val mAUROC_S {score:.4f} | lr {opt.param_groups[0]['lr']:.1e} | "
            f"{(time.time() - t0) / 60:.2f} min")
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log(f"early stopping di epoch {epoch} (patience {cfg['patience']})")
                break

    train_min = (time.time() - t_start) / 60
    model.load_state_dict(torch.load(ckpt, map_location=device))
    y_val, s_val = predict(model, val_dl, device, amp)
    y_test, s_test = predict(model, test_dl, device, amp)  # test sekali, dari checkpoint terbaik
    m = build_metrics(cfg["run_id"], y_val, s_val, y_test, s_test, best_epoch, train_min, cfg["n_boot"],
                      seen_only=image_only)
    t = m["test"]
    log(f"best epoch {best_epoch} | val S {m['val']['mAUROC_S']:.4f} | test S {t['mAUROC_S']:.4f} "
        f"U {t['mAUROC_U']} H {t['H']} | total {(time.time() - t_start) / 60:.1f} min")
    save_run(Path(out_root) / cfg["run_id"], yaml.safe_dump(cfg, sort_keys=False), m, s_val, s_test,
             "\n".join(lines) + "\n", str(ckpt.resolve()))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override key=value, mis. frac=0.02 epochs=1")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--ckpt_dir", default=str(ROOT / "checkpoints"))
    a = ap.parse_args()
    main(load_config(a.config, a.set), a.out, a.ckpt_dir)
