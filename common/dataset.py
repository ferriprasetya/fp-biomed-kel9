"""Dataset & DataLoader ChestX-ray14 (docs/plan/01_data.md §5.5, kontrak §12.2).

Item: (tensor citra 3×224×224 ternormalisasi ImageNet, tensor label float 14 urutan labels.py).
Urutan item = urutan baris splits/<split>.csv (dipakai untuk scores_*.npy).
"""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torchvision import transforms as T

from common.labels import LABELS, UNSEEN_IDX

ROOT = Path(__file__).resolve().parents[1]


def find_image_dir(base="/kaggle/input"):
    """Folder citra mirror khanfashee di Kaggle; path mount berbeda antar versi Kaggle, jadi dicari."""
    hits = sorted(Path(base).glob("**/images-224/images-224"))
    assert hits, f"folder images-224/images-224 tidak ditemukan di {base}; isi image_dir secara eksplisit"
    return hits[0]

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_transform(train):
    aug = [T.RandomRotation(10), T.ColorJitter(brightness=0.1, contrast=0.1)] if train else []
    return T.Compose([T.Resize((224, 224)), *aug, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CXRDataset(Dataset):
    def __init__(self, split, image_dir=None, frac=1.0, seed=42, train=None, check_files=True):
        df = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        if frac < 1.0:  # smoke test (§10.3): subset acak, urutan CSV dipertahankan
            sub = df.sample(frac=frac, random_state=seed)
            # label langka (mis. Hernia) bisa 0 positif di subset → AUROC NaN; tambah 1 positif per label kosong
            extra = [df.index[df[l] == 1][0] for l in LABELS if sub[l].sum() == 0 and df[l].sum() > 0]
            df = df.loc[sorted(set(sub.index) | set(extra))]
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir) if image_dir else find_image_dir()
        self.paths = [self.image_dir / f for f in self.df["Image Index"]]
        if check_files:
            missing = [p.name for p in self.paths if not p.exists()]
            assert not missing, f"{len(missing)} citra {split} tidak ada di {self.image_dir}, mis. {missing[:3]}"
        self.labels = torch.tensor(self.df[LABELS].values, dtype=torch.float32)
        self.transform = build_transform(split == "train" if train is None else train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")  # PNG grayscale → 3 kanal untuk backbone ImageNet
        return self.transform(img), self.labels[i]


def make_loader(split, batch_size=64, num_workers=2, **kw):
    ds = CXRDataset(split, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=kw.get("train", split == "train"), num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False)


if __name__ == "__main__":  # self-check: python -m common.dataset [image_dir]
    import sys
    import time

    image_dir = sys.argv[1] if len(sys.argv) > 1 else find_image_dir()
    nc = dict(image_dir=image_dir, check_files=False)
    for split, train, want in [("train", None, RandomSampler), ("train_full", True, RandomSampler),
                               ("train_full", False, SequentialSampler), ("val", None, SequentialSampler),
                               ("test", False, SequentialSampler)]:
        kw = nc if train is None else {**nc, "train": train}
        assert isinstance(make_loader(split, **kw).sampler, want), (split, train)
    print("sampler OK")
    for split in ["train", "val", "test"]:
        t = time.time()
        ds = CXRDataset(split, image_dir=image_dir)
        print(f"{split}: {len(ds)} citra, semua file ada ({time.time() - t:.1f}s)")
    x, y = next(iter(make_loader("train", image_dir=image_dir, frac=0.02)))
    assert x.shape == (64, 3, 224, 224) and y.shape == (64, 14), (x.shape, y.shape)
    assert y[:, UNSEEN_IDX].sum() == 0
    print("batch", tuple(x.shape), tuple(y.shape), f"mean={x.mean():.3f} std={x.std():.3f}")
    t, n = time.time(), 0
    for x, y in make_loader("test", image_dir=image_dir, frac=0.02, batch_size=64):
        n += len(x)
    print(f"loader test 2%: {n} citra dalam {time.time() - t:.1f}s")
    print("OK")
