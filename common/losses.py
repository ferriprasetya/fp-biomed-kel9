"""Loss multi-label (docs/plan/03_model_training.md §8.2).

Semua loss menerima logit dan label 14 kolom (urutan labels.py) dan hanya menghitung kolom `idx`
(default SEEN_IDX), sehingga label unseen tidak pernah ikut training (inductive ZSL).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.labels import NUM_LABELS, SEEN_IDX


class BCELoss(nn.Module):
    def __init__(self, idx=SEEN_IDX):
        super().__init__()
        self.idx = list(idx)

    def forward(self, logits, y):
        return F.binary_cross_entropy_with_logits(logits[:, self.idx].float(), y[:, self.idx].float())


class AsymmetricLoss(nn.Module):
    """ASL (Ridnik dkk., 2021): γ+ = 0, γ- = 4, clip m = 0,05; dirata-rata per elemen seperti BCE."""

    def __init__(self, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8, idx=SEEN_IDX):
        super().__init__()
        self.gamma_pos, self.gamma_neg, self.clip, self.eps = gamma_pos, gamma_neg, clip, eps
        self.idx = list(idx)

    def forward(self, logits, y):
        x, y = logits[:, self.idx].float(), y[:, self.idx].float()
        p = torch.sigmoid(x)
        p_neg = (p - self.clip).clamp(min=0) if self.clip > 0 else p  # probability shifting negatif
        loss_pos = y * (1 - p) ** self.gamma_pos * torch.log(p.clamp(min=self.eps))
        loss_neg = (1 - y) * p_neg ** self.gamma_neg * torch.log((1 - p_neg).clamp(min=self.eps))
        return -(loss_pos + loss_neg).mean()


def build_loss(name, idx=SEEN_IDX):
    return {"bce": BCELoss, "asl": AsymmetricLoss}[name](idx=idx)


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y = torch.randn(32, NUM_LABELS), (torch.rand(32, NUM_LABELS) > 0.7).float()
    for name in ["bce", "asl"]:
        fn = build_loss(name)
        x2, y2 = x.clone(), y.clone()
        x2[:, 6], y2[:, 9] = 100.0, 1 - y2[:, 9]  # ubah kolom unseen → loss tidak boleh berubah
        assert torch.allclose(fn(x, y), fn(x2, y2)), name
        xg = x.clone().requires_grad_()
        fn(xg, y).backward()
        assert xg.grad[:, [6, 9, 10, 11]].abs().sum() == 0, f"{name}: gradien bocor ke unseen"
    ref = F.binary_cross_entropy_with_logits(x[:, SEEN_IDX], y[:, SEEN_IDX])
    assert torch.allclose(AsymmetricLoss(0, 0, 0)(x, y), ref, atol=1e-5), "ASL(0,0,0) harus = BCE"
    assert torch.allclose(BCELoss()(x, y), ref)
    print("losses OK", {n: round(build_loss(n)(x, y).item(), 4) for n in ["bce", "asl"]})
