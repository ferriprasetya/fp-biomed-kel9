"""Model ZSL dan supervised upper bound (docs/plan/03_model_training.md §7).

ZSLModel: backbone ImageNet → MLP in→512→768 → L2 → logit_c = cos(v, T_c) / τ + b.
`class_emb` (14 × 768, L2-normalized, urutan labels.py) disimpan sebagai buffer beku; semua 14 logit
selalu dihitung, pembatasan ke seen dilakukan di loss. `center=True` (ablasi E01c): embedding dikurangi
rata-rata embedding seen lalu L2 ulang, karena cos antarkelas mentah ±0,95; hanya statistik teks seen → inductive.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from common.labels import NUM_LABELS, SEEN_IDX


def build_backbone(name, pretrained=True):
    """Backbone tanpa lapisan klasifikasi; return (modul, dimensi fitur)."""
    if name == "densenet121":
        m = models.densenet121(weights="DEFAULT" if pretrained else None)
        dim, m.classifier = m.classifier.in_features, nn.Identity()
    elif name == "resnet50":
        m = models.resnet50(weights="DEFAULT" if pretrained else None)
        dim, m.fc = m.fc.in_features, nn.Identity()
    else:
        raise ValueError(f"backbone tidak dikenal: {name}")
    return m, dim


class ZSLModel(nn.Module):
    def __init__(self, class_emb, backbone="densenet121", tau=0.07, dropout=0.2, pretrained=True, center=False):
        super().__init__()
        assert class_emb.shape == (NUM_LABELS, 768), class_emb.shape
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.proj = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 768))
        emb = F.normalize(class_emb.float(), dim=-1)
        if center:
            emb = F.normalize(emb - emb[SEEN_IDX].mean(0), dim=-1)
        self.register_buffer("class_emb", emb)
        self.tau = tau
        self.bias = nn.Parameter(torch.zeros(()))  # geser titik tengah sigmoid (§7.2)

    def forward(self, x):
        v = F.normalize(self.proj(self.backbone(x)), dim=-1)
        return v @ self.class_emb.T / self.tau + self.bias


def extract_spatial_features(backbone, name, x):
    """Feature map spasial sebelum global pooling: return [B, H*W, C]."""
    if name == "densenet121":
        feat = F.relu(backbone.features(x), inplace=True)
    elif name == "resnet50":
        feat = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(x))))
        feat = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(feat))))
    else:
        raise ValueError(f"backbone tidak dikenal: {name}")
    return feat.flatten(2).transpose(1, 2)


class BilinearFusionModel(nn.Module):
    """F1 (ADR-01): low-rank bilinear compatibility u_v^T u_t / sqrt(r) + b."""

    def __init__(self, class_emb, backbone="densenet121", rank=256, dropout=0.2, pretrained=True):
        super().__init__()
        assert class_emb.shape == (NUM_LABELS, 768), class_emb.shape
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.register_buffer("class_emb", F.normalize(class_emb.detach().float(), dim=-1))
        self.image_proj = nn.Sequential(nn.Linear(dim, rank), nn.Dropout(dropout))
        self.text_proj = nn.Sequential(nn.Linear(768, rank), nn.Dropout(dropout))
        self.scale = rank ** -0.5
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        u_v = self.image_proj(self.backbone(x))
        u_t = self.text_proj(self.class_emb)
        return (u_v @ u_t.T) * self.scale + self.bias


class MLPFusionModel(nn.Module):
    """F2 (ADR-01): satu MLP untuk semua pasangan citra dan teks kelas."""

    def __init__(self, class_emb, backbone="densenet121", dropout=0.2, pretrained=True):
        super().__init__()
        assert class_emb.shape == (NUM_LABELS, 768), class_emb.shape
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.register_buffer("class_emb", F.normalize(class_emb.detach().float(), dim=-1))
        self.image_proj = nn.Sequential(nn.Linear(dim, 256), nn.ReLU())
        self.text_proj = nn.Sequential(nn.Linear(768, 256), nn.ReLU())
        self.shared_mlp = nn.Sequential(
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1)
        )

    def forward(self, x):
        v = self.image_proj(self.backbone(x))[:, None, :]
        t = self.text_proj(self.class_emb)[None, :, :]
        v, t = torch.broadcast_tensors(v, t)  # [batch, kelas, 256]
        pairs = torch.cat((v, t, v * t, (v - t).abs()), dim=-1)
        return self.shared_mlp(pairs).squeeze(-1)


class SupervisedModel(nn.Module):
    """Upper bound E08 (§7.4): linear head 14 output."""

    def __init__(self, backbone="densenet121", pretrained=True):
        super().__init__()
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.head = nn.Linear(dim, NUM_LABELS)

    def forward(self, x):
        return self.head(self.backbone(x))


class CrossAttentionFusionModel(nn.Module):
    """F3 (ADR-01): spatial cross-attention (7x7 feature map sebagai K/V, teks kelas sebagai Q)."""

    def __init__(self, class_emb, backbone="densenet121", d_model=256, num_heads=4, tau=0.07, dropout=0.2,
                 pretrained=True):
        super().__init__()
        assert class_emb.shape == (NUM_LABELS, 768), class_emb.shape
        self.backbone_name = backbone
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.register_buffer("class_emb", F.normalize(class_emb.detach().float(), dim=-1))
        self.query_proj = nn.Linear(768, d_model)
        self.kv_proj = nn.Linear(dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.tau = tau
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        kv = self.kv_proj(extract_spatial_features(self.backbone, self.backbone_name, x))
        q = self.query_proj(self.class_emb).unsqueeze(0).expand(x.size(0), -1, -1)
        a, _ = self.attn(q, kv, kv, need_weights=False)
        cos = (F.normalize(a, dim=-1) * F.normalize(q, dim=-1)).sum(dim=-1)
        return cos / self.tau + self.bias


class ImageOnlySeenModel(nn.Module):
    """I01: DenseNet with a linear head for the ten seen classes."""

    def __init__(self, backbone="densenet121", pretrained=True):
        super().__init__()
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.head = nn.Linear(dim, len(SEEN_IDX))

    def forward(self, x):
        return self.head(self.backbone(x))


class SpatialCrossAttentionModel(nn.Module):
    """F3: shared class queries attend to the DenseNet spatial feature map."""

    def __init__(self, class_emb, backbone="densenet121", tau=0.07, dropout=0.2, pretrained=True):
        super().__init__()
        if backbone != "densenet121":
            raise ValueError("F3 requires DenseNet-121")
        assert class_emb.shape == (NUM_LABELS, 768)
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.register_buffer("class_emb", F.normalize(class_emb.detach().float(), dim=-1))
        self.query = nn.Linear(768, 256)
        self.key = nn.Linear(dim, 256)
        self.value = nn.Linear(dim, 256)
        self.attention = nn.MultiheadAttention(256, 4, dropout=dropout, batch_first=True)
        self.tau = tau
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        spatial = F.relu(self.backbone.features(x)).flatten(2).transpose(1, 2)
        q = self.query(self.class_emb).unsqueeze(0).expand(x.shape[0], -1, -1)
        attended, _ = self.attention(q, self.key(spatial), self.value(spatial), need_weights=False)
        return F.cosine_similarity(attended, q, dim=-1) / self.tau + self.bias


def build_model(cfg, class_emb=None, pretrained=True):
    if cfg["model"] == "supervised":
        return SupervisedModel(cfg["backbone"], pretrained)
    if cfg["model"] == "image_only_seen":
        return ImageOnlySeenModel(cfg["backbone"], pretrained)
    fusion = cfg.get("fusion", "cosine")
    if fusion == "bilinear":
        return BilinearFusionModel(class_emb, cfg["backbone"], cfg.get("rank", 256), cfg.get("dropout", 0.2),
                                   pretrained)
    if fusion == "cross_attn":
        if cfg.get("kv_projection", "shared") == "separate":
            return SpatialCrossAttentionModel(class_emb, cfg["backbone"], cfg.get("tau", 0.07),
                                              cfg.get("dropout", 0.2), pretrained)
        return CrossAttentionFusionModel(class_emb, cfg["backbone"], cfg.get("d_model", 256), cfg.get("num_heads", 4),
                                         cfg.get("tau", 0.07), cfg.get("dropout", 0.2), pretrained)
    if fusion == "mlp_fusion":
        return MLPFusionModel(class_emb, cfg["backbone"], cfg.get("dropout", 0.2), pretrained)
    if fusion != "cosine":
        raise ValueError(f"fusion tidak dikenal: {fusion}")
    return ZSLModel(class_emb, cfg["backbone"], cfg.get("tau", 0.07), cfg.get("dropout", 0.2), pretrained,
                    cfg.get("center_emb", False))


if __name__ == "__main__":
    x, emb = torch.randn(2, 3, 224, 224), torch.randn(NUM_LABELS, 768)
    for cfg in [{"model": "zsl", "backbone": "densenet121"}, {"model": "zsl", "backbone": "resnet50"},
                {"model": "zsl", "fusion": "bilinear", "backbone": "densenet121"},
                {"model": "zsl", "fusion": "cross_attn", "backbone": "densenet121"},
                {"model": "zsl", "fusion": "cross_attn", "kv_projection": "separate", "backbone": "densenet121"},
                {"model": "image_only_seen", "backbone": "densenet121"},
                {"model": "supervised", "backbone": "densenet121"}]:
        m = build_model(cfg, emb, pretrained=False).eval()
        with torch.no_grad():
            out = m(x)
        assert out.shape == (2, len(SEEN_IDX) if cfg["model"] == "image_only_seen" else NUM_LABELS), (cfg, out.shape)
        if cfg["model"] == "zsl":
            if cfg.get("fusion", "cosine") in ("cosine", "cross_attn"):
                assert out.abs().max() <= 1 / 0.07 + 1e-4, "logit harus terbatas |cos|/τ saat b=0"
            assert not m.class_emb.requires_grad and "class_emb" not in dict(m.named_parameters())
        print(cfg, tuple(out.shape), f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params")
    from pathlib import Path
    off = ~torch.eye(NUM_LABELS, dtype=bool)
    for t in ["T1", "T2"]:
        e = torch.load(Path(__file__).resolve().parents[1] / "embeddings" / f"class_emb_{t}.pt")
        raw = build_model({"model": "zsl", "backbone": "resnet50"}, e, pretrained=False).class_emb
        cen = build_model({"model": "zsl", "backbone": "resnet50", "center_emb": True}, e, pretrained=False).class_emb
        assert torch.allclose(raw, F.normalize(e.float(), dim=-1)), "center=False harus identik dengan lama"
        assert torch.allclose(cen.norm(dim=1), torch.ones(NUM_LABELS), atol=1e-5)
        before, after = (raw @ raw.T)[off].mean().item(), (cen @ cen.T)[off].mean().item()
        assert after < before - 0.3, (t, before, after)
        print(f"{t} cos antarkelas mean {before:.3f} → centered {after:.3f}")
    m = build_model({"model": "zsl", "backbone": "densenet121"}, emb)  # cek bobot ImageNet terunduh
    print("model OK")
