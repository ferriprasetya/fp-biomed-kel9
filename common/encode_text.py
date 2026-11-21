"""Encode teks kelas → embeddings/class_emb_<T>.pt (docs/plan/02_text_semantics.md §6.4).

Input JSON {label: str | [kalimat, ...]}; tiap kalimat di-encode PubMedBERT (mean pooling dengan
attention mask), dirata-rata per penyakit, lalu L2-normalized. Output tensor 14 × 768 urutan labels.py.

    python -m common.encode_text T1 T2          # default: texts/T1/labels.json, texts/T2/definitions.json
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from common.labels import LABELS

ROOT = Path(__file__).resolve().parents[1]
ENCODER = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
TEXT_FILES = {"T1": "texts/T1/labels.json", "T2": "texts/T2/definitions.json", "T3": "texts/T3/validated.json"}


@torch.no_grad()
def encode_sentences(sents, tok, model, device):
    b = tok(sents, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    h = model(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1)  # mean pooling token (bukan [CLS])


def encode_texts(texts, encoder=ENCODER, device=None):
    assert set(texts) == set(LABELS), f"label teks tidak cocok: {set(texts) ^ set(LABELS)}"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = AutoTokenizer.from_pretrained(encoder), AutoModel.from_pretrained(encoder).to(device).eval()
    rows = []
    for l in LABELS:
        sents = [texts[l]] if isinstance(texts[l], str) else texts[l]
        e = F.normalize(encode_sentences(sents, tok, model, device), dim=-1).mean(0)
        rows.append(F.normalize(e, dim=-1))
    return torch.stack(rows).cpu()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+", choices=list(TEXT_FILES))
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--out", default=str(ROOT / "embeddings"))
    a = ap.parse_args()
    for v in a.variants:
        emb = encode_texts(json.loads((ROOT / TEXT_FILES[v]).read_text()), a.encoder)
        assert emb.shape == (14, 768) and torch.allclose(emb.norm(dim=1), torch.ones(14), atol=1e-5)
        sim = emb @ emb.T
        off = sim[~torch.eye(14, dtype=bool)]
        assert off.max() < 0.9999, f"{v}: dua penyakit punya embedding identik"
        Path(a.out).mkdir(parents=True, exist_ok=True)
        torch.save(emb, Path(a.out) / f"class_emb_{v}.pt")
        print(v, tuple(emb.shape), f"cos antarkelas min {off.min():.3f} mean {off.mean():.3f} max {off.max():.3f}")
