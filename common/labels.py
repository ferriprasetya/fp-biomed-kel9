"""Urutan baku 14 label ChestX-ray14 (docs/plan/01_data.md §5.2). Semua file wajib mengimpor dari sini."""

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]
UNSEEN = ["Pneumonia", "Edema", "Emphysema", "Fibrosis"]  # Hayat dkk. (2021)
SEEN = [l for l in LABELS if l not in UNSEEN]

UNSEEN_IDX = [LABELS.index(l) for l in UNSEEN]
SEEN_IDX = [LABELS.index(l) for l in SEEN]
NUM_LABELS = len(LABELS)

assert NUM_LABELS == 14 and len(SEEN) == 10 and UNSEEN_IDX == [6, 9, 10, 11]
