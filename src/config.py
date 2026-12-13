"""Shared paths and constants for the Oral Diseases project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = ROOT / "outputs"


def resolve_raw_path(relative_path):
    path = RAW_DIR / relative_path
    if path.exists():
        return path
    normalized = RAW_DIR.joinpath(*(part.rstrip() for part in Path(relative_path).parts))
    return normalized if normalized.exists() else path


CLASSES = ["Calculus", "Caries", "Gingivitis", "Hypodontia", "Mouth_Ulcer", "Tooth_Discoloration"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# (class, folder relative to RAW_DIR, source)
# source = "original"  -> un-augmented images published by the author
#          "augmented" -> offline augmented copies (rotation/flip/zoom/noise) of the originals
#          "mixed"     -> folder where originals and augmented copies are not separated
SOURCES = [
    ("Calculus", "Calculus/Calculus", "mixed"),
    ("Gingivitis", "Gingivitis/Gingivitis", "mixed"),
    ("Hypodontia", "hypodontia/hypodontia", "mixed"),
    ("Caries", "Data caries/Data caries/caries orignal data set/done", "original"),
    ("Caries", "Data caries/Data caries/caries augmented data set/preview", "augmented"),
    ("Mouth_Ulcer", "Mouth Ulcer/Mouth Ulcer/ulcer original dataset/ulcer original dataset", "original"),
    ("Mouth_Ulcer", "Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview", "augmented"),
    ("Tooth_Discoloration",
     "Tooth Discoloration/Tooth Discoloration /tooth discoloration original dataset/tooth discoloration original dataset",
     "original"),
    ("Tooth_Discoloration",
     "Tooth Discoloration/Tooth Discoloration /Tooth_discoloration_augmented_dataser/preview", "augmented"),
]

IMG_EXTS = {".jpg", ".jpeg", ".png"}
SEED = 42
