"""Build patient-disjoint splits from the original BreaKHis PNG archive."""

import csv
import hashlib
import json
import re
import shutil
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

CLASSES = (
    "adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma",
    "lobular_carcinoma", "mucinous_carcinoma", "papillary_carcinoma",
)
COUNTS = dict(zip(CLASSES, (111, 264, 108, 140, 163, 196, 135)))
ROOT = Path("/dataset")
ARCHIVE_URL = "https://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz"
ARCHIVE_SHA = "d118014cf8a58f6d1fc4571e55efb523c932c85cfba2fb05627e455fc40bd640"
SUBSET_SHA = "c55b7c96954d0fb8d0a04e532b846fe3e062efc11ebb1bd685baddc624ef9509"
SPLIT_SEED = 2


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows, columns=None):
    rows = list(rows)
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def make_splits(rows):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    rows = sorted(rows, key=lambda r: (r["label"], Path(r["image"]).name))
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["patient_id"] for r in rows])
    expected = set(CLASSES)
    split = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
    for fold, (train, test) in enumerate(split.split(labels, labels, groups), 1):
        if set(groups[train]) & set(groups[test]):
            raise ValueError(f"Patient overlap in fold {fold}")
        if set(labels[train]) != expected or set(labels[test]) != expected:
            raise ValueError(f"Missing subtype in fold {fold}")
        for index in test:
            rows[index] = {**rows[index], "test_fold": fold}
    return rows


def image_row(name):
    parts = PurePosixPath(name).parts
    if len(parts) != 9 or parts[:3] != ("BreaKHis_v1", "histology_slides", "breast"):
        return None
    label = parts[5]
    match = re.fullmatch(r"SOB_[BM]_[A-Z]+-(.+)-200-\d+\.png", parts[-1])
    if label not in COUNTS or parts[-2] != "200X" or not match:
        return None
    return {"image": "/".join(parts), "label": label, "patient_id": match[1]}


def prepare(root=ROOT):
    from PIL import Image

    root = Path(root)
    manifest = root / "folds.csv"
    if manifest.is_file():
        return read_csv(manifest)

    subset = root / "BreaKHis-200x-original.zip"
    archive = root / "BreaKHis_v1.tar.gz"
    if subset.is_file():
        with subset.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SUBSET_SHA:
                raise ValueError("Original subset ZIP SHA-256 mismatch. Use the official archive.")
    else:
        if not archive.is_file():
            partial = archive.with_suffix(".part")
            with urllib.request.urlopen(ARCHIVE_URL, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            with partial.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
                    raise ValueError("Official archive SHA-256 mismatch")
            partial.replace(archive)
        else:
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
                    raise ValueError("Official archive SHA-256 mismatch")

    def store(name, stream):
        row = image_row(name)
        destination = root / row["image"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with stream, destination.open("wb") as out:
            shutil.copyfileobj(stream, out)
        with Image.open(destination) as image:
            if image.format != "PNG" or image.size not in {(700, 460), (700, 456)}:
                raise ValueError(f"Unexpected original image format or size ({image.format}, {image.size}): {name}")
            image.verify()
        return row

    if subset.is_file():
        with ZipFile(subset) as source:
            rows = [store(item.filename, source.open(item)) for item in source.infolist()
                    if image_row(item.filename)]
    else:
        with tarfile.open(archive, "r|gz") as source:
            rows = [store(item.name, source.extractfile(item)) for item in source
                    if item.isfile() and image_row(item.name)]

    if Counter(r["label"] for r in rows) != COUNTS or len({r["image"] for r in rows}) != len(rows):
        raise ValueError("Expected one original PNG per manifest row (1,117 total)")
    rows = make_splits(rows)
    write_csv(manifest, rows)
    return rows


def fold_rows(rows, fold):
    return (
        [r for r in rows if int(r["test_fold"]) != fold],
        [r for r in rows if int(r["test_fold"]) == fold],
    )


def label_distribution(rows):
    return dict(Counter(r["label"] for r in rows))


def random_oversample(rows, seed):
    import random

    rng = random.Random(seed)
    groups = {label: [r for r in rows if r["label"] == label] for label in CLASSES}
    target = max(map(len, groups.values()))
    return rows + [
        {**row, "kind": "duplicate"}
        for group in groups.values() for row in rng.choices(group, k=target - len(group))
    ]


NEURAL_SCENARIOS = (
    "convnext_original", "convnext_random", "convnext_cgan", "convnext_stylegan",
    "resnet50_original", "resnet50_random", "resnet50_cgan", "resnet50_stylegan",
    "vit_original", "vit_random", "vit_cgan", "vit_stylegan",
    "swin_original", "swin_random", "swin_cgan", "swin_stylegan",
    "resvit_original", "resvit_stylegan",
)
CLASSICAL_SCENARIOS = {
    f"{model}{suffix}_{sampling}": (model, feature, sampling)
    for model in ("svm", "rf", "knn")
    for feature, suffix in (("pftas", ""), ("texture_color", "_texture_color"))
    for sampling in ("original", "random")
}


def training_split(run, fold, smoke):
    original, test = fold_rows(read_csv(run / "folds.csv"), fold)
    if smoke:
        by_label = {label: [row for row in original if row["label"] == label] for label in CLASSES}
        original = [row for label, rows in by_label.items()
                    for row in rows[:4 if label == CLASSES[0] else 2]]
        test = [next(row for row in test if row["label"] == label) for label in CLASSES]
    return original, test
