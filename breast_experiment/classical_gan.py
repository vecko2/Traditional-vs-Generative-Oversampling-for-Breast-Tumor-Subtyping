"""Evaluate existing GAN oversamples with the classical CPU classifiers."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np

from . import classical
from .data import CLASSICAL_SCENARIOS, read_csv, training_split, write_json
from .evaluation import summarize

METHODS = ("original", "random", "cgan", "stylegan")


def synthetic_rows(gan_run, fold, seed, method, original):
    folder = gan_run / f"fold-{fold}" / f"seed-{seed}" / "generators" / method
    counts = Counter(row["label"] for row in original)
    expected = Counter({label: max(counts.values()) - count for label, count in counts.items()})
    rows = []
    for row in read_csv(folder / "samples.csv"):
        if row.pop("pool") != "images":
            continue
        source = Path(row["image"])
        image = folder / "images" / row["label"] / source.name
        if source.parts[-4:-1] != (method, "images", row["label"]) or not image.is_file():
            raise ValueError(f"Invalid or missing training sample: {image}")
        rows.append({**row, "image": str(image.resolve())})
    if (Counter(row["label"] for row in rows) != expected
            or len({row["image"] for row in rows}) != len(rows)):
        raise ValueError(f"Unexpected class counts or duplicate samples in {folder}")
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--gan-run", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, help="Resize every image before feature extraction")
    args = parser.parse_args()
    if args.image_size is not None and args.image_size < 2:
        parser.error("--image-size must be at least 2")
    baseline, gan, run = args.baseline, args.gan_run, args.output
    if read_csv(baseline / "folds.csv") != read_csv(gan / "folds.csv"):
        raise ValueError("Baseline and GAN patient assignments differ")
    old = json.loads((baseline / "config.json").read_text())
    generated = json.loads((gan / "config.json").read_text())
    if any(old[key] != generated[key] for key in ("folds", "seeds", "smoke")) or old["smoke"]:
        raise ValueError("Baseline and GAN fold/seed coverage differs")

    prefixes = [name.removesuffix("_original") for name, (_, _, m) in CLASSICAL_SCENARIOS.items()
                if m == "original"]
    scenarios = [f"{prefix}_{method}" for prefix in prefixes for method in METHODS]
    config = {**old, "scenarios": scenarios, "run_id": run.name, "baseline_run": baseline.name,
              "gan_run": gan.name, "gan_resolution": generated["gan_resolution"]}
    if args.image_size is not None:
        config.update(feature_image_size=args.image_size, feature_interpolation="bilinear")
    run.mkdir(parents=True, exist_ok=True)
    record = run / "config.json"
    if record.exists() and json.loads(record.read_text()) != config:
        raise ValueError(f"Existing configuration differs: {record}")
    write_json(record, config)
    for name in ("folds.csv", "fold_distribution.csv"):
        shutil.copy2(baseline / name, run / name)

    classical.ROOT = args.data.resolve()
    done = []
    for fold in old["folds"]:
        original, test = training_split(run, fold, False)
        resized_features = None
        if args.image_size is not None:
            resized_features = {
                name: classical.extract_features(original + test, name, image_size=args.image_size)
                for name in ("pftas", "texture_color")
            }
        for seed in old["seeds"]:
            print(f"Split {fold}, seed {seed}", flush=True)
            key = Path(f"fold-{fold}") / f"seed-{seed}"
            for run_source in (baseline, gan):
                for partition, rows in (("train", original), ("test", test)):
                    if read_csv(run_source / key / f"{partition}.csv") != rows:
                        raise ValueError(f"{partition} assignments differ in {run_source / key}")
            real_features = resized_features
            if real_features is None:
                for scenario in CLASSICAL_SCENARIOS:
                    source = baseline / key / scenario
                    if not (source / "complete.json").is_file():
                        raise ValueError(f"Missing completed baseline: {source}")
                    target = run / key / scenario
                    if not (target / "complete.json").is_file():
                        shutil.copytree(source, target, dirs_exist_ok=True)
                real_features = {}
                for name in ("pftas", "texture_color"):
                    cache = baseline / key / f"{name}.npz"
                    if cache.is_file():
                        with np.load(cache, allow_pickle=False) as features:
                            real_features[name] = dict(zip(features["images"], features["features"], strict=True))
                    else:
                        real_features[name] = classical.extract_features(original + test, name)
            synthetic = {method: synthetic_rows(gan, fold, seed, method, original)
                         for method in METHODS[2:]}
            done.append(classical.run_classical(
                run, fold, seed, config, lambda: None, synthetic=synthetic, real_features=real_features,
            ))
    pairs = [pair for prefix in prefixes
             for pair in combinations([f"{prefix}_{method}" for method in METHODS], 2)]
    summarize(run, done, comparison_pairs=pairs)
    print(f"Results: {run / 'summary'}", flush=True)


if __name__ == "__main__":
    main()
