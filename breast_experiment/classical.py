"""Compare fixed handcrafted features and classical classifiers on CPU."""

import importlib.metadata
from functools import partial

import joblib
import mahotas
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import (
    CLASSES, CLASSICAL_SCENARIOS, ROOT, label_distribution, random_oversample,
    training_split, write_csv, write_json,
)
from .evaluation import predictions, report


def pftas(image):
    rgb = np.asarray(image, dtype=np.uint8)
    return np.concatenate([mahotas.features.pftas(rgb[:, :, band]) for band in range(3)])


def texture_color(image):
    gray = np.asarray(image.convert("L"), dtype=np.uint8) // 8
    haralick = mahotas.features.haralick(gray, return_mean=True)
    rgb = np.asarray(image, dtype=np.uint8) // 8
    color = [np.bincount(rgb[:, :, band].ravel(), minlength=32) / gray.size for band in range(3)]
    return np.concatenate([haralick, *color])


def extract_features(rows, name, *, image_size=None):
    extract, dimension = {"pftas": (pftas, 162), "texture_color": (texture_color, 109)}[name]
    features = {}
    for row in rows:
        with Image.open(ROOT / row["image"]) as source:
            image = source.convert("RGB")
            if image_size is not None:
                image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
            vector = extract(image)
        if vector.shape != (dimension,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid {name} vector for {row['image']}")
        features[row["image"]] = vector
    return features


def fit_classical(model_name, feature_name, train, test, original, directory, features, scaler, seed):
    y = [CLASSES.index(row["label"]) for row in train]
    if model_name == "svm":
        # Fix gamma from the unbalanced train to keep the kernel identical across the pair.
        original_features = scaler.transform([features[row["image"]] for row in original])
        variance = original_features.var()
        gamma = 1 / (original_features.shape[1] * variance) if variance else 1.0
        model = SVC(kernel="rbf", C=5.0, gamma=gamma, decision_function_shape="ovr", break_ties=True)
    elif model_name == "rf":
        model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=2)
    elif model_name == "knn":
        model = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=2)
    else:
        raise ValueError(f"Unknown classical model: {model_name}")

    model.fit(scaler.transform([features[row["image"]] for row in train]), y)
    if list(model.classes_) != list(range(len(CLASSES))):
        raise ValueError("Classical model training is missing a subtype")
    joblib.dump({"scaler": scaler, "model": model, "class_order": CLASSES, "features": feature_name},
                directory / "model.joblib")
    inputs = scaler.transform([features[row["image"]] for row in test])
    if model_name == "svm":
        return model.decision_function(inputs), "one-vs-rest decision score"
    return model.predict_proba(inputs), "class probability"


def run_classical(run, fold, seed, cfg, persist, *, synthetic=None, real_features=None):
    directory = run / f"fold-{fold}" / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    original, test = training_split(run, fold, cfg["smoke"])
    for partition, rows in (("train", original), ("test", test)):
        write_csv(directory / f"{partition}.csv", rows)
    write_json(directory / "classical_environment.json", {
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "scikit-learn", "mahotas", "joblib", "Pillow")},
    })
    training = {"original": original, "random": random_oversample(original, seed)}
    scenarios = dict(CLASSICAL_SCENARIOS)
    for method, rows in (synthetic or {}).items():
        training[method] = original + rows
        for name, (model, feature, sampling) in CLASSICAL_SCENARIOS.items():
            if sampling == "original":
                scenarios[f"{name.removesuffix('_original')}_{method}"] = (model, feature, method)
    selected = [name for name in cfg["scenarios"] if name in scenarios
                and not (directory / name / "complete.json").is_file()]
    image_size = cfg.get("feature_image_size")
    extract = partial(extract_features, image_size=image_size) if image_size else extract_features
    for feature_name in sorted({scenarios[name][1] for name in selected}):
        features = (dict(real_features[feature_name]) if real_features is not None
                    else extract(original + test, feature_name))
        added = [row for method in sorted({scenarios[name][2] for name in selected})
                 for row in (synthetic or {}).get(method, ())]
        if added:
            features.update(extract(added, feature_name))
        scaler = StandardScaler().fit([features[row["image"]] for row in original])
        np.savez_compressed(directory / f"{feature_name}.npz", images=np.array(list(features)),
                            features=np.stack(list(features.values())))
        for scenario in selected:
            model_name, feature, sampling = scenarios[scenario]
            if feature != feature_name:
                continue
            target = directory / scenario
            target.mkdir(exist_ok=True)
            train = training[sampling]
            write_csv(target / "training_manifest.csv",
                      [{**row, "kind": row.get("kind", "real")} for row in train])
            write_json(target / "training_distribution.json", label_distribution(train))
            scores, score_type = fit_classical(
                model_name, feature, train, test, original, target, features, scaler, seed,
            )
            results = predictions(test, scores, fold, seed)
            write_csv(target / "predictions.csv", results)
            report(results, target)
            write_json(target / "complete.json", {
                "scenario": scenario, "score_type": score_type, "model": model_name,
                "features": feature, "sampling": sampling,
            })
            persist()
    return fold, seed
