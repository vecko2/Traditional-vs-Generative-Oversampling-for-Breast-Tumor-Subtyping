"""Compute metrics and patient-paired confidence intervals from saved predictions."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from .data import CLASSES, CLASSICAL_SCENARIOS, read_csv, write_csv, write_json

PAIRS = (
    ("convnext_original", "convnext_random"),
    ("convnext_original", "convnext_cgan"),
    ("convnext_original", "convnext_stylegan"),
    ("convnext_random", "convnext_cgan"),
    ("convnext_random", "convnext_stylegan"),
    ("convnext_cgan", "convnext_stylegan"),
    ("resvit_original", "resvit_stylegan"),
    ("convnext_original", "resvit_original"),
    ("convnext_stylegan", "resvit_stylegan"),
) + tuple((name.removesuffix("_random") + "_original", name)
          for name, (_, _, sampling) in CLASSICAL_SCENARIOS.items() if sampling == "random")


def predictions(rows, scores, fold, seed):
    return [
        {"image": row["image"], "patient_id": row["patient_id"], "fold": fold, "seed": seed,
         "actual": row["label"], "predicted": CLASSES[int(np.argmax(score))],
         **{f"score_{label}": float(value) for label, value in zip(CLASSES, score)}}
        for row, score in zip(rows, scores, strict=True)
    ]


def matrix_scores(matrix):
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    actual_count = matrix.sum(axis=-1)
    predicted_count = matrix.sum(axis=-2)
    accuracy = true_positive.sum(axis=-1) / matrix.sum(axis=(-2, -1))
    f1 = 2 * true_positive / np.maximum(actual_count + predicted_count, 1)
    return accuracy, f1.mean(axis=-1)


def report(rows, directory):
    actual = np.array([CLASSES.index(r["actual"]) for r in rows])
    predicted = [CLASSES.index(r["predicted"]) for r in rows]
    matrix = confusion_matrix(actual, predicted, labels=range(len(CLASSES)))
    accuracy, macro_f1 = matrix_scores(matrix)
    class_metrics, curves, aucs = [], [], []
    for index, label in enumerate(CLASSES):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        negatives = len(actual) - support
        scores = [float(r[f"score_{label}"]) for r in rows]
        if 0 < support < len(actual):
            auc = float(roc_auc_score(actual == index, scores))
            fpr, tpr, thresholds = roc_curve(actual == index, scores)
            curves.extend({"label": label, "fpr": x, "tpr": y, "threshold": v}
                          for x, y, v in zip(fpr, tpr, thresholds))
            aucs.append(auc)
        else:
            auc = None
        class_metrics.append({
            "label": label, "support": support, "precision": tp / max(predicted_count, 1),
            "recall": tp / max(support, 1), "f1": 2 * tp / max(support + predicted_count, 1),
            "specificity": (negatives - predicted_count + tp) / max(negatives, 1), "roc_auc": auc,
        })
    write_csv(directory / "confusion.csv",
              [{"actual": label, **dict(zip(CLASSES, cells.astype(int)))}
               for label, cells in zip(CLASSES, matrix)])
    write_csv(directory / "per_class.csv", class_metrics)
    if curves:
        write_csv(directory / "roc_curves.csv", curves)
    metrics = {"accuracy": float(accuracy), "macro_f1": float(macro_f1),
               "macro_auc": float(np.mean(aucs)) if aucs else None,
               "images": len(rows), "patients": len({r["patient_id"] for r in rows})}
    write_json(directory / "metrics.json", metrics)
    return metrics


def plot_report(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(directory / "confusion.csv")
    matrix = np.array([[int(row[label]) for label in CLASSES] for row in rows])
    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues")
    ticks = [label.replace("_", " ") for label in CLASSES]
    axis.set_xticks(range(len(CLASSES)), ticks, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASSES)), ticks)
    axis.set(xlabel="Predicted subtype", ylabel="Actual subtype")
    for (row, col), count in np.ndenumerate(matrix):
        axis.text(col, row, str(count), ha="center", va="center",
                  color="white" if count > matrix.max() / 2 else "black")
    figure.colorbar(heatmap, ax=axis, label="Images")
    figure.savefig(directory / "confusion.png", dpi=150)
    plt.close(figure)

    curves = directory / "roc_curves.csv"
    if curves.is_file():
        rows = read_csv(curves)
        aucs = {row["label"]: row["roc_auc"] for row in read_csv(directory / "per_class.csv")}
        figure, axis = plt.subplots(figsize=(7, 6), layout="constrained")
        for label in CLASSES:
            curve = [row for row in rows if row["label"] == label]
            if curve:
                axis.plot([float(row["fpr"]) for row in curve], [float(row["tpr"]) for row in curve],
                          label=f"{label.replace('_', ' ')} ({float(aucs[label]):.3f})")
        axis.plot([0, 1], [0, 1], color="0.5", linestyle=":")
        axis.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
        axis.legend(loc="lower right", fontsize=8)
        figure.savefig(directory / "roc.png", dpi=150)
        plt.close(figure)


def update_aoi(run, annotations):
    from PIL import Image

    total = 0
    for index in sorted(run.glob("fold-*/seed-*/*/xai/index.csv")):
        if not (index.parent.parent / "complete.json").is_file():
            continue
        rows = read_csv(index)
        for row in rows:
            mask_path = annotations / row["annotation_key"]
            if not mask_path.is_file():
                continue
            with Image.open(mask_path) as source:
                mask = np.asarray(source.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0
            if not mask.any():
                raise ValueError(f"Empty annotation mask: {mask_path}")
            stem = index.parent / row["sample"]
            with np.load(stem.with_suffix(".npz")) as maps:
                for method in ("gradcam", "scorecam"):
                    row[f"{method}_in_aoi"] = int(mask.flat[int(maps[method].argmax())])
            with Image.open(stem.with_suffix(".png")) as source:
                panel = np.asarray(source.convert("RGB"))
            rgb = panel[:, :224]
            marked = rgb.copy()
            marked[mask] = (0.55 * marked[mask] + np.array([0, 115, 0])).astype(np.uint8)
            Image.fromarray(np.concatenate((rgb, marked, panel[:, -448:]), axis=1)).save(
                stem.with_name(stem.name + "_aoi.png")
            )
            row["annotation_available"] = True
            total += 1
        write_csv(index, rows)
    return total


def bootstrap(left, right, repeats=2000):
    def key(row):
        return row["image"], int(row["seed"])

    right_index = {key(row): row for row in right}
    left_keys = {key(row) for row in left}
    if (len(left_keys) != len(left) or len(right_index) != len(right)
            or left_keys != set(right_index)):
        raise ValueError("Paired methods must predict the same images at the same seeds")
    patients = sorted({r["patient_id"] for r in left})
    seeds = sorted({int(r["seed"]) for r in left})
    patient_index = {patient: index for index, patient in enumerate(patients)}
    seed_index = {seed: index for index, seed in enumerate(seeds)}
    matrices = np.zeros((len(patients), len(seeds), 2, len(CLASSES), len(CLASSES)), dtype=np.int64)
    for one in left:
        two = right_index[key(one)]
        if any(one[field] != two[field] for field in ("actual", "patient_id", "fold")):
            raise ValueError("Paired predictions disagree on fold, patient or class")
        patient = patient_index[one["patient_id"]]
        seed = seed_index[int(one["seed"])]
        for index, row in enumerate((one, two)):
            matrices[patient, seed, index, CLASSES.index(row["actual"]),
                     CLASSES.index(row["predicted"])] += 1

    rng = np.random.default_rng(90210)
    draws = rng.multinomial(len(patients), [1 / len(patients)] * len(patients), size=repeats)
    samples = (draws @ matrices.reshape(len(patients), -1)).reshape(
        (repeats, *matrices.shape[1:])
    )
    point = matrix_scores(matrices.sum(axis=0))
    boot = matrix_scores(samples)
    output = {}
    for name, value, resampled in zip(("accuracy", "macro_f1"), point, boot):
        differences = value[:, 1] - value[:, 0]
        resampled_differences = (resampled[:, :, 1] - resampled[:, :, 0]).mean(axis=1)
        low, high = np.quantile(resampled_differences, [0.025, 0.975])
        output.update({f"delta_{name}": float(differences.mean()),
                       f"delta_{name}_95ci_low": float(low),
                       f"delta_{name}_95ci_high": float(high),
                       f"delta_{name}_seed_sd": float(differences.std(ddof=1)) if len(seeds) > 1 else None})
    return output


def summarize(run, pairs_done, comparison_pairs=PAIRS):
    summary = run / "summary"
    summary.mkdir(exist_ok=True)
    scenarios = defaultdict(list)
    per_job = []
    for fold, seed in pairs_done:
        current = run / f"fold-{fold}" / f"seed-{seed}"
        for path in sorted(current.glob("*/predictions.csv")):
            if not (path.parent / "complete.json").is_file():
                continue
            rows = read_csv(path)
            scenarios[path.parent.name].extend(rows)
            per_job.append({"scenario": path.parent.name, "fold": fold, "seed": seed,
                            **report(rows, path.parent)})
    if not per_job:
        raise ValueError("No completed scenarios")
    write_csv(summary / "per_fold_seed.csv", per_job)

    per_seed = []
    for scenario, rows in scenarios.items():
        target = summary / scenario
        target.mkdir(exist_ok=True)
        write_csv(target / "predictions.csv", rows)
        for seed in sorted({int(r["seed"]) for r in rows}):
            seed_rows = [r for r in rows if int(r["seed"]) == seed]
            seed_target = target / f"seed-{seed}"
            seed_target.mkdir(exist_ok=True)
            per_seed.append({"scenario": scenario, "seed": seed,
                             **report(seed_rows, seed_target)})
            plot_report(seed_target)
    write_csv(summary / "per_seed.csv", per_seed)
    aggregate = []
    for scenario in sorted(scenarios):
        values = [r for r in per_seed if r["scenario"] == scenario]
        row = {"scenario": scenario, "seeds": len(values), "unique_test_patients": values[0]["patients"]}
        for metric in ("accuracy", "macro_f1", "macro_auc"):
            data = [r[metric] for r in values if r[metric] is not None]
            row[f"{metric}_mean"] = float(np.mean(data)) if data else None
            row[f"{metric}_sd"] = float(np.std(data, ddof=1)) if len(data) > 1 else None
        aggregate.append(row)
    write_csv(summary / "metrics_by_scenario.csv", aggregate)

    comparisons = []
    for baseline, treatment in comparison_pairs:
        if baseline in scenarios and treatment in scenarios:
            comparisons.append({"baseline": baseline, "treatment": treatment,
                                **bootstrap(scenarios[baseline], scenarios[treatment])})
    if comparisons:
        write_csv(summary / "paired_patient_bootstrap.csv", comparisons)
    heatmaps = []
    for fold, seed in pairs_done:
        for path in sorted((run / f"fold-{fold}" / f"seed-{seed}").glob("*/xai/index.csv")):
            heatmaps.extend({"scenario": path.parent.parent.name, "fold": fold, "seed": seed, **row}
                            for row in read_csv(path))
    if heatmaps:
        write_csv(summary / "xai_index.csv", heatmaps)
        groups = defaultdict(list)
        for row in heatmaps:
            groups[(row["scenario"], row["kind"])].append(row)
        aoi = []
        for (scenario, kind), group in sorted(groups.items()):
            annotated = [r for r in group if r["gradcam_in_aoi"] != ""]
            aoi.append({
                "scenario": scenario, "kind": kind, "heatmaps": len(group),
                "annotated": len(annotated),
                "gradcam_hit_rate": float(np.mean([int(r["gradcam_in_aoi"]) for r in annotated])) if annotated else None,
                "scorecam_hit_rate": float(np.mean([int(r["scorecam_in_aoi"]) for r in annotated])) if annotated else None,
            })
        write_csv(summary / "xai_aoi_summary.csv", aoi)
    write_json(summary / "coverage.json", {
        "fold_seed_jobs": [{"fold": fold, "seed": seed} for fold, seed in pairs_done],
        "scenarios": dict((name, len(rows)) for name, rows in scenarios.items()),
        "bootstrap_repeats": 2000,
        "bootstrap_unit": "patient grouped across images and training seeds",
    })
