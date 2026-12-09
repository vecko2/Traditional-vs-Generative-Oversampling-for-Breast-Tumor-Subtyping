#!/usr/bin/env python3
"""Copy compact experiment artifacts and regenerate the 256-to-224 figures."""

import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).resolve().parent
RUNS = {
    "breakhis-convnext-a10-256-parallel-v1": "convnext",
    "breakhis-classical-gan-256-parallel-v1": "classical",
}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def copy_artifacts():
    for run_id in RUNS:
        source = ROOT / "results" / run_id
        target = DEST / "artifacts" / run_id
        target.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "folds.csv", "fold_distribution.csv"):
            shutil.copy2(source / name, target / name)
        shutil.copytree(source / "summary", target / "summary", dirs_exist_ok=True)
        for seed in (0, 1, 2):
            seed_dir = source / "fold-1" / f"seed-{seed}"
            filename = "environment.json" if RUNS[run_id] == "convnext" else "classical_environment.json"
            if (seed_dir / filename).is_file():
                shutil.copy2(seed_dir / filename, target / f"environment-seed-{seed}.json")

    source = ROOT / "results" / "breakhis-convnext-a10-256-parallel-v1"
    index = rows(source / "summary" / "xai_index.csv")
    output = DEST / "xai-examples"
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    for method in ("cgan", "stylegan"):
        candidates = [r for r in index if r["scenario"] == "convnext_original"
                      and r["seed"] == "0" and r["kind"] == method
                      and "carcinoma" in r["actual"] and r["predicted"] == r["actual"]]
        if not candidates:
            candidates = [r for r in index if r["scenario"] == "convnext_original"
                          and r["seed"] == "0" and r["kind"] == method]
        for row in candidates:
            image = source / "fold-1" / "seed-0" / "convnext_original" / "xai" / f"{row['sample']}.png"
            if image.is_file():
                filename = f"{method}-{row['actual']}-{row['sample']}.png"
                shutil.copy2(image, output / filename)
                selected.append({**row, "panel": filename})
                break
    if selected:
        with (output / "index.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=selected[0].keys())
            writer.writeheader()
            writer.writerows(selected)


def convnext_plot():
    data = rows(DEST / "artifacts" / "breakhis-convnext-a10-256-parallel-v1"
                / "summary" / "metrics_by_scenario.csv")
    data.sort(key=lambda r: ("original", "random", "cgan", "stylegan").index(
        r["scenario"].removeprefix("convnext_")))
    names = ["Baseline", "Random", "cGAN", "StyleGAN2-ADA"]
    values = [
        ([float(r["accuracy_mean"]) for r in data], [float(r["accuracy_sd"]) for r in data]),
        ([float(r["macro_f1_mean"]) for r in data], [float(r["macro_f1_sd"]) for r in data]),
        ([float(r["macro_auc_mean"]) for r in data], [float(r["macro_auc_sd"]) for r in data]),
    ]
    titles = ("Accuracy", "Macro-F1", "Macro-AUC")
    colors = ("#64748b", "#f59e0b", "#2563eb", "#0f766e")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, title, (means, sds) in zip(axes, titles, values, strict=True):
        ax.bar(range(4), means, yerr=sds, capsize=3, color=colors, width=0.72,
               edgecolor="white", linewidth=0.7)
        ax.set_title(title, fontweight="semibold")
        ax.set_xticks(range(4), names, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean across three seeds (error bar: SD)")
    fig.suptitle("ConvNeXt-Tiny | 256px synthetic data, 224px classifier input", y=1.03,
                 fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(DEST / "convnext-metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def classical_plots():
    data = rows(DEST / "artifacts" / "breakhis-classical-gan-256-parallel-v1"
                / "summary" / "metrics_by_scenario.csv")
    labels = {
        "pftas": "PFTAS",
        "texture_color": "Haralick + RGB histogram",
        "original": "No oversampling",
        "random": "Random",
        "cgan": "cGAN",
        "stylegan": "StyleGAN2-ADA",
    }
    parsed = []
    for row in data:
        parts = row["scenario"].split("_")
        model = parts[0]
        sampling = parts[-1]
        feature = "texture_color" if "texture" in parts else "pftas"
        parsed.append({**row, "model": model, "feature": feature, "sampling": sampling})
    parsed.sort(key=lambda r: float(r["accuracy_mean"]))
    colors = {"svm": "#2563eb", "rf": "#0f766e", "knn": "#d97706"}
    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    y = np.arange(len(parsed))
    for i, row in enumerate(parsed):
        ax.errorbar(float(row["accuracy_mean"]), i, xerr=float(row["accuracy_sd"]),
                    fmt="o", color=colors[row["model"]], capsize=2, markersize=5)
    ticklabels = [f"{r['model'].upper()} · {labels[r['feature']]} · {labels[r['sampling']]}"
                  for r in parsed]
    ax.set_yticks(y, ticklabels, fontsize=8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_xlim(0.2, 0.5)
    ax.set_xlabel("Mean accuracy across three seeds (error bar: SD)")
    ax.set_title("Classical ML | all 24 classifier-feature-sampling combinations",
                 fontweight="semibold", pad=12)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color,
                          label=model.upper(), markersize=7)
               for model, color in colors.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(DEST / "classical-accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metric_fields = (("accuracy_mean", "Accuracy"), ("macro_f1_mean", "Macro-F1"),
                     ("macro_auc_mean", "Macro-AUC"))
    matrix = np.array([[float(row[field]) for field, _ in metric_fields] for row in parsed])
    fig, ax = plt.subplots(figsize=(7.6, 10.5))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(3), [name for _, name in metric_fields])
    ax.set_yticks(y, ticklabels, fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if matrix[i, j] > 0.58 else "#172554")
    ax.set_title("Classical ML | mean metrics", fontweight="semibold", pad=12)
    fig.colorbar(image, ax=ax, label="Score")
    fig.tight_layout()
    fig.savefig(DEST / "classical-metric-heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def bootstrap_plot():
    data = rows(DEST / "artifacts" / "breakhis-convnext-a10-256-parallel-v1"
                / "summary" / "paired_patient_bootstrap.csv")
    data = [r for r in data if r["baseline"] == "convnext_original"]
    order = ("convnext_random", "convnext_cgan", "convnext_stylegan")
    data.sort(key=lambda r: order.index(r["treatment"]))
    names = ("Random", "cGAN", "StyleGAN2-ADA")
    means = np.array([float(r["delta_accuracy"]) for r in data]) * 100
    low = np.array([float(r["delta_accuracy_95ci_low"]) for r in data]) * 100
    high = np.array([float(r["delta_accuracy_95ci_high"]) for r in data]) * 100
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.errorbar(means, y, xerr=(means - low, high - means), fmt="o", capsize=4,
                color="#1d4ed8", ecolor="#64748b", markersize=7)
    ax.axvline(0, color="#991b1b", linewidth=1, linestyle="--")
    ax.set_yticks(y, names)
    ax.set_xlabel("Accuracy difference from no-oversampling baseline (percentage points)")
    ax.set_title("Paired patient-bootstrap interval (95%)", fontweight="semibold")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(DEST / "convnext-paired-delta.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def metrics_table():
    data = rows(DEST / "artifacts" / "breakhis-classical-gan-256-parallel-v1"
                / "summary" / "metrics_by_scenario.csv")
    lines = [
        "# Hasil lengkap ML tradisional, tiga seed",
        "",
        "Semua angka adalah rata-rata ± simpangan baku pada test split yang sama.",
        "",
        "| Model | Fitur | Sampling | Akurasi | Macro-F1 | Macro-AUC |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    method_names = {"original": "Tanpa oversampling", "random": "Random",
                    "cgan": "cGAN", "stylegan": "StyleGAN2-ADA"}
    feature_names = {"pftas": "PFTAS", "texture_color": "Haralick + RGB"}
    for row in sorted(data, key=lambda r: (r["scenario"].split("_")[0], r["scenario"])):
        parts = row["scenario"].split("_")
        feature = "texture_color" if "texture" in parts else "pftas"
        model = parts[0].upper()
        sampling = parts[-1]
        def value(metric):
            return f"{float(row[metric + '_mean']):.3f} ± {float(row[metric + '_sd']):.3f}"
        lines.append(f"| {model} | {feature_names[feature]} | {method_names[sampling]} | "
                     f"{value('accuracy')} | {value('macro_f1')} | {value('macro_auc')} |")
    (DEST / "metrics-classical.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    copy_artifacts()
    convnext_plot()
    classical_plots()
    bootstrap_plot()
    metrics_table()
    print(f"Report artifacts written to {DEST}")
