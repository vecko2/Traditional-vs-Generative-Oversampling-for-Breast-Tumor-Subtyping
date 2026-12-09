#!/usr/bin/env python3
"""Regenerate presentation figures for both GAN resolutions."""

import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS = {
    128: ("breakhis-neural-a10-holdout-v1", "breakhis-classical-gan-224-holdout-v1"),
    256: ("breakhis-convnext-a10-256-parallel-v1", "breakhis-classical-gan-256-parallel-v1"),
}
METHODS = {"original": "Baseline", "random": "Random", "cgan": "cGAN", "stylegan": "StyleGAN2-ADA"}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def copy_xai_examples(source, dest):
    index = rows(source / "summary" / "xai_index.csv")
    output = dest / "xai-examples"
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    for method in ("real", "cgan", "stylegan"):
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


def convnext_plot(summary, dest, resolution):
    data = [r for r in rows(summary / "metrics_by_scenario.csv")
            if r["scenario"].startswith("convnext_")]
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
        ax.bar_label(ax.containers[-1], labels=[f"{v:.1%}" for v in means], padding=4, fontsize=9)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean across three seeds (error bar: SD)")
    fig.suptitle(f"ConvNeXt-Tiny | GAN {resolution} px → model input 224 px", y=1.03,
                 fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(dest / "convnext-metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def classical_plots(summary, dest, resolution):
    data = rows(summary / "metrics_by_scenario.csv")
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
    means = [float(r["accuracy_mean"]) for r in parsed]
    deviations = [float(r["accuracy_sd"]) for r in parsed]
    ax.barh(y, means, xerr=deviations, color=[colors[r["model"]] for r in parsed],
            height=0.62, capsize=2, error_kw={"elinewidth": 1})
    for i, (mean, sd) in enumerate(zip(means, deviations, strict=True)):
        ax.text(mean + sd + 0.008, i, f"{mean:.1%}", va="center", fontsize=8)
    ticklabels = [f"{r['model'].upper()} · {labels[r['feature']]} · {labels[r['sampling']]}"
                  for r in parsed]
    ax.set_yticks(y, ticklabels, fontsize=8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_xlim(0, 0.55)
    ax.set_xlabel("Mean accuracy across three seeds (error bar: SD)")
    ax.set_title(f"Classical ML | 24 combinations · GAN {resolution} px → features at 224 px",
                 fontweight="semibold", pad=12)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color,
                          label=model.upper(), markersize=7)
               for model, color in colors.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(dest / "classical-accuracy.png", dpi=180, bbox_inches="tight")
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
    ax.set_title(f"Classical ML | mean metrics · GAN {resolution} px → 224 px", fontweight="semibold", pad=12)
    fig.colorbar(image, ax=ax, label="Score")
    fig.tight_layout()
    fig.savefig(dest / "classical-metric-heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def bootstrap_plot(summary, dest, resolution, classical=False):
    data = [r for r in rows(summary / "paired_patient_bootstrap.csv")
            if r["baseline"].endswith("_original")
            and (classical or r["baseline"] == "convnext_original")]
    prefixes = sorted({r["baseline"].removesuffix("_original") for r in data})
    data.sort(key=lambda r: (r["baseline"], list(METHODS).index(r["treatment"].rsplit("_", 1)[1])))
    names = []
    for row in data:
        prefix, method = row["treatment"].rsplit("_", 1)
        name = METHODS[method]
        if len(prefixes) > 1:
            model = prefix.split("_", 1)[0].upper()
            feature = "Haralick/RGB" if "texture" in prefix else "PFTAS"
            name = f"{model} · {feature} · {name}"
        names.append(name)

    family = "Classical ML" if classical else "ConvNeXt-Tiny"
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 8 if classical else 3.5))
    for ax, metric, name in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1"), strict=True):
        y = np.arange(len(data))
        mean = np.array([float(r[f"delta_{metric}"]) for r in data]) * 100
        low = np.array([float(r[f"delta_{metric}_95ci_low"]) for r in data]) * 100
        high = np.array([float(r[f"delta_{metric}_95ci_high"]) for r in data]) * 100
        ax.hlines(y, low, high, color="#64748b", lw=1.3)
        ax.scatter(mean, y, color="#2563eb", s=16, zorder=3)
        ax.axvline(0, color="#991b1b", linestyle="--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Difference from baseline (percentage points)")
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(f"{family} | GAN {resolution} px · paired patient bootstrap (95% CI)")
    fig.tight_layout()
    fig.savefig(dest / ("classical-paired-delta.png" if classical else "convnext-paired-delta.png"),
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def subtype_recall(convnext, classical, dest, resolution):
    best_ml = max(rows(classical / "metrics_by_scenario.csv"), key=lambda r: float(r["accuracy_mean"]))
    scenarios = [(convnext / f"convnext_{method}", f"ConvNeXt · {name}")
                 for method, name in METHODS.items()]
    best_scenario = best_ml["scenario"]
    model = best_scenario.split("_", 1)[0].upper()
    method = best_scenario.rsplit("_", 1)[1]
    feature_name = "Haralick/RGB" if "texture" in best_scenario else "PFTAS"
    scenarios.append((classical / best_ml["scenario"], f"{model.upper()} + {feature_name} · {METHODS[method]}"))
    values = []
    for folder, _ in scenarios:
        per_seed = [rows(folder / f"seed-{seed}" / "per_class.csv") for seed in (0, 1, 2)]
        labels = [r["label"] for r in per_seed[0]]
        values.append(np.mean([[float(r["recall"]) for r in seed] for seed in per_seed], axis=0))
    fig, ax = plt.subplots(figsize=(10.7, 4.6))
    matrix = np.asarray(values)
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), [label.replace("_", " ") for label in labels],
                  rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(scenarios)), [name for _, name in scenarios], fontsize=8)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.0%}", ha="center", va="center",
                color="white" if value > 0.57 else "#172554")
    fig.colorbar(image, ax=ax, label="Recall")
    ax.set_title(f"Recall by tumor subtype | GAN {resolution} px · mean across three seeds")
    fig.tight_layout()
    fig.savefig(dest / "subtype-recall.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def accuracy_overview():
    names = [*METHODS.values(), "Best classical ML"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (resolution, (cnn_run, ml_run)) in enumerate(RUNS.items()):
        cnn = {r["scenario"]: r for r in rows(RESULTS / cnn_run / "summary" / "metrics_by_scenario.csv")}
        ml = rows(RESULTS / ml_run / "summary" / "metrics_by_scenario.csv")
        scenarios = [cnn[f"convnext_{method}"] for method in METHODS]
        scenarios.append(max(ml, key=lambda r: float(r["accuracy_mean"])))
        mean = [float(r["accuracy_mean"]) for r in scenarios]
        sd = [float(r["accuracy_sd"]) for r in scenarios]
        bars = ax.bar(x + (i - 0.5) * 0.35, mean, yerr=sd, capsize=3, width=0.35,
                      color=("#2563eb", "#0f766e")[i], label=f"GAN {resolution} → input 224 px")
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in mean], padding=4, fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 0.65)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_ylabel("Mean test accuracy (error bar: SD across three seeds)")
    ax.set_title("BreaKHis 200× | ConvNeXt-Tiny and best classical ML")
    ax.axvline(3.5, color="#cbd5e1", linewidth=1)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "accuracy-overview.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    for resolution, (cnn_run, ml_run) in RUNS.items():
        dest = RESULTS / "figures" / f"{resolution}-to-224"
        dest.mkdir(parents=True, exist_ok=True)
        cnn = RESULTS / cnn_run / "summary"
        ml = RESULTS / ml_run / "summary"
        convnext_plot(cnn, dest, resolution)
        classical_plots(ml, dest, resolution)
        bootstrap_plot(cnn, dest, resolution)
        bootstrap_plot(ml, dest, resolution, classical=True)
        subtype_recall(cnn, ml, dest, resolution)
        copy_xai_examples(cnn.parent, dest)
        print(f"Figures written to {dest}")
    accuracy_overview()
