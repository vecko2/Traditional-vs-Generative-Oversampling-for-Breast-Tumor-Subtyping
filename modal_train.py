"""Run with modal run modal_train.py --run-id <name>."""

import hashlib
import importlib.metadata
import os
import re
from itertools import product
from pathlib import Path

import modal

from breast_experiment.data import CLASSICAL_SCENARIOS, NEURAL_SCENARIOS

SOURCE = Path(__file__).resolve().parent
DATA = Path("/dataset")
RESULTS = Path("/results/runs")
STYLE_REVISION = "d72cc7d041b42ec8e806021a205ed9349f87c6a4"
DATA_VOLUME = modal.Volume.from_name(
    os.environ.get("BREAKHIS_DATA_VOLUME", "breakhis-original-data"), create_if_missing=True
)
RESULT_VOLUME = modal.Volume.from_name(
    os.environ.get("BREAKHIS_RESULTS_VOLUME", "breakhis-experiment-results"), create_if_missing=True
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==1.26.4", "scikit-learn==1.7.2", "Pillow==11.3.0", "matplotlib==3.10.7",
                 "mahotas==1.4.18", "joblib==1.5.2")
    .add_local_python_source("breast_experiment")
)
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .run_commands(
        "git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git /opt/stylegan2-ada-pytorch",
        f"git -C /opt/stylegan2-ada-pytorch checkout {STYLE_REVISION}",
    )
    .add_local_file(SOURCE / "breast_experiment" / "stylegan_compat.py",
                    "/opt/stylegan_compat.py", copy=True)
    .run_commands("python /opt/stylegan_compat.py /opt/stylegan2-ada-pytorch")
    .pip_install("torch==2.5.1+cu124", "torchvision==0.20.1+cu124",
                 extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(
        "numpy==1.26.4", "scikit-learn==1.7.2", "Pillow==11.3.0", "matplotlib==3.10.7",
        "grad-cam==1.5.5", "opencv-python==4.11.0.86",
        "click==8.1.8", "tqdm==4.67.1", "pyspng==0.1.4", "scipy==1.15.3",
        "imageio-ffmpeg==0.6.0", "requests==2.32.5", "psutil==7.1.3", "setuptools==80.9.0",
    )
    .env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "MAX_JOBS": "2"})
    .add_local_python_source("breast_experiment")
)
app = modal.App("breakhis-oversampling")


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=7200, max_containers=1,
              volumes={str(DATA): DATA_VOLUME, "/results": RESULT_VOLUME})
def prepare_run(cfg):
    import json
    from breast_experiment.data import fold_rows, label_distribution, prepare, read_csv, write_csv, write_json

    RESULT_VOLUME.reload()
    DATA_VOLUME.reload()
    directory = RESULTS / cfg["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "config.json"
    if metadata.is_file():
        if json.loads(metadata.read_text()) != cfg:
            raise ValueError("This run ID already has a different configuration or source. Use a new run ID.")
    else:
        write_json(metadata, cfg)
        RESULT_VOLUME.commit()
    rows = prepare()
    DATA_VOLUME.commit()
    manifest = directory / "folds.csv"
    if manifest.is_file() and read_csv(manifest) != read_csv(DATA / "folds.csv"):
        raise ValueError("Dataset split changed after this run was created")
    write_csv(manifest, rows)
    counts = []
    for fold in (1, 2, 3):
        for partition, split in zip(("train", "test"), fold_rows(rows, fold)):
            counts.append({"fold": fold, "partition": partition, "images": len(split),
                           "patients": len({row["patient_id"] for row in split}),
                           **label_distribution(split)})
    write_csv(directory / "fold_distribution.csv", counts)
    source_run = cfg.get("reuse_generators_from")
    if source_run:
        source_config = directory.parent / source_run / "config.json"
        if not source_config.is_file():
            raise FileNotFoundError(f"Reusable GAN run not found: {source_run}")
        source_cfg = json.loads(source_config.read_text())
        if (cfg["gan_resolution"] != source_cfg["gan_resolution"]
                or cfg["gan_epochs"] != source_cfg["gan_epochs"]
                or cfg["style_kimg"] != source_cfg["style_kimg"]
                or set(cfg["folds"]) - set(source_cfg["folds"])
                or set(cfg["seeds"]) - set(source_cfg["seeds"])):
            raise ValueError("Reusable GAN run does not match resolution, training budget, fold or seed")
    RESULT_VOLUME.commit()
    return len(rows)


@app.function(image=gpu_image, gpu="A10", cpu=4, memory=16384, timeout=86400,
              max_containers=3, volumes={str(DATA): DATA_VOLUME, "/results": RESULT_VOLUME})
def train_one(cfg, fold, seed):
    import torch
    from breast_experiment.data import write_json
    from breast_experiment.train import run_job

    RESULT_VOLUME.reload()
    DATA_VOLUME.reload()
    directory = RESULTS / cfg["run_id"]
    current = directory / f"fold-{fold}" / f"seed-{seed}"
    current.mkdir(parents=True, exist_ok=True)
    write_json(current / "environment.json", {
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchvision", "numpy", "scikit-learn", "grad-cam")},
    })
    return run_job(directory, fold, seed, cfg, RESULT_VOLUME.commit)


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=3600, max_containers=3,
              volumes={str(DATA): DATA_VOLUME, "/results": RESULT_VOLUME})
def train_classical(cfg, fold, seed):
    from breast_experiment.classical import run_classical

    RESULT_VOLUME.reload()
    DATA_VOLUME.reload()
    return run_classical(RESULTS / cfg["run_id"], fold, seed, cfg, RESULT_VOLUME.commit)


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=3600, volumes={"/results": RESULT_VOLUME})
def aggregate(run_id, completed):
    from breast_experiment.evaluation import summarize

    RESULT_VOLUME.reload()
    summarize(RESULTS / run_id, completed)
    RESULT_VOLUME.commit()


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=600,
              volumes={"/results": RESULT_VOLUME})
def read_run_config(run_id):
    import json

    RESULT_VOLUME.reload()
    return json.loads((RESULTS / run_id / "config.json").read_text())


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=3600,
              volumes={str(DATA): DATA_VOLUME, "/results": RESULT_VOLUME})
def evaluate_aoi(run_id):
    import json
    from breast_experiment.evaluation import summarize, update_aoi

    RESULT_VOLUME.reload()
    DATA_VOLUME.reload()
    directory = RESULTS / run_id
    coverage = json.loads((directory / "summary" / "coverage.json").read_text())
    pairs = [(row["fold"], row["seed"]) for row in coverage["fold_seed_jobs"]]
    count = update_aoi(directory, DATA / "annotations")
    if not count:
        raise ValueError("No masks matched annotation_key in the XAI manifests")
    summarize(directory, pairs)
    RESULT_VOLUME.commit()
    return count


@app.local_entrypoint()
def score_aoi(run_id: str):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("Invalid run ID")
    print(f"Heatmaps matched to masks: {evaluate_aoi.remote(run_id)}")


@app.local_entrypoint()
def continue_run(run_id: str, seeds: str = ""):
    """Continue incomplete jobs in an existing run, reusing saved checkpoints."""
    cfg = read_run_config.remote(run_id)
    seed_values = cfg["seeds"] if not seeds else sorted({int(value) for value in seeds.split(",")})
    if set(seed_values) - set(cfg["seeds"]):
        raise ValueError("Requested seeds are not part of this run")
    jobs = [(cfg, fold, seed) for fold in cfg["folds"] for seed in seed_values]
    results = list(train_one.starmap(jobs, return_exceptions=True))
    failures = [str(result) for result in results if isinstance(result, BaseException)]
    if failures:
        raise RuntimeError("Continuation incomplete: " + " | ".join(failures))
    aggregate.remote(run_id, sorted((fold, seed) for fold in cfg["folds"] for seed in seed_values))
    print(f"Continued existing run {run_id} for seeds {seed_values}")


@app.local_entrypoint()
def main(run_id: str, seeds: str = "0,1,2", folds: str = "1,2,3", scenarios: str = "all",
         epochs: int = 25, gan_epochs: int = 200, gan_resolution: int = 128,
         style_kimg: int = 400, batch_size: int = 8, xai: bool = True,
         smoke: bool = False, prepare_only: bool = False, reuse_generators_from: str = ""):
    """Choose an immutable run ID, then prepare data and run fold/seed jobs."""
    allowed = (*NEURAL_SCENARIOS, *CLASSICAL_SCENARIOS)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("Use a run ID of 1–80 letters, digits, hyphens or underscores")
    seed_values = sorted({int(value) for value in seeds.split(",")})
    fold_values = sorted({int(value) for value in folds.split(",")})
    selections = {"all": allowed, "classical": CLASSICAL_SCENARIOS, "neural": NEURAL_SCENARIOS}
    chosen = list(selections.get(scenarios, dict.fromkeys(s.strip() for s in scenarios.split(","))))
    if min(seed_values) < 0 or max(seed_values) >= 2**31 or set(fold_values) - {1, 2, 3}:
        raise ValueError("Use nonnegative 31-bit seeds and fold numbers 1, 2 or 3")
    if set(chosen) - set(allowed):
        raise ValueError(f"Unknown scenario. Available: {', '.join(allowed)}")
    if min(epochs, gan_epochs, style_kimg, batch_size) < 1 or gan_resolution not in (64, 128, 256):
        raise ValueError("Training budgets must be positive. Use GAN resolution 64, 128 or 256")
    source_digest = hashlib.sha256()
    for path in [Path(__file__).resolve(), *sorted((SOURCE / "breast_experiment").glob("*.py"))]:
        source_digest.update(path.read_bytes())
    cfg = {
        "run_id": run_id, "seeds": seed_values, "folds": fold_values, "scenarios": chosen,
        "epochs": 1 if smoke else epochs, "gan_epochs": 1 if smoke else gan_epochs,
        "gan_resolution": gan_resolution, "style_kimg": 1 if smoke else style_kimg,
        "batch_size": batch_size, "xai": xai, "smoke": smoke,
        "source_sha256": source_digest.hexdigest(), "stylegan_revision": STYLE_REVISION,
    }
    if reuse_generators_from:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", reuse_generators_from):
            raise ValueError("Invalid reusable generator run ID")
        cfg["reuse_generators_from"] = reuse_generators_from
    count = prepare_run.remote(cfg)
    print(f"{count} original PNG images available. Run: {run_id}")
    if prepare_only:
        return
    jobs = [(cfg, fold, seed) for fold, seed in product(fold_values, seed_values)]
    workers = []
    if set(chosen).intersection(CLASSICAL_SCENARIOS):
        workers.append(("classical", train_classical))
    if set(chosen).intersection(NEURAL_SCENARIOS):
        workers.append(("neural", train_one))
    completed = {(fold, seed) for _, fold, seed in jobs}
    failures = []
    for name, worker in workers:
        for (_, fold, seed), result in zip(jobs, worker.starmap(jobs, return_exceptions=True), strict=True):
            if isinstance(result, BaseException):
                completed.discard((fold, seed))
                failures.append(f"{name}, fold={fold}, seed={seed}: {result}")
    if completed:
        aggregate.remote(run_id, sorted(completed))
    print(f"Download: modal volume get breakhis-experiment-results /runs/{run_id} ./results/{run_id}")
    if failures:
        raise RuntimeError("Incomplete run. Rerun the same invocation to retry. " + " | ".join(failures))
