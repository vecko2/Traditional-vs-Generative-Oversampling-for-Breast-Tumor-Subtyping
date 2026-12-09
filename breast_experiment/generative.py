"""Fit generators on one fold and write labeled synthetic training PNGs."""

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

from .data import CLASSES, ROOT, write_csv
from .models import Discriminator, Generator

STYLE = Path("/opt/stylegan2-ada-pytorch")


class GANDataset(Dataset):
    def __init__(self, rows, resolution):
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution)), transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row["image"]) as source:
            image = self.transform(source.convert("RGB"))
        return image, CLASSES.index(row["label"])


def requirements(rows):
    counts = Counter(r["label"] for r in rows)
    target = max(counts.values())
    return [target - counts[label] for label in CLASSES]


def sample_batches(rows, directory, cfg, seed, batch_size):
    pools = [("images", requirements(rows), seed + 881)]
    if cfg["xai"]:
        pools.append(("xai_images", [1] * len(CLASSES), seed + 1881))
    for pool, counts, sample_seed in pools:
        rng = torch.Generator(device="cuda").manual_seed(sample_seed)
        for index, needed in enumerate(counts):
            target = directory / pool / CLASSES[index]
            target.mkdir(parents=True, exist_ok=True)
            for offset in range(0, needed, batch_size):
                paths = [target / f"{number:04d}.png"
                         for number in range(offset, min(offset + batch_size, needed))]
                yield pool, index, paths, rng


def synthetic_row(path, label, method, pool):
    return {"image": str(path), "label": label, "patient_id": "", "test_fold": "",
            "kind": method, "pool": pool}


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_cgan(rows, directory, cfg, persist):
    resolution = cfg["gan_resolution"]
    loader = DataLoader(GANDataset(rows, resolution), batch_size=32, shuffle=True, num_workers=2)
    generator = Generator(resolution).cuda()
    discriminator = Discriminator(resolution).cuda()
    loss_fn = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    checkpoint = directory / "checkpoint.pt"
    history = []
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        generator.load_state_dict(state["generator"])
        discriminator.load_state_dict(state["discriminator"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    for epoch in range(len(history), cfg["gan_epochs"]):
        g_loss = d_loss = 0.0
        for real, labels in loader:
            real, labels = real.cuda(), labels.cuda()
            noise = torch.randn(len(real), 100, device="cuda")
            fake = generator(noise, labels)
            discriminator.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            d_real, d_fake = discriminator(real, labels), discriminator(fake.detach(), labels)
            loss_d = (loss_fn(d_real, torch.full_like(d_real, 0.9))
                      + loss_fn(d_fake, torch.zeros_like(d_fake))) / 2
            loss_d.backward()
            opt_d.step()
            discriminator.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            score = discriminator(fake, labels)
            loss_g = loss_fn(score, torch.ones_like(score))
            loss_g.backward()
            opt_g.step()
            g_loss += loss_g.item()
            d_loss += loss_d.item()
        history.append({"epoch": epoch + 1, "generator_loss": g_loss / len(loader),
                        "discriminator_loss": d_loss / len(loader)})
        print(f"cGAN epoch {epoch + 1}: {history[-1]}", flush=True)
        if (epoch + 1) % 10 == 0 or epoch + 1 == cfg["gan_epochs"]:
            atomic_save({
                "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "history": history,
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            }, checkpoint)
            write_csv(directory / "history.csv", history)
            persist()
    return generator.eval()


def cgan_images(rows, directory, cfg, seed, persist):
    generator = train_cgan(rows, directory, cfg, persist)
    with torch.inference_mode():
        for pool, index, paths, rng in sample_batches(rows, directory, cfg, seed, 32):
            labels = torch.full((len(paths),), index, device="cuda", dtype=torch.long)
            samples = generator(torch.randn(len(paths), 100, device="cuda", generator=rng), labels)
            for path, sample in zip(paths, samples):
                save_image((sample + 1) / 2, path)
                yield synthetic_row(path, CLASSES[index], "cgan", pool)


def stylegan_images(rows, directory, cfg, seed, persist):
    temporary = Path("/tmp") / f"stylegan-train-{os.getpid()}"
    temporary.mkdir(exist_ok=False)
    try:
        labels = []
        for index, row in enumerate(rows):
            filename = f"{index:05d}.png"
            with Image.open(ROOT / row["image"]) as source:
                source.convert("RGB").resize(
                    (cfg["gan_resolution"],) * 2, Image.Resampling.BICUBIC
                ).save(temporary / filename)
            labels.append([filename, CLASSES.index(row["label"])])
        (temporary / "dataset.json").write_text(json.dumps({"labels": labels}))
        training = directory / "training"
        snapshots = sorted(training.glob("*/network-snapshot-*.pkl"))
        completed = [p for p in snapshots if int(p.stem.rsplit("-", 1)[1]) >= cfg["style_kimg"]]
        if completed:
            snapshot = completed[-1]
        else:
            command = [
                sys.executable, str(STYLE / "train.py"), f"--outdir={training}",
                f"--data={temporary}", "--gpus=1", "--cfg=auto", "--cond=1",
                "--aug=ada", "--metrics=none", f"--kimg={cfg['style_kimg']}",
                "--batch=16", "--workers=2", f"--seed={seed}",
                f"--snap={max(1, min(10, cfg['style_kimg'] // 4))}",
            ]
            # Run a clean training job after an interrupted fit. NVLabs resume
            # restores weights only, which would change the configured schedule.
            environment = {**os.environ, "PYTHONPATH": f"{STYLE}:/root"}
            subprocess.run(command, check=True, cwd=STYLE, env=environment)
            snapshot = max(training.glob("*/network-snapshot-*.pkl"),
                           key=lambda p: (p.parent.name, p.name))
            persist()
        with (directory / "snapshot.txt").open("w") as stream:
            stream.write(str(snapshot.relative_to(directory)) + "\n")
        sys.path.insert(0, str(STYLE))
        import legacy

        with snapshot.open("rb") as stream:
            generator = legacy.load_network_pkl(stream)["G_ema"].requires_grad_(False).cuda()
        with torch.inference_mode():
            for pool, index, paths, rng in sample_batches(rows, directory, cfg, seed, 16):
                noise = torch.randn(len(paths), generator.z_dim, device="cuda", generator=rng)
                condition = torch.zeros(len(paths), generator.c_dim, device="cuda")
                condition[:, index] = 1
                images = generator(noise, condition, noise_mode="const")
                pixels = ((images.permute(0, 2, 3, 1) * 127.5 + 128)
                          .clamp(0, 255).to(torch.uint8).cpu().numpy())
                for path, sample in zip(paths, pixels):
                    Image.fromarray(np.ascontiguousarray(sample)).save(path)
                    yield synthetic_row(path, CLASSES[index], "stylegan", pool)
    finally:
        shutil.rmtree(temporary)


def generate(method, rows, directory, cfg, seed, persist):
    from .data import read_csv

    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "samples.csv"
    if completed.is_file():
        samples = read_csv(completed)
    else:
        produce = {"cgan": cgan_images, "stylegan": stylegan_images}[method]
        samples = list(produce(rows, directory, cfg, seed, persist))
        if samples:
            write_csv(completed, samples)
        persist()
    training = [{key: value for key, value in row.items() if key != "pool"}
                for row in samples if row["pool"] == "images"]
    xai = [row for row in samples if row["pool"] == "xai_images"]
    if (len(training) != sum(requirements(rows)) or len(xai) != (len(CLASSES) if cfg["xai"] else 0)
            or any(not Path(r["image"]).is_file() for r in samples)):
        raise ValueError(f"Incomplete synthetic set for {method}")
    return training, xai
