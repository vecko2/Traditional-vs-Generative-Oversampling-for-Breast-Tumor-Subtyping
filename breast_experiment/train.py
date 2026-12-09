"""Train all selected scenarios for one held-out patient fold and one seed."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .data import CLASSES, NEURAL_SCENARIOS, ROOT, label_distribution, random_oversample, training_split, write_csv, write_json
from .evaluation import predictions, report
from .generative import atomic_save, generate, requirements
from .models import classifier

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)), transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30), transforms.ColorJitter(0.2, 0.2, 0.1, 0.05),
    transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def read_image(row):
    with Image.open(ROOT / row["image"]) as image:
        return image.convert("RGB")


class Images(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.transform(read_image(row)), CLASSES.index(row["label"])


def fit_classifier(name, train, test, directory, cfg, seed, persist):
    pretrain = not cfg["smoke"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    model = classifier(name, pretrained=pretrain).to(device)
    train_loader = DataLoader(Images(train, TRAIN_TRANSFORM), batch_size=cfg["batch_size"],
                              shuffle=True, num_workers=2, pin_memory=use_cuda)
    test_loader = DataLoader(Images(test, VAL_TRANSFORM), batch_size=cfg["batch_size"],
                             num_workers=2, pin_memory=use_cuda)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    checkpoint = directory / "model.pt"
    history = []
    state = None
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        history = state["history"]
        if "rng" in state:
            torch.set_rng_state(state["rng"])
            if use_cuda:
                torch.cuda.set_rng_state(state["cuda_rng"])
        if use_cuda and "scaler" in state:
            scaler.load_state_dict(state["scaler"])

    freeze_epochs = min(5, cfg["epochs"] - 1)
    opt = None
    previous = None
    for epoch in range(len(history), cfg["epochs"]):
        frozen = epoch < freeze_epochs
        if previous != frozen:
            for backbone in model.backbones():
                backbone.requires_grad_(not frozen)
            opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), weight_decay=1e-4)
            if state is not None and state.get("frozen") == frozen and "optimizer" in state:
                opt.load_state_dict(state["optimizer"])
            previous = frozen
        base = 1e-3 if frozen else 1e-4
        progress = epoch / max(freeze_epochs, 1) if frozen else (epoch - freeze_epochs) / (cfg["epochs"] - freeze_epochs)
        lr = base * (1 + math.cos(math.pi * progress)) / 2
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        if frozen:
            for backbone in model.backbones():
                backbone.eval()
        total_loss = correct = count = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_cuda):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            count += labels.numel()
            total_loss += loss.item() * labels.numel()
            correct += logits.argmax(1).eq(labels).sum().item()
        history.append({"epoch": epoch + 1, "train_loss": total_loss / count,
                        "train_accuracy": correct / count, "learning_rate": lr, "frozen": frozen,
                        "optimizer_steps": len(train_loader)})
        print(f"{directory.name} seed {seed}: {history[-1]}", flush=True)
        payload = {"model": model.state_dict(), "history": history, "class_order": CLASSES}
        if epoch + 1 < cfg["epochs"]:
            payload.update(optimizer=opt.state_dict(), scaler=scaler.state_dict(), frozen=frozen,
                           rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state() if use_cuda else None)
        atomic_save(payload, checkpoint)
        write_csv(directory / "history.csv", history)
        persist()
    model.eval()
    with torch.inference_mode():
        scores = np.concatenate([
            model(images.to(device, non_blocking=use_cuda)).softmax(1).cpu().numpy()
            for images, _ in test_loader
        ])
    return model, scores


def heatmaps(model, test, samples, directory, cfg, scores):
    from pytorch_grad_cam import GradCAM, ScoreCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    output = directory / "xai"
    output.mkdir(exist_ok=True)
    test_samples = [next(row for row in test if row["label"] == label) for label in CLASSES]
    selected = {row["image"] for row in test_samples}
    test_samples += [row for row, score in zip(test, scores)
                     if row["image"] not in selected and CLASSES[int(np.argmax(score))] != row["label"]][:4]
    model.requires_grad_(True)
    device = next(model.parameters()).device
    layer = [model.cam_layer()]
    records = []
    for index, row in enumerate(test_samples + samples):
        source = read_image(row)
        image = VAL_TRANSFORM(source).unsqueeze(0).to(device)
        rgb = np.asarray(source.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        with torch.no_grad():
            probability = model(image).softmax(1)[0]
        predicted = int(probability.argmax().item())
        # Use the known class as the shared target even on mistakes.
        targets = [ClassifierOutputTarget(CLASSES.index(row["label"]))]
        with GradCAM(model=model, target_layers=layer) as grad:
            grad_heat = grad(input_tensor=image, targets=targets)[0]
        with ScoreCAM(model=model, target_layers=layer) as score:
            score.batch_size = cfg["batch_size"]
            score_heat = score(input_tensor=image, targets=targets)[0]
        maps = (grad_heat, score_heat)
        sample = f"{index:03d}"
        filename = Path(row["image"]).stem
        kind = row.get("kind", "real")
        if kind == "real":
            annotation = Path("real") / f"{filename}.png"
        else:
            annotation = Path(*Path(row["image"]).parts[-8:]).with_suffix(".png")
        mask_path = ROOT / "annotations" / annotation
        mask = None
        if mask_path.is_file():
            with Image.open(mask_path) as mask_image:
                mask = np.asarray(mask_image.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0
            if not mask.any():
                raise ValueError(f"Empty annotation mask: {mask_path}")
        panel = [np.rint(rgb * 255).astype(np.uint8)] + [
            show_cam_on_image(rgb, cam, use_rgb=True) for cam in maps
        ]
        if mask is not None:
            marked = panel[0].copy()
            marked[mask] = (0.55 * marked[mask] + np.array([0, 115, 0])).astype(np.uint8)
            panel.insert(1, marked)
        Image.fromarray(np.concatenate(panel, axis=1)).save(output / f"{sample}.png")
        np.savez_compressed(output / f"{sample}.npz", gradcam=maps[0], scorecam=maps[1])
        hits = [int(mask.flat[int(cam.argmax())]) if mask is not None else None for cam in maps]
        records.append({
            "sample": sample, "image": row["image"], "kind": kind, "actual": row["label"],
            "target": row["label"], "predicted": CLASSES[predicted],
            "probability": float(probability[predicted].item()),
            "annotation_key": str(annotation), "annotation_available": mask is not None,
            "gradcam_in_aoi": hits[0], "scorecam_in_aoi": hits[1],
        })
    write_csv(output / "index.csv", records)


def run_job(run, fold, seed, cfg, persist):
    torch.set_num_threads(4)
    directory = run / f"fold-{fold}" / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    original, test = training_split(run, fold, cfg["smoke"])
    for name, rows in (("train", original), ("test", test)):
        write_csv(directory / f"{name}.csv", rows)
    requested = [name for name in cfg["scenarios"] if name in NEURAL_SCENARIOS]
    training = {"original": original, "random": random_oversample(original, seed)}
    synthetic_examples = []
    for method in ("cgan", "stylegan"):
        if any(name.endswith("_" + method) for name in requested):
            reuse_run = cfg.get("reuse_generators_from")
            if reuse_run:
                from .data import read_csv

                source = run.parent / reuse_run / f"fold-{fold}" / f"seed-{seed}" / "generators" / method
                samples = read_csv(source / "samples.csv")
                generated = [row for row in samples if row.get("pool") == "images"]
                examples = ([row for row in samples if row.get("pool") == "xai_images"]
                            if cfg["xai"] else [])
                if (len(generated) != sum(requirements(original))
                        or any(not Path(row["image"]).is_file() for row in generated + examples)):
                    raise ValueError(f"Incomplete reusable {method} images for fold={fold}, seed={seed}")
                generated = [{key: value for key, value in row.items() if key != "pool"}
                             for row in generated]
            else:
                seed_everything(seed)
                generated, examples = generate(
                    method, original, directory / "generators" / method, cfg, seed, persist
                )
            training[method] = original + generated
            synthetic_examples.extend(examples)

    for scenario in requested:
        target = directory / scenario
        if (target / "complete.json").is_file():
            continue
        target.mkdir(exist_ok=True)
        architecture, method = scenario.split("_", 1)
        train = training[method]
        write_csv(target / "training_manifest.csv", [{**r, "kind": r.get("kind", "real")} for r in train])
        write_json(target / "training_distribution.json", label_distribution(train))
        seed_everything(seed)
        model, scores = fit_classifier(architecture, train, test, target, cfg, seed, persist)
        if cfg["xai"]:
            heatmaps(model, test, synthetic_examples, target, cfg, scores)
        del model
        torch.cuda.empty_cache()
        results = predictions(test, scores, fold, seed)
        write_csv(target / "predictions.csv", results)
        report(results, target)
        write_json(target / "complete.json", {"scenario": scenario, "score_type": "softmax"})
        persist()
    return fold, seed
