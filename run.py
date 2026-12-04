import argparse
import csv
import json
import random
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from model import Diffusion, UNet, device_name


DATA = Path("data/Histopathology")
BATCH_SIZE = 32
EMA_DECAY = 0.995


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)


def save_checkpoint(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train(args):
    paths = sorted(args.data.glob("*.png"))
    if not paths:
        raise SystemExit(f"No PNG images in {args.data}.")

    checkpoint = args.out / "model.pt"
    if args.resume != checkpoint.is_file():
        raise SystemExit("Use --resume with an existing model.pt, or pick a new output directory.")
    state = torch.load(checkpoint, map_location="cpu") if args.resume else {}

    torch.manual_seed(42)
    device = device_name()
    model = UNet().to(device)
    diffusion = Diffusion(steps=100).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    losses = state.get("losses", [])
    ema = None
    if args.resume:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "ema" in state:
            ema = deepcopy(model).requires_grad_(False)
            ema.load_state_dict(state["ema"])

    pixels = np.stack([np.asarray(read_image(path)) for path in paths])
    images = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    loader = DataLoader(images, batch_size=BATCH_SIZE, shuffle=True)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Training on {device} with {len(images)} images", flush=True)

    for epoch in range(len(losses) + 1, args.epochs + 1):
        torch.manual_seed(42 + epoch)
        if epoch == 31:
            optimizer.param_groups[0]["lr"] = 1e-4
            ema = deepcopy(model).requires_grad_(False)

        total = torch.zeros((), device=device)
        for batch in loader:
            batch = batch.to(device, dtype=torch.float32) / 127.5 - 1
            optimizer.zero_grad()
            loss = diffusion.loss(model, batch)
            loss.backward()
            optimizer.step()
            if ema is not None:
                with torch.no_grad():
                    for average, current in zip(ema.parameters(), model.parameters()):
                        average.lerp_(current, 1 - EMA_DECAY)
            total += loss.detach() * len(batch)

        losses.append(total.item() / len(images))
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "steps": diffusion.steps,
            "losses": losses,
        }
        if ema is not None:
            state["ema"] = ema.state_dict()
        if epoch == 30:
            save_checkpoint(state, args.out / "epoch30.pt")
        save_checkpoint(state, checkpoint)
        print(f"Epoch {epoch}/{args.epochs}: {losses[-1]:.5f}", flush=True)

    with (args.out / "loss.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "noise_mse"])
        writer.writerows(enumerate(losses, start=1))

    from matplotlib.figure import Figure

    fig = Figure(figsize=(5, 3), layout="tight")
    ax = fig.subplots()
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set(xlabel="Epoch", ylabel="Noise prediction MSE")
    fig.savefig(args.out / "loss.png", dpi=160)


@torch.inference_mode()
def sample(args):
    dest = args.out / "samples"
    if dest.exists():
        raise SystemExit(f"{dest} already exists. Pick a new output directory.")

    torch.manual_seed(123)
    device = device_name()
    state = torch.load(args.checkpoint, map_location="cpu")
    model = UNet().to(device).eval()
    model.load_state_dict(state.get("ema", state["model"]))
    diffusion = Diffusion(steps=state["steps"]).to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    first_images = []
    with TemporaryDirectory(dir=args.out) as folder:
        folder = Path(folder)
        for start in range(0, args.count, BATCH_SIZE):
            count = min(BATCH_SIZE, args.count - start)
            images = (diffusion.sample(model, count).cpu() + 1) / 2
            for index, image in enumerate(images, start=start):
                save_image(image, folder / f"{index:05d}.png")
            if start == 0:
                first_images = images[:16]
            print(f"Generated {start + count}/{args.count}", flush=True)
        save_image(first_images, args.out / "samples_grid.png", nrow=4, padding=2)
        folder.rename(dest)


@torch.inference_mode()
def evaluate(args):
    from ignite.metrics import FID, InceptionScore
    from ignite.metrics.gan.utils import InceptionModel

    all_real = sorted(args.data.glob("*.png"))
    generated = sorted((args.out / "samples").glob("*.png"))
    count = 2500 if args.real_baseline else len(generated)
    required = 2 * count if args.real_baseline else count
    if count < 2 or len(all_real) < required:
        raise SystemExit("There are too few generated or real PNGs to evaluate.")

    real = random.Random(42).sample(all_real, count)
    if args.real_baseline:
        remaining = sorted(set(all_real) - set(real))
        generated = random.Random(43).sample(remaining, count)

    # Match the Ignite tutorial's conversion before the Inception model.
    prepare = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        transforms.ToPILImage(),
        transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    device = device_name()
    inception = InceptionModel(return_features=False, device=device)
    fid = FID(num_features=1000, feature_extractor=torch.nn.Identity())
    score = InceptionScore(num_features=1000, feature_extractor=torch.nn.Identity())

    for start in range(0, count, 16):
        batch = slice(start, start + 16)
        fake_batch = torch.stack([prepare(read_image(path)) for path in generated[batch]])
        real_batch = torch.stack([prepare(read_image(path)) for path in real[batch]])
        fake_prob = inception(fake_batch).cpu()
        real_prob = inception(real_batch).cpu()
        fid.update((fake_prob, real_prob))
        score.update(fake_prob)
        if (start + 16) % 512 == 0:
            print(f"Evaluated {start + 16}/{count}", flush=True)

    results = {
        "fid": float(fid.compute()),
        "inception_score": float(score.compute()),
        "images_per_group": count,
        "fid_features": 1000,
        "real_seed": 42,
    }
    if args.real_baseline:
        results["second_real_seed"] = 43
    filename = "real_baseline.json" if args.real_baseline else "metrics.json"
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, allow_nan=False)
    (args.out / filename).write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description="Train and test a small histopathology DDPM.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=DATA)
    training.add_argument("--out", type=Path, default=Path("results"))
    training.add_argument("--epochs", type=int, default=60)
    training.add_argument("--resume", action="store_true")
    sampling = commands.add_parser("sample")
    sampling.add_argument("checkpoint", type=Path)
    sampling.add_argument("--out", type=Path, required=True)
    sampling.add_argument("--count", type=int, default=2500)
    scoring = commands.add_parser("eval")
    scoring.add_argument("--data", type=Path, default=DATA)
    scoring.add_argument("--out", type=Path, required=True)
    scoring.add_argument("--real-baseline", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        train(args)
    elif args.command == "sample":
        if args.count < 1:
            parser.error("--count must be positive")
        sample(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
