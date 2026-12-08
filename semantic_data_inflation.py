import argparse
import csv
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

from sdi import (
    DEFAULT_TAU_HIGH, DEFAULT_TAU_LOW, Oracles, augmented_view,
    crop_region, quality_score, select_scale,
)


def arguments():
    parser = argparse.ArgumentParser(description="Generate original/SDI training pairs.")
    parser.add_argument("--data_name", choices=("custom", "imagenet", "cifar10", "cifar100"),
                        default="custom")
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--val_dir", type=Path, help="Optional validation ImageFolder or CIFAR test root.")
    parser.add_argument("--output_dir", type=Path, required=True, help="New dataset directory.")
    parser.add_argument("--size", type=int, help="Resize the shorter side and center crop before SDI.")
    parser.add_argument("--download", action="store_true", help="Download official CIFAR archives.")
    parser.add_argument("--yolo_model_path", default="yolo11x.pt")
    parser.add_argument("--sam_checkpoint", type=Path, default=Path("sam_vit_h_4b8939.pth"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_half_precision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--tau_low", type=float, default=DEFAULT_TAU_LOW)
    parser.add_argument("--tau_high", type=float, default=DEFAULT_TAU_HIGH)
    args = parser.parse_args()
    args.weights = (args.alpha, args.beta, args.gamma)
    if min(args.weights) < 0 or not math.isclose(sum(args.weights), 1.0, abs_tol=1e-6):
        parser.error("Quality weights must be non-negative and sum to one.")
    if not 0 <= args.tau_low < args.tau_high <= 1:
        parser.error("Routing thresholds must satisfy 0 <= tau_low < tau_high <= 1.")
    if args.size is not None and args.size < 1:
        parser.error("--size must be positive.")
    args.device = torch.device(args.device)
    if args.device.type not in ("cpu", "cuda"):
        parser.error("--device must select CPU or CUDA.")
    if args.use_half_precision is None:
        args.use_half_precision = args.device.type == "cuda"
    if args.use_half_precision and args.device.type != "cuda":
        parser.error("FP16 oracle inference requires CUDA.")
    return args


def load_splits(args):
    if args.data_name.startswith("cifar"):
        loader = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[args.data_name]
        train = loader(args.train_dir, train=True, download=args.download)
        test_dir = args.val_dir or args.train_dir
        return train, loader(test_dir, train=False, download=args.download), "test"
    if args.download:
        raise ValueError("--download is supported for CIFAR-10/100.")
    if args.val_dir:
        train_dir, val_dir = args.train_dir.resolve(), args.val_dir.resolve()
        if train_dir.is_relative_to(val_dir) or val_dir.is_relative_to(train_dir):
            raise ValueError("Training and validation folders must be separate splits.")
    train = datasets.ImageFolder(args.train_dir)
    val = datasets.ImageFolder(args.val_dir) if args.val_dir else None
    if val is not None and val.class_to_idx != train.class_to_idx:
        raise ValueError("Training and validation folders must have matching class names.")
    return train, val, "val"


def source_id(dataset, index):
    if isinstance(dataset, datasets.ImageFolder):
        return Path(dataset.samples[index][0]).relative_to(dataset.root).as_posix()
    return f"train/{index}"


def generate(args):
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    for source in (args.train_dir, args.val_dir):
        if source is not None and output.is_relative_to(source.resolve()):
            raise ValueError("The output must be outside the input dataset.")
    train, evaluation, eval_split = load_splits(args)
    prepare = None
    if args.size:
        prepare = transforms.Compose([transforms.Resize(args.size), transforms.CenterCrop(args.size)])
    oracles = Oracles(args.yolo_model_path, args.sam_checkpoint, args.device, args.use_half_precision)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix=".sdi-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        with (stage / "pairs.csv").open("w", newline="", encoding="utf-8") as file:
            pairs = csv.writer(file)
            pairs.writerow(("source", "original", "view", "quality", "scale", "guidance",
                            "left", "top", "right", "bottom"))
            for index, (image, target) in enumerate(train):
                if prepare:
                    image = prepare(image)
                rgb = np.asarray(image)
                quality = quality_score(rgb, args.weights)
                scale = select_scale(*image.size, quality, args.tau_low, args.tau_high)
                box, mask = oracles.spatial_cue(rgb, scale)
                guidance = "box" if box is not None else "mask" if mask is not None else "random"
                torch.default_generator.manual_seed((args.seed + index) % (2 ** 64))
                region = crop_region(image, box, mask)
                folder = Path("train") / train.classes[target]
                (stage / folder).mkdir(parents=True, exist_ok=True)
                original = folder / f"{index:08d}_original.png"
                view = folder / f"{index:08d}_sdi.png"
                image.save(stage / original)
                augmented_view(image, region).save(stage / view)
                pairs.writerow((source_id(train, index), original.as_posix(), view.as_posix(),
                                f"{quality:.8f}", scale, guidance, *region))
                counts[guidance] += 1
        if evaluation is not None:
            for index, (image, target) in enumerate(evaluation):
                folder = stage / eval_split / evaluation.classes[target]
                folder.mkdir(parents=True, exist_ok=True)
                image.save(folder / f"{index:08d}.png")
        os.rename(stage, output)
    print(f"{len(train)} training pairs ({counts['box']} box, {counts['mask']} mask, "
          f"{counts['random']} random) in {output}")


if __name__ == "__main__":
    generate(arguments())
