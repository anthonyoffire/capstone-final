"""Compare the training image transforms on CPU and CUDA without model training."""

import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from image_shuffler import PIL_Shuffler, SEED
from batch_transforms import BatchImageTransforms


REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "synthetic_csv" / "serenity8020_train.csv"
NUM_IMAGES = 10000
IMAGE_SIZE = 128
GRID_SIZE = 16
BATCH_SIZE = 64
NUM_WORKERS = 4
PIN_MEMORY = True
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class BenchmarkDataset(Dataset):
    def __init__(self, csv_path: Path, image_transform=None):
        rows = pd.read_csv(csv_path).head(NUM_IMAGES)
        self.image_paths = [
            (REPO_ROOT / Path(path)).resolve()
            for path in rows["file_path"]
        ]
        self.image_transform = image_transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        with Image.open(self.image_paths[index]) as image_file:
            image = image_file.convert("RGB")
            if self.image_transform is not None:
                image = self.image_transform(image)
        return image


def make_cpu_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        PIL_Shuffler(grid_size=GRID_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def make_loader(dataset):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this benchmark needs a CUDA GPU.")
    if IMAGE_SIZE % GRID_SIZE != 0:
        raise ValueError("GRID_SIZE must evenly divide IMAGE_SIZE.")
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    device = torch.device("cuda")
    cpu_dataset = BenchmarkDataset(CSV_PATH, image_transform=make_cpu_transform())
    gpu_dataset = BenchmarkDataset(
        CSV_PATH,
        image_transform=transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.PILToTensor(),
        ]),
    )
    if len(cpu_dataset) != NUM_IMAGES:
        raise ValueError(
            f"Expected at least {NUM_IMAGES} rows in {CSV_PATH}, "
            f"found {len(cpu_dataset)}."
        )

    gpu_transform = BatchImageTransforms(
        grid_size=GRID_SIZE,
        device=device,
        mean=MEAN,
        std=STD,
        seed=SEED,
    )
    gpu_transform(
        torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8, device=device),
        augment=True,
    )
    torch.cuda.synchronize()

    cpu_loader = make_loader(cpu_dataset)
    cpu_start = time.perf_counter()
    with tqdm(total=NUM_IMAGES, desc="CPU transforms", unit="img") as pbar:
        for images in cpu_loader:
            images = images.to(device, non_blocking=True)
            pbar.update(images.shape[0])
    torch.cuda.synchronize()
    cpu_seconds = time.perf_counter() - cpu_start

    gpu_loader = make_loader(gpu_dataset)
    gpu_start = time.perf_counter()
    with tqdm(total=NUM_IMAGES, desc="GPU transforms", unit="img") as pbar:
        for images in gpu_loader:
            images = images.to(device, non_blocking=True)
            gpu_transform(images, augment=True)
            pbar.update(images.shape[0])
    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - gpu_start

    print(f"\nImages per run: {NUM_IMAGES}; grid size: {GRID_SIZE}")
    print("Both runs include file loading and CPU resize.")
    print("CPU run also transfers transformed float tensors to CUDA.")
    print("GPU run transfers resized uint8 tensors, then transforms on CUDA.")
    print(f"CPU transforms: {cpu_seconds:.3f}s ({NUM_IMAGES / cpu_seconds:.2f} images/s)")
    print(f"GPU transforms: {gpu_seconds:.3f}s ({NUM_IMAGES / gpu_seconds:.2f} images/s)")
    print(f"Speedup (CPU time / GPU time): {cpu_seconds / gpu_seconds:.2f}x")


if __name__ == "__main__":
    main()
