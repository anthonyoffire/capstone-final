import faulthandler
faulthandler.enable()

import warnings
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*")

import os
import traceback
from multiprocessing.spawn import freeze_support
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import argparse

from dataset import AgeDataset
from model import build_model
from image_shuffler import PIL_Shuffler, validate_grid_size
from batch_transforms import BatchImageTransforms



IMAGE_SIZE = 128
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5
MIN_DELTA = 0.0001
LR = 3e-4
MIN_AGE = 5
MAX_AGE = 70
AGE_RANGE = MAX_AGE - MIN_AGE
NUM_WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = True
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_ROOT / "synthetic_csv"
SAVE_DIR = PROJECT_ROOT / "best_models"
TRAIN_CSV = CSV_DIR / "train_cn18.csv"
VAL_CSV = CSV_DIR / "val_cn18.csv"
SAVE_PATH = None
GRID_SIZE = 1

MODEL = "efficientnet_b0"
MODELS = [
    # "resnet18",
    # "resnet34",
    # "resnet50",
    # "densenet121",
    # "densenet169",Y
    # "densenet201",
    # "efficientnet_b3",
    # "efficientnet_v2_s",
    # "convnext_tiny",
    "efficientnet_b0"
]
FACE_CROP_MARGIN = 0.10
M_SHORT_NAMES = {
    model_name: f"en{model_name.rsplit('_', 1)[-1]}"
    for model_name in MODELS
    if model_name.startswith("efficientnet")
}
M_SHORT_NAMES.update({
    "resnet50": "rn50",
    "densenet121": "dn121",
    "convnext_tiny": "cnt",
})


def _resolve_input_path(path, base_dir):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.parts and path.parts[0].casefold() == base_dir.name.casefold():
        return (base_dir.parent / path).resolve()
    return (base_dir / path).resolve()


def get_training_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        PIL_Shuffler(grid_size=GRID_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_validation_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        PIL_Shuffler(grid_size=GRID_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_gpu_input_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.PILToTensor(),
    ])


def run(face_crop=False, resume_existing=False):
    print("Device:", DEVICE)
    if face_crop:
        print("YuNet face cropping enabled.")
    else:
        print("Face cropping disabled.")

    batch_transforms = None
    if DEVICE == "cuda":
        train_tf = get_gpu_input_transforms()
        validation_tf = get_gpu_input_transforms()
        batch_transforms = BatchImageTransforms(
            grid_size=GRID_SIZE,
            device=DEVICE,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        print("Image shuffling and augmentation will run on CUDA.")
    else:
        train_tf = get_training_transforms()
        validation_tf = get_validation_transforms()

    face_crop_margin = FACE_CROP_MARGIN if face_crop else None
    train_ds = AgeDataset(
        TRAIN_CSV,
        transform=train_tf,
        face_crop_margin=face_crop_margin,
    )
    validation_ds = AgeDataset(
        VAL_CSV,
        transform=validation_tf,
        face_crop_margin=face_crop_margin,
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    validation_loader = DataLoader(
        validation_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    print(len(MODELS))
    for model_name in MODELS:
        try:
            model = build_model(model_name).to(DEVICE)
            short_name = M_SHORT_NAMES[model_name]
            face_suffix = "_face" if face_crop else ""
            SAVE_PATH = SAVE_DIR / (
                f"{short_name}_{TRAIN_CSV.stem}_g{GRID_SIZE}{face_suffix}.pth"
            )
            if resume_existing:
                if os.path.isfile(SAVE_PATH):
                    checkpoint = torch.load(SAVE_PATH, map_location=DEVICE)
                    if checkpoint.get("face_crop_margin") != face_crop_margin:
                        raise ValueError(
                            f"Checkpoint preprocessing does not match this run: "
                            f"{SAVE_PATH}"
                        )
                    model.load_state_dict(checkpoint["model_state_dict"])
                    print(f"Loaded checkpoint weights from {SAVE_PATH}")
                else:
                    print(f"No checkpoint found at {SAVE_PATH}; starting with fresh weights.")
            criterion = nn.L1Loss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

            use_amp = (DEVICE == "cuda")

            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            best_val_loss = float("inf")
            epochs_without_improvement = 0

            for epoch in range(1, MAX_EPOCHS + 1):
                print(f"\nEpoch {epoch}")

                model.train()
                running_loss = 0.0

                total_images = len(train_ds)
                with tqdm(total=total_images, desc="train", unit="img") as pbar:
                    for images, ages, _ in train_loader:
                        batch_len = len(images)
                        images = images.to(DEVICE, non_blocking=True)
                        if batch_transforms is not None:
                            images = batch_transforms(images, augment=True)
                        ages = ages.to(DEVICE, non_blocking=True).unsqueeze(1)

                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            preds = model(images)
                            loss = criterion(preds, ages)

                        scaler.scale(loss).backward()

                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                        scaler.step(optimizer)
                        scaler.update()

                        running_loss += loss.item()
                        # Update image count and display in progress bar
                        pbar.update(batch_len)
                        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                train_loss = running_loss / max(1, len(train_loader))
                print(f"Train loss (normalized MAE): {train_loss:.4f}")

                # Validation
                model.eval()
                val_running_loss = 0.0
                with tqdm(total=len(validation_ds), desc="val", unit="img") as pbar:
                    with torch.no_grad():
                        for images, ages, _ in validation_loader:
                            batch_len = len(images)
                            images = images.to(DEVICE, non_blocking=True)
                            if batch_transforms is not None:
                                images = batch_transforms(images)
                            ages = ages.to(DEVICE, non_blocking=True).unsqueeze(1)

                            with torch.amp.autocast("cuda", enabled=use_amp):
                                preds = model(images)
                                loss = criterion(preds, ages)

                            val_running_loss += loss.item()
                            pbar.update(batch_len)
                            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

                val_loss = val_running_loss / max(1, len(validation_loader))
                print(f"Validation loss: {val_loss:.4f}")

                print("LR:", scheduler.get_last_lr()[0])

                scheduler.step()

                if val_loss < best_val_loss - MIN_DELTA:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                    os.makedirs(SAVE_DIR, exist_ok=True)
                    torch.save({
                        "model_name": model_name,
                        "model_state_dict": model.state_dict(),
                        "image_size": IMAGE_SIZE,
                        "max_age": MAX_AGE,
                        "min_age": MIN_AGE,
                        "grid_size": GRID_SIZE,
                        "face_crop_margin": face_crop_margin,
                    }, SAVE_PATH)
                    print(f"Saved new best checkpoint -> {SAVE_PATH} (Val Loss: {val_loss:.4f})")
                else:
                    epochs_without_improvement += 1
                    print(f"No significant improvement for {epochs_without_improvement}/{PATIENCE} epoch(s).")
                    if epochs_without_improvement >= PATIENCE:
                        print(f"Early stopping after epoch {epoch}.")
                        break
        except Exception as e:
            print(f"Error training {model_name}: {e}")
            traceback.print_exc()
            raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train an age-regression model from labeled image CSVs."
    )
    parser.add_argument(
        "-g", "--grid_size",
        type=validate_grid_size,
        default=GRID_SIZE,
        help="Grid size (e.g., 4 creates a 4x4 grid). Must be a power of 2 <= 128, > 0"
    )
    parser.add_argument(
        "-t", "--training_csv",
        type=Path,
        default=Path("train_cn18.csv"),
        help="Training CSV; relative paths resolve under synthetic_csv/.",
    )
    parser.add_argument(
        "-v", "--validation_csv",
        type=Path,
        default=Path("val_cn18.csv"),
        help="Validation CSV; relative paths resolve under synthetic_csv/.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=SAVE_DIR,
        help="Directory for regression checkpoints.",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Crop to the largest YuNet-detected face; CSVs must include face metadata.",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Initialize from an existing checkpoint with the same run settings.",
    )
    args = parser.parse_args()
    GRID_SIZE = args.grid_size
    TRAIN_CSV = _resolve_input_path(args.training_csv, CSV_DIR)
    VAL_CSV = _resolve_input_path(args.validation_csv, CSV_DIR)
    SAVE_DIR = args.checkpoint_dir.expanduser()
    if not SAVE_DIR.is_absolute():
        SAVE_DIR = (PROJECT_ROOT / SAVE_DIR).resolve()
    for csv_path in (TRAIN_CSV, VAL_CSV):
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
    freeze_support()
    run(
        face_crop=args.face_crop,
        resume_existing=args.resume_existing,
    )