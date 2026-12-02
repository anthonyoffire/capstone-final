import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import faulthandler
faulthandler.enable()

import warnings
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*")

import random
from multiprocessing.spawn import freeze_support
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms
import argparse
from tqdm import tqdm
from model import build_model
from image_shuffler import PIL_Shuffler, validate_grid_size
from batch_transforms import BatchImageTransforms
from binary_age_dataset import BinaryAgeDataset
from face_crop import (
    FACIAL_FEATURE_CHOICES,
    FACIAL_FEATURES,
    normalize_facial_features,
    print_feature_detection_summary,
)

IMAGE_SIZE = 128
GRID_SIZE = 1 # grid size x: x by x grid
FACE_CROP_MARGIN = 0.10
INCREMENT_SHUFFLE_SEED = True
MODELS = [f"efficientnet_b{index}" for index in range(8)] + [
    "resnet50",
    "densenet121",
    "convnext_tiny",
]
MODEL_NAME = MODELS[0]
BATCH_SIZE = 32
NUM_EPOCHS = 30
MIN_EPOCHS = 1
PATIENCE = 5
MIN_DELTA = 0.0001
NUM_WORKERS = 4
PIN_MEMORY = True
CHECKPOINT_DIR = Path("./best_models_bin/")
CSV_BASE_DIR = Path("./synthetic_csv")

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

def get_training_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        PIL_Shuffler(
            grid_size=GRID_SIZE,
            increment_seed=INCREMENT_SHUFFLE_SEED,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])


def get_validation_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        PIL_Shuffler(
            grid_size=GRID_SIZE,
            increment_seed=INCREMENT_SHUFFLE_SEED,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])


def get_gpu_input_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.PILToTensor(),
    ])

def main(
    training_csv: Path,
    validation_csv: Path,
    face_crop: bool = False,
    face_margin: float = FACE_CROP_MARGIN,
    stretch_face: bool = False,
    exclude_features: tuple[str, ...] = (),
    second_pass_grid: int = 1,
):
    if not 0.0 <= face_margin <= 0.5:
        raise ValueError("Face margin must be between 0 and 0.5.")
    exclude_features = normalize_facial_features(exclude_features)
    if second_pass_grid > 1 and not exclude_features:
        raise ValueError(
            "--second-pass-grid requires --exclude-features to select "
            "which feature tiles to shuffle."
        )
    if stretch_face and not (face_crop or exclude_features):
        raise ValueError(
            "--stretch-face requires --face-crop or --exclude-features."
        )
    training_csv = CSV_BASE_DIR / training_csv
    validation_csv = CSV_BASE_DIR / validation_csv
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    num_channels = 3
    num_gpus = 1
    device = torch.device("cuda:0" if (torch.cuda.is_available() and num_gpus > 0) else "cpu")

    batch_transforms = None
    if device.type == "cuda" or exclude_features:
        train_transform = get_gpu_input_transforms()
        val_transform = get_gpu_input_transforms()
        batch_transforms = BatchImageTransforms(
            grid_size=GRID_SIZE,
            device=device,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            increment_seed=INCREMENT_SHUFFLE_SEED,
            second_pass_grid_size=second_pass_grid,
        )
        if device.type == "cuda":
            print("Image shuffling and augmentation will run on CUDA.")
        else:
            print("Feature-protected shuffling and augmentation will run on CPU.")
    else:
        train_transform = get_training_transforms()
        val_transform = get_validation_transforms()

    face_crop_margin = face_margin if face_crop else None
    if face_crop:
        if stretch_face:
            print("YuNet face processing enabled with fork-style 320x320 stretching.")
        else:
            print(
                f"YuNet face cropping enabled with "
                f"{face_margin:.0%} margin on each side."
            )
    if exclude_features:
        print(
            "Shuffle-protected features: "
            + ", ".join(exclude_features)
            + "."
        )
    if second_pass_grid > 1:
        print(f"Feature-only second shuffle pass enabled at g{second_pass_grid}.")
    train_dataset = BinaryAgeDataset(
        training_csv,
        transform=train_transform,
        face_crop_margin=face_crop_margin,
        stretch_face=stretch_face,
        excluded_features=exclude_features,
        image_size=IMAGE_SIZE,
        collect_feature_stats=True,
    )
    validation_dataset = BinaryAgeDataset(
        validation_csv,
        transform=val_transform,
        face_crop_margin=face_crop_margin,
        stretch_face=stretch_face,
        excluded_features=exclude_features,
        image_size=IMAGE_SIZE,
        collect_feature_stats=True,
    )

    if len(train_dataset) == 0:
        raise ValueError("No training images were found.")
    if len(validation_dataset) == 0:
        raise ValueError("No validation images were found.")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = torch.utils.data.DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    classifier = build_model(MODEL_NAME).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(classifier.parameters())

    train_source_name = Path(training_csv).stem
    short_name = M_SHORT_NAMES[MODEL_NAME]
    face_suffix = ""
    if stretch_face:
        face_suffix = "_stretchface"
    elif face_crop:
        face_suffix = f"_face{face_margin * 100:g}pct"
    exclude_suffix = (
        "_exclude" + "-".join(exclude_features)
        if exclude_features
        else ""
    )
    second_pass_suffix = (
        f"_p2g{second_pass_grid}" if second_pass_grid > 1 else ""
    )
    ckpt_path = CHECKPOINT_DIR / (
        f"{short_name}_{train_source_name}_g{GRID_SIZE}"
        f"{second_pass_suffix}{face_suffix}{exclude_suffix}.pt"
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    for epoch in range(NUM_EPOCHS):
        classifier.train()
        train_loss_sum = 0.0
        train_count = 0
        with tqdm(
            total=len(train_dataset),
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} train",
            unit="img",
        ) as pbar:
            for batch in train_loader:
                if exclude_features:
                    inputs, labels, protected_pixel_masks = batch
                else:
                    inputs, labels = batch
                    protected_pixel_masks = None
                inputs = inputs.to(device, non_blocking=True)
                if batch_transforms is not None:
                    inputs = batch_transforms(
                        inputs,
                        augment=True,
                        protected_pixel_masks=protected_pixel_masks,
                    )
                labels = labels.to(device=device, dtype=torch.float32)
                optimizer.zero_grad()
                output = classifier(inputs).view(-1)
                err = criterion(output, labels)
                batch_loss = err.item()
                train_loss_sum += batch_loss * inputs.size(0)
                train_count += inputs.size(0)
                err.backward()
                optimizer.step()
                pbar.update(inputs.size(0))
                pbar.set_postfix(loss=f"{batch_loss:.4f}")

        train_loss = train_loss_sum / train_count
        print(f"Train loss: {train_loss:.6f}")

        classifier.eval()
        val_loss_sum = 0.0
        val_count = 0
        with tqdm(
            total=len(validation_dataset),
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} val",
            unit="img",
        ) as pbar:
            with torch.no_grad():
                for batch in val_loader:
                    if exclude_features:
                        inputs, labels, protected_pixel_masks = batch
                    else:
                        inputs, labels = batch
                        protected_pixel_masks = None
                    inputs = inputs.to(device, non_blocking=True)
                    if batch_transforms is not None:
                        inputs = batch_transforms(
                            inputs,
                            protected_pixel_masks=protected_pixel_masks,
                        )
                    labels = labels.to(device=device, dtype=torch.float32)
                    output = classifier(inputs).view(-1)
                    err = criterion(output, labels)
                    batch_loss = err.item()
                    val_loss_sum += batch_loss * inputs.size(0)
                    val_count += inputs.size(0)
                    pbar.update(inputs.size(0))
                    pbar.set_postfix(loss=f"{batch_loss:.4f}")

        val_loss = val_loss_sum / val_count
        print(f"Validation loss: {val_loss:.6f}")

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": classifier.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "image_size": IMAGE_SIZE,
                    "num_channels": num_channels,
                    "face_crop_margin": face_crop_margin,
                    "stretch_face": stretch_face,
                    "shuffle_excluded_features": list(exclude_features),
                    "second_pass_grid_size": second_pass_grid,
                },
                ckpt_path,
            )
            print(
                f"Saved best validation checkpoint to {ckpt_path} "
                f"(loss={val_loss:.6f})"
            )
        else:
            epochs_without_improvement += 1
            print(
                f"No validation improvement for "
                f"{epochs_without_improvement}/{PATIENCE} epoch(s)."
            )
            if (
                epoch + 1 >= MIN_EPOCHS
                and epochs_without_improvement >= PATIENCE
            ):
                print(f"Early stopping after epoch {epoch + 1}.")
                break

    print_feature_detection_summary(
        "Training",
        train_dataset.face_detection_data,
    )
    print_feature_detection_summary(
        "Validation",
        validation_dataset.face_detection_data,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Train a binary age classifier from labeled CSV manifests."
    )
    parser.add_argument(
        "-g", "--grid_size",
        type=validate_grid_size,
        default=GRID_SIZE,
        help="Grid size (e.g., 4 creates a 4x4 grid). Must be a power of 2 <= 128, > 0"
    )
    parser.add_argument(
        "--second-pass-grid",
        type=validate_grid_size,
        default=1,
        help=(
            "Optional grid size for a second pass that shuffles feature-overlapping "
            "tiles only (default: 1, disables the second pass). Requires "
            "--exclude-features."
        ),
    )
    parser.add_argument(
        "-t",
        "--training_csv",
        type=Path,
        required=True,
        help="Training CSV; relative paths resolve from CSV_BASE_DIR.",
    )
    parser.add_argument(
        "-v",
        "--validation_csv",
        type=Path,
        required=True,
        help="Validation CSV; relative paths resolve from CSV_BASE_DIR.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=CHECKPOINT_DIR,
        help="Directory for saved checkpoints (defaults to CHECKPOINT_DIR).",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default=MODEL_NAME,
        help="Torchvision model architecture to train (defaults to efficientnet_b0).",
    )
    parser.add_argument(
        "--increment-shuffle-seed",
        action=argparse.BooleanOptionalAction,
        default=INCREMENT_SHUFFLE_SEED,
        help="Use a different shuffle seed for each image (default: enabled).",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Enable YuNet face preprocessing; by default crop the largest detected face.",
    )
    parser.add_argument(
        "--face-margin",
        type=float,
        default=FACE_CROP_MARGIN,
        help="Margin added on each side of the face box (0..0.5; default: 0.10).",
    )
    parser.add_argument(
        "--stretch-face",
        action="store_true",
        help=(
            "Use the fork-style 320x320 stretched full image and first YuNet "
            "detection instead of the native-size largest-face crop."
        ),
    )
    parser.add_argument(
        "--exclude-features",
        nargs="+",
        choices=FACIAL_FEATURE_CHOICES,
        default=(),
        metavar="FEATURE",
        help=(
            "Keep tiles overlapping these facial features fixed in the first "
            "pass; when --second-pass-grid is enabled, shuffle those tiles in "
            "the second pass. Choose any combination of: "
            + ", ".join(FACIAL_FEATURES)
            + ". Codes: re=right_eye, n=nose, m=mouth, f=forehead, c=cheek."
        ),
    )
    args = parser.parse_args()
    if not 0.0 <= args.face_margin <= 0.5:
        parser.error("--face-margin must be between 0 and 0.5.")
    if args.stretch_face and not (args.face_crop or args.exclude_features):
        parser.error("--stretch-face requires --face-crop or --exclude-features.")
    if args.second_pass_grid > 1 and not args.exclude_features:
        parser.error("--second-pass-grid requires --exclude-features.")
    GRID_SIZE = args.grid_size
    CHECKPOINT_DIR = args.checkpoint_dir
    INCREMENT_SHUFFLE_SEED = args.increment_shuffle_seed
    MODEL_NAME = args.model
    freeze_support()
    main(
        training_csv=args.training_csv,
        validation_csv=args.validation_csv,
        face_crop=args.face_crop,
        face_margin=args.face_margin,
        stretch_face=args.stretch_face,
        exclude_features=tuple(args.exclude_features),
        second_pass_grid=args.second_pass_grid,
    )
