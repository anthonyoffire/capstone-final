import warnings
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*")

import os
from collections import defaultdict
import csv
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import argparse
import pandas as pd
from dataset import AgeDataset
from model import build_model
from image_shuffler import PIL_Shuffler, validate_grid_size
from batch_transforms import BatchImageTransforms
from evaluation_metrics import wilson_confidence_interval
import matplotlib.pyplot as plt
from pathlib import Path
from face_crop import print_feature_detection_summary
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

MIN_AGE = 5
MAX_AGE = 70
AGE_RANGE = MAX_AGE - MIN_AGE
FACE_CROP_MARGIN = 0.10

IMAGE_SIZE = 128
BATCH_SIZE = 32
GRID_SIZE = 1
MODEL_NAME = "efficientnet_b0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_BASE_DIR = PROJECT_ROOT / "synthetic_csv"
MODEL_BASE_DIR = PROJECT_ROOT / "best_models"


def _resolve_input_path(path, base_dir):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.parts and path.parts[0].casefold() == base_dir.name.casefold():
        return (base_dir.parent / path).resolve()
    return (base_dir / path).resolve()


def get_evaluation_transforms():
    if DEVICE == "cuda":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.PILToTensor(),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        PIL_Shuffler(grid_size=GRID_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_batch_evaluation_transforms():
    if DEVICE != "cuda":
        return None
    return BatchImageTransforms(
        grid_size=GRID_SIZE,
        device=DEVICE,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )


def load_model(model_p, model_name=None):
    save_model = torch.load(model_p, map_location=DEVICE)
    checkpoint_model_name = model_name or save_model.get("model_name", MODEL_NAME)
    model = build_model(checkpoint_model_name).to(DEVICE)
    model.load_state_dict(save_model["model_state_dict"])
    model.eval()
    preprocessing = {
        "face_crop_margin": save_model.get("face_crop_margin"),
        "min_age": save_model.get("min_age", MIN_AGE),
        "max_age": save_model.get("max_age", MAX_AGE),
    }
    return model, preprocessing


def write_evaluation_markdown(
    report_path,
    model_path,
    csv_path,
    grid_size,
    regression_metrics,
    classification_rows,
):
    report_path = Path(report_path)
    lines = [
        "# Regression model evaluation",
        "",
        f"- **Checkpoint:** `{Path(model_path).stem}`",
        f"- **Evaluation CSV:** `{csv_path}`",
        f"- **Grid size:** {grid_size}",
        "",
        "## Overall regression metrics",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| MAE | {regression_metrics['mae']:.2f} years |",
        f"| RMSE | {regression_metrics['rmse']:.2f} years |",
        f"| Median absolute error | {regression_metrics['medae']:.2f} years |",
        f"| Bias | {regression_metrics['bias']:.2f} years |",
        f"| Standard error | {regression_metrics['std_err']:.2f} years |",
        f"| Maximum absolute error | {regression_metrics['max_err']:.2f} years |",
        f"| Samples | {regression_metrics['samples']:,} |",
        "",
        "## Classification metrics by age cutoff",
        "",
    ]

    for row in classification_rows:
        (
            threshold,
            accuracy,
            precision,
            recall,
            specificity,
            specificity_ci_lower,
            specificity_ci_upper,
            f1,
            tp,
            tn,
            fp,
            fn,
        ) = row
        actual_under_total = tn + fp
        actual_over_total = fn + tp
        predicted_under_total = tn + fn
        predicted_over_total = fp + tp
        total = actual_under_total + actual_over_total

        lines.extend([
            f"### Age cutoff: {threshold}",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| Accuracy | {accuracy:.2%} |",
            f"| Precision | {precision:.2%} |",
            f"| Recall | {recall:.2%} |",
            f"| Specificity | {specificity:.2%} |",
            f"| Specificity 95% CI | {specificity_ci_lower:.2%}-{specificity_ci_upper:.2%} |",
            f"| F1 score | {f1:.2%} |",
            "",
            "| Predicted / Actual "
            f"| Actual < {threshold} "
            f"| Actual >= {threshold} | Predicted total |",
            "|---|---:|---:|---:|",
            f"| Predicted < {threshold} | TN: {tn:,} "
            f"| FN: {fn:,} | {predicted_under_total:,} |",
            f"| Predicted >= {threshold} | FP: {fp:,} "
            f"| TP: {tp:,} | {predicted_over_total:,} |",
            f"| Actual total | {actual_under_total:,} "
            f"| {actual_over_total:,} | {total:,} |",
            "",
        ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def eval(
    csv_path,
    model_path,
    age_thresholds=(18,),
    output_dir="./eval_outputs",
    face_crop=False,
    model_name=None,
):
    os.makedirs(output_dir, exist_ok=True)
    model, preprocessing = load_model(model_path, model_name)
    face_crop_margin = preprocessing["face_crop_margin"]
    if face_crop:
        face_crop_margin = FACE_CROP_MARGIN
    if (preprocessing["min_age"], preprocessing["max_age"]) != (MIN_AGE, MAX_AGE):
        raise ValueError(
            "The checkpoint age range does not match AgeDataset's 5-70 normalization."
        )
    if face_crop_margin is not None:
        print("YuNet face cropping enabled.")
    else:
        print("Face cropping disabled according to checkpoint metadata.")

    trans = get_evaluation_transforms()
    batch_transforms = get_batch_evaluation_transforms()
    evaluation_dataset = AgeDataset(
        csv_path,
        transform=trans,
        face_crop_margin=face_crop_margin,
    )
    if evaluation_dataset.face_detection_data is not None:
        print_feature_detection_summary(
            "Test",
            evaluation_dataset.face_detection_data,
        )

    loader = DataLoader(
        evaluation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    errors = []
    errors_by_age = defaultdict(list)

    all_true_years = []
    all_pred_years = []
    all_file_paths = []

    with torch.no_grad():
        for images, ages, file_paths in tqdm(loader, desc="testing"):
            images = images.to(DEVICE, non_blocking=True)
            if batch_transforms is not None:
                images = batch_transforms(images)
            ages = ages.to(DEVICE, non_blocking=True).unsqueeze(1)

            preds = model(images)

            pred_years = preds * AGE_RANGE + MIN_AGE
            true_years = ages * AGE_RANGE + MIN_AGE

            batch_errors = (pred_years - true_years).cpu().numpy().flatten()
            batch_true_years = true_years.cpu().numpy().flatten()
            batch_pred_years = pred_years.cpu().numpy().flatten()

            errors.extend(batch_errors)
            all_true_years.extend(batch_true_years.tolist())
            all_pred_years.extend(batch_pred_years.tolist())
            all_file_paths.extend(file_paths)

            for true_age, pred_age, err in zip(batch_true_years, batch_pred_years, batch_errors):
                age_bucket = int(round(true_age))
                errors_by_age[age_bucket].append(err)
    errors = np.array(errors)
    all_true_years = np.array(all_true_years)
    all_pred_years = np.array(all_pred_years)

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    medae = np.median(np.abs(errors))
    bias = np.mean(errors)
    std_err = np.std(errors)
    max_err = np.max(np.abs(errors))

    print("\n=== Overall Regression Metrics ===")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"Median AE: {medae:.2f}")
    print(f"Bias: {bias:.2f}")
    print(f"Std Error: {std_err:.2f}")
    print(f"Max Error: {max_err:.2f}")
    print(f"Samples: {len(errors)}")

    per_age_reg_path = os.path.join(output_dir, "per_age_regression.csv")
    with open(per_age_reg_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["age", "count", "mae", "bias", "rmse"])

        for age in sorted(errors_by_age.keys()):
            age_errors = np.array(errors_by_age[age])
            writer.writerow([
                age,
                len(age_errors),
                np.mean(np.abs(age_errors)),
                np.mean(age_errors),
                np.sqrt(np.mean(age_errors ** 2))
            ])

    print(f"\nSaved: {per_age_reg_path}")

    summary_rows = []
    per_age_cls_rows = []

    for threshold in age_thresholds:
        true_cls = all_true_years >= threshold
        pred_cls = all_pred_years >= threshold

        tp = int(np.sum(pred_cls & true_cls))
        tn = int(np.sum((~pred_cls) & (~true_cls)))
        fp = int(np.sum(pred_cls & (~true_cls)))
        fn = int(np.sum((~pred_cls) & true_cls))

        total = len(all_true_years)
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificity_ci_lower, specificity_ci_upper = wilson_confidence_interval(
            tn, tn + fp
        )
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"\n=== Classification @ {threshold} ===")
        print(f"Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        print(
            f"Specificity: {specificity:.4f} "
            f"(95% CI: {specificity_ci_lower:.4f}-{specificity_ci_upper:.4f})"
        )

        summary_rows.append([
            threshold, accuracy, precision, recall, specificity,
            specificity_ci_lower, specificity_ci_upper, f1, tp, tn, fp, fn
        ])

        # per-age classification
        for age in sorted(set(int(round(x)) for x in all_true_years)):
            mask = np.round(all_true_years).astype(int) == age
            if np.sum(mask) == 0:
                continue

            age_true = all_true_years[mask]
            age_pred = all_pred_years[mask]

            age_acc = np.mean((age_true >= threshold) == (age_pred >= threshold))

            per_age_cls_rows.append([
                threshold, age, np.sum(mask), age_acc
            ])

    summary_path = os.path.join(output_dir, "summary_metrics.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "threshold", "accuracy", "precision", "recall",
            "specificity", "specificity_95ci_lower", "specificity_95ci_upper",
            "f1", "tp", "tn", "fp", "fn"
        ])
        writer.writerows(summary_rows)

    print(f"Saved: {summary_path}")

    per_age_cls_path = os.path.join(output_dir, "per_age_classification.csv")
    with open(per_age_cls_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "age", "count", "accuracy"])
        writer.writerows(per_age_cls_rows)

    print(f"Saved: {per_age_cls_path}")

    # --------------------------------------------------
    # Save all predictions
    # --------------------------------------------------

    predictions_df = pd.DataFrame({
        "target_age": all_true_years,
        "detected_age": all_pred_years,
        "error": all_pred_years - all_true_years,
        "file_path": all_file_paths,
    })

    predictions_path = os.path.join(output_dir, "age_predictions.csv")
    predictions_df.to_csv(predictions_path, index=False)

    print(f"Saved: {predictions_path}")

    # --------------------------------------------------
    # Mean predicted age vs target age
    # --------------------------------------------------

    mean_predictions = (
        predictions_df
        .assign(target_age_round=np.round(predictions_df["target_age"]).astype(int))
        .groupby("target_age_round")["detected_age"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        mean_predictions["target_age_round"],
        mean_predictions["detected_age"],
        label="Mean Prediction"
    )

    # ideal line
    min_age = mean_predictions["target_age_round"].min()
    max_age = mean_predictions["target_age_round"].max()

    plt.plot(
        [min_age, max_age],
        [min_age, max_age],
        "--",
        label="Perfect Prediction"
    )

    plt.xlabel("Target Age")
    plt.ylabel("Mean Detected Age")
    plt.title("Target Age vs Mean Detected Age")
    plt.legend()
    plt.grid(True)

    mean_plot_path = os.path.join(
        output_dir,
        "target_vs_mean_detected_age.png"
    )

    plt.savefig(mean_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {mean_plot_path}")

    # --------------------------------------------------
    # Detected age distribution
    # --------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.hist(
        all_pred_years,
        bins=50,
    )

    plt.xlabel("Detected Age")
    plt.ylabel("Count")
    plt.title("Detected Age Distribution")
    plt.grid(True)

    dist_plot_path = os.path.join(
        output_dir,
        "detected_age_distribution.png"
    )

    plt.savefig(dist_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {dist_plot_path}")

    report_path = write_evaluation_markdown(
        Path(output_dir) / "evaluation_report.md",
        model_path,
        csv_path,
        GRID_SIZE,
        {
            "mae": mae,
            "rmse": rmse,
            "medae": medae,
            "bias": bias,
            "std_err": std_err,
            "max_err": max_err,
            "samples": len(errors),
        },
        summary_rows,
    )
    print(f"Saved: {report_path}")

def singlepred(filepath, modelpath):
    model, preprocessing = load_model(modelpath)
    if preprocessing["face_crop_margin"] is not None:
        raise ValueError(
            "singlepred cannot reproduce face cropping without face metadata; "
            "evaluate through a CSV containing the precomputed face data."
        )
    pred_img = Image.open(filepath).convert('RGB')
    pred_img = get_evaluation_transforms()(pred_img).unsqueeze(0).to(DEVICE)
    batch_transforms = get_batch_evaluation_transforms()
    if batch_transforms is not None:
        pred_img = batch_transforms(pred_img)

    with torch.no_grad():
        pred = model(pred_img)
    print(pred)
    print(pred.shape)
    print(pred.item())
    predicted_age = pred.item() * AGE_RANGE + MIN_AGE
    print(f"Predicted Age: {round(predicted_age)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Evaluate an age-regression model from a labeled image CSV."
    )
    parser.add_argument(
        "-g", "--grid_size",
        type=validate_grid_size,
        default=GRID_SIZE,
        help="Grid size (e.g., 4 creates a 4x4 grid). Must be a power of 2 <= 128, > 0"
    )
    parser.add_argument(
        "--test_csv",
        type=Path,
        default=Path("test_all.csv"),
        help="CSV file for the evaluation dataset.",
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=Path(
            "best_models/enb0_train_cn18_g1_face.pth"
        ),
        help="Model checkpoint to evaluate.",
    )
    parser.add_argument(
        "--model_name",
        default=None,
        help="Override the model architecture stored in the checkpoint.",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Override checkpoint preprocessing to use YuNet face cropping.",
    )
    args = parser.parse_args()
    GRID_SIZE = args.grid_size
    csv_path = _resolve_input_path(args.test_csv, CSV_BASE_DIR)
    model_path = _resolve_input_path(args.model_path, MODEL_BASE_DIR)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    checkpoint_title = model_path.stem
    test_name = csv_path.stem
    output_dir = PROJECT_ROOT / (
        f"eval_outputs_{checkpoint_title}_{test_name}_g{GRID_SIZE}"
    )
    eval(
        csv_path,
        model_path,
        age_thresholds=(13, 15, 18, 21),
        output_dir=output_dir,
        face_crop=args.face_crop,
        model_name=args.model_name,
    )
