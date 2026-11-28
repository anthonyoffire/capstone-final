import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

if __package__:
    from .face_crop import (
        FACE_DATA_CSV_FIELDS,
        FACIAL_FEATURES,
        STRETCHED_FACE_SIZE,
        FaceCropTransform,
        feature_boxes_to_pixel_mask,
        parse_face_data_csv_row,
    )
else:
    from face_crop import (
        FACE_DATA_CSV_FIELDS,
        FACIAL_FEATURES,
        STRETCHED_FACE_SIZE,
        FaceCropTransform,
        feature_boxes_to_pixel_mask,
        parse_face_data_csv_row,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BinaryAgeDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        transform=None,
        face_crop_margin: float | None = None,
        stretch_face: bool = False,
        excluded_features: tuple[str, ...] = (),
        image_size: int = 128,
        collect_feature_stats: bool = False,
    ):
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.transform = transform
        if face_crop_margin is not None and not 0.0 <= face_crop_margin <= 0.5:
            raise ValueError("Face margin must be between 0 and 0.5.")
        self.excluded_features = tuple(dict.fromkeys(excluded_features))
        unknown_features = set(self.excluded_features) - set(FACIAL_FEATURES)
        if unknown_features:
            raise ValueError(
                f"Unknown facial feature(s): {', '.join(sorted(unknown_features))}."
            )
        self.stretch_face = stretch_face
        self.image_size = image_size
        self.samples: list[tuple[Path, int]] = []

        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            fieldnames = set(reader.fieldnames or ())
            required_fields = {"file_path", "binary_label"}
            missing_fields = required_fields - fieldnames
            if missing_fields:
                raise ValueError(
                    f"{self.csv_path} is missing required CSV columns: "
                    f"{', '.join(sorted(missing_fields))}."
                )
            has_face_data = set(FACE_DATA_CSV_FIELDS).issubset(fieldnames)
            needs_face_data = (
                face_crop_margin is not None
                or self.excluded_features
                or collect_feature_stats
            )
            if needs_face_data and not has_face_data:
                raise ValueError(
                    f"{self.csv_path} is missing precomputed face data columns: "
                    f"{', '.join(FACE_DATA_CSV_FIELDS)}. Rebuild it with "
                    "predictor/binary_csv_builder.py."
                )
            face_detection_data = {}

            for row_number, row in enumerate(reader, start=2):
                image_path_text = (row.get("file_path") or "").strip()
                label_text = (row.get("binary_label") or "").strip()
                if not image_path_text:
                    raise ValueError(
                        f"{self.csv_path}:{row_number} has an empty file_path."
                    )
                if label_text not in {"0", "1"}:
                    raise ValueError(
                        f"{self.csv_path}:{row_number} has invalid binary_label "
                        f"{label_text!r}; expected 0 or 1."
                    )

                image_path = Path(image_path_text).expanduser()
                if not image_path.is_absolute():
                    image_path = (PROJECT_ROOT / image_path).resolve()
                self.samples.append((image_path, int(label_text)))
                if has_face_data:
                    face_detection_data[str(image_path)] = parse_face_data_csv_row(
                        row,
                        self.csv_path,
                        row_number,
                    )

        if not self.samples:
            raise ValueError(f"{self.csv_path} contains no image rows.")

        self.face_cropper = None
        self.face_boxes = {}
        self.feature_boxes = {}
        self.face_detection_data = None
        self.face_crop_margin = face_crop_margin
        if has_face_data:
            self.face_detection_data = face_detection_data
            mismatched_stretch_rows = [
                image_path
                for image_path, _ in self.samples
                if face_detection_data[str(image_path)]["stretch_face"]
                != stretch_face
            ]
            if mismatched_stretch_rows:
                raise ValueError(
                    f"{self.csv_path} face data was generated with a different "
                    "stretch-face setting. Rebuild the CSV with the matching "
                    "--stretch-face option."
                )
            initial_count = len(self.samples)
            self.samples = [
                sample
                for sample in self.samples
                if face_detection_data[str(sample[0])]["status"] == "detected"
            ]
            skipped_count = initial_count - len(self.samples)
            if skipped_count:
                print(
                    f"Skipped {skipped_count} image(s) "
                    "without a detected face."
                )
            detected_face_data = {
                key: record
                for key, record in face_detection_data.items()
                if record["status"] == "detected"
            }
            self.face_boxes = {
                key: tuple(record["bbox"])
                for key, record in detected_face_data.items()
            }
            if face_crop_margin is not None:
                self.face_cropper = FaceCropTransform(
                    self.face_boxes,
                    face_crop_margin,
                    stretch_face=stretch_face,
                )
            if self.excluded_features:
                self.feature_boxes = {
                    key: record["feature_boxes"]
                    for key, record in detected_face_data.items()
                }
        if not self.samples:
            raise ValueError(
                f"{self.csv_path} contains no images with detected faces."
            )
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
            source_size = image.size
        if self.face_cropper is not None:
            image = self.face_cropper(image, image_path)
        elif self.stretch_face:
            image = image.resize(
                (STRETCHED_FACE_SIZE, STRETCHED_FACE_SIZE),
                Image.Resampling.BILINEAR,
            )
        if self.transform:
            image = self.transform(image)
        if self.excluded_features:
            key = str(image_path)
            protected_pixels = feature_boxes_to_pixel_mask(
                self.feature_boxes.get(key, {}),
                self.excluded_features,
                source_size=source_size,
                image_size=self.image_size,
                face_box=self.face_boxes.get(key),
                face_margin=self.face_crop_margin,
                stretch_face=self.stretch_face,
            )
            return image, label, torch.from_numpy(protected_pixels)
        return image, label
