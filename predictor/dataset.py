import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

if __package__:
    from .face_crop import (
        FACE_DATA_CSV_FIELDS,
        FACIAL_FEATURES,
        feature_boxes_to_pixel_mask,
        parse_face_data_csv_row,
    )
else:
    from face_crop import (
        FACE_DATA_CSV_FIELDS,
        FACIAL_FEATURES,
        feature_boxes_to_pixel_mask,
        parse_face_data_csv_row,
    )

class AgeDataset(Dataset):
    def __init__(
        self,
        csv,
        transform=None,
        excluded_features=(),
        image_size=128,
        collect_feature_stats=False,
    ):
        self.csv_path = Path(csv).expanduser().resolve()
        self.df = pd.read_csv(csv)
        self.transform = transform
        self.excluded_features = tuple(dict.fromkeys(excluded_features))
        unknown_features = set(self.excluded_features) - set(FACIAL_FEATURES)
        if unknown_features:
            raise ValueError(
                f"Unknown facial feature(s): {', '.join(sorted(unknown_features))}."
            )
        self.image_size = image_size
        self.feature_boxes = {}
        self.face_detection_data = None
        has_face_data = set(FACE_DATA_CSV_FIELDS).issubset(self.df.columns)
        needs_face_data = bool(self.excluded_features or collect_feature_stats)
        if needs_face_data and not has_face_data:
            raise ValueError(
                f"{self.csv_path} is missing precomputed face data columns: "
                f"{', '.join(FACE_DATA_CSV_FIELDS)}. Rebuild it with "
                "predictor/binary_csv_builder.py."
            )
        if has_face_data:
            face_data = {}
            for row_number, row in enumerate(
                self.df.to_dict(orient="records"),
                start=2,
            ):
                image_path = Path(os.path.normpath(row["file_path"]))
                image_path = image_path.expanduser().resolve()
                face_data[str(image_path)] = parse_face_data_csv_row(
                    row,
                    self.csv_path,
                    row_number,
                )
            self.face_detection_data = face_data
            self.feature_boxes = {
                key: record["feature_boxes"]
                for key, record in face_data.items()
                if record["status"] == "detected"
            }
            initial_count = len(self.df)
            self.df = self.df[
                self.df["file_path"].map(
                    lambda path: str(
                        Path(os.path.normpath(path))
                        .expanduser()
                        .resolve()
                    )
                    in self.feature_boxes
                )
            ].reset_index(drop=True)
            skipped_count = initial_count - len(self.df)
            if skipped_count:
                print(
                    f"Skipped {skipped_count} evaluation image(s) "
                    "without a detected face."
                )
            if self.df.empty:
                raise ValueError(
                    f"{self.csv_path} contains no images with detected faces."
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.normpath(self.df.iloc[idx]['file_path'])
        age = float(self.df.iloc[idx]['age'])

        age = (age - 5) / (70 - 5)

        with Image.open(img_path) as image_file:
            image = image_file.convert('RGB')
            source_size = image.size

        if self.transform:
            image = self.transform(image)

        age_tensor = torch.tensor(age, dtype=torch.float32)
        if self.excluded_features:
            image_path = Path(img_path).expanduser().resolve()
            protected_pixels = feature_boxes_to_pixel_mask(
                self.feature_boxes.get(str(image_path), {}),
                self.excluded_features,
                source_size=source_size,
                image_size=self.image_size,
                stretch_face=self.face_detection_data[
                    str(image_path)
                ]["stretch_face"],
            )
            return (
                image,
                age_tensor,
                img_path,
                torch.from_numpy(protected_pixels),
            )

        return image, age_tensor, img_path
