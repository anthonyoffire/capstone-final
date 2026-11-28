"""YuNet face geometry caching and preprocessing for training datasets."""

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YUNET_MODEL = PROJECT_ROOT.parent / "face_detection_yunet_2023mar.onnx"
FACE_SCORE_THRESHOLD = 0.85
STRETCHED_FACE_SIZE = 320
FACIAL_LANDMARKS = (
    ("right_eye", 4),
    ("left_eye", 6),
    ("nose_tip", 8),
    ("right_mouth_corner", 10),
    ("left_mouth_corner", 12),
)
FACIAL_FEATURES = (
    "right_eye",
    "left_eye",
    "nose",
    "mouth",
    "forehead",
    "cheek",
)
FACIAL_FEATURE_CODES = {
    "re": "right_eye",
    "n": "nose",
    "m": "mouth",
    "f": "forehead",
    "c": "cheek",
}
FACIAL_FEATURE_CHOICES = (*FACIAL_FEATURES, *FACIAL_FEATURE_CODES)
FACE_DATA_CSV_FIELDS = (
    "face_status",
    "face_bbox",
    "face_feature_boxes",
    "face_detection_stretch",
)
FEATURE_CROP_RADIUS = 32
CACHE_VERSION = 5


def normalize_facial_features(features: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(
        dict.fromkeys(FACIAL_FEATURE_CODES.get(feature, feature) for feature in features)
    )
    unknown_features = set(normalized) - set(FACIAL_FEATURES)
    if unknown_features:
        raise ValueError(
            f"Unknown facial feature(s): {', '.join(sorted(unknown_features))}."
        )
    return normalized


def print_feature_detection_summary(
    split_name: str,
    face_data: Mapping[str, dict] | None,
) -> None:
    if face_data is None:
        raise ValueError(
            f"Face detection data was not collected for the {split_name} split."
        )
    missing_counts = {
        feature: sum(
            record.get("status") != "detected"
            or (record.get("feature_boxes") or {}).get(feature) is None
            for record in face_data.values()
        )
        for feature in FACIAL_FEATURES
    }
    no_face_count = sum(
        record.get("status") == "no_face"
        for record in face_data.values()
    )
    missing_summary = ", ".join(
        f"{feature}={count}" for feature, count in missing_counts.items()
    )
    print(
        f"{split_name} face/feature detection: {no_face_count} images had no "
        f"face; missing feature boxes (including no-face images): "
        f"{missing_summary}."
    )


def parse_face_data_csv_row(
    row: Mapping[str, str],
    csv_path: Path,
    row_number: int,
) -> dict:
    def decode_json(field: str):
        value = row[field]
        if value is None or (
            isinstance(value, float) and math.isnan(value)
        ):
            return None
        try:
            if not isinstance(value, (str, bytes, bytearray)):
                raise TypeError
            return json.loads(value)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError(
                f"{csv_path}:{row_number} has invalid {field} JSON."
            ) from error

    status = row["face_status"].strip()
    if status == "no_face":
        if decode_json("face_bbox") is not None or decode_json(
            "face_feature_boxes"
        ) is not None:
            raise ValueError(
                f"{csv_path}:{row_number} has geometry for a no-face image."
            )
        bbox = None
        feature_boxes = None
    elif status == "detected":
        bbox = decode_json("face_bbox")
        feature_boxes = decode_json("face_feature_boxes")
        if not _is_csv_box(bbox):
            raise ValueError(
                f"{csv_path}:{row_number} has an invalid face_bbox."
            )
        if not isinstance(feature_boxes, dict) or set(feature_boxes) != set(
            FACIAL_FEATURES
        ):
            raise ValueError(
                f"{csv_path}:{row_number} has invalid face_feature_boxes."
            )
        if any(
            box is not None and not _is_csv_box(box)
            for box in feature_boxes.values()
        ):
            raise ValueError(
                f"{csv_path}:{row_number} has an invalid feature box."
            )
    else:
        raise ValueError(
            f"{csv_path}:{row_number} has invalid face_status {status!r}."
        )

    stretch_value = row["face_detection_stretch"]
    if isinstance(stretch_value, bool):
        stretch_face = stretch_value
    elif isinstance(stretch_value, str) and stretch_value.strip().lower() in {
        "true",
        "false",
    }:
        stretch_face = stretch_value.strip().lower() == "true"
    else:
        raise ValueError(
            f"{csv_path}:{row_number} has invalid face_detection_stretch."
        )

    return {
        "status": status,
        "bbox": bbox,
        "feature_boxes": feature_boxes,
        "stretch_face": stretch_face,
    }


def _is_csv_box(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(
            isinstance(coordinate, (int, float))
            and math.isfinite(coordinate)
            for coordinate in value
        )
    )


def _adjust_feature_coordinates(
    y_start: int,
    y_end: int,
    x_start: int,
    x_end: int,
) -> tuple[int, int, int, int]:
    size = STRETCHED_FACE_SIZE
    if y_start < 0:
        shift = abs(y_start)
        y_start += shift
        y_end += shift
    if y_end > size:
        shift = y_end - size
        y_start -= shift
        y_end -= shift
    if x_start < 0:
        shift = abs(x_start)
        x_start += shift
        x_end += shift
    if x_end > size:
        shift = x_end - size
        x_start -= shift
        x_end -= shift
    return y_start, y_end, x_start, x_end


def _feature_boxes(
    face,
    detection_width: int,
    detection_height: int,
) -> dict[str, list[int] | None]:
    scale_x = STRETCHED_FACE_SIZE / detection_width
    scale_y = STRETCHED_FACE_SIZE / detection_height

    x1 = int(face[0] * scale_x)
    y1 = int(face[1] * scale_y)
    width = int(face[2] * scale_x)
    height = int(face[3] * scale_y)
    if width <= 0 or height <= 0:
        return dict.fromkeys(FACIAL_FEATURES)

    def point(index: int) -> tuple[int, int] | None:
        x_value = float(face[index]) * scale_x
        y_value = float(face[index + 1]) * scale_y
        if (
            not math.isfinite(x_value)
            or not math.isfinite(y_value)
            or not x1 <= x_value <= x1 + width
            or not y1 <= y_value <= y1 + height
        ):
            return None
        return int(x_value), int(y_value)

    right_eye = point(4)
    left_eye = point(6)
    nose_tip = point(8)
    right_mouth = point(10)
    left_mouth = point(12)

    def box(
        center_x: int,
        center_y: int,
        half_width: int = FEATURE_CROP_RADIUS,
        half_height: int = FEATURE_CROP_RADIUS,
    ) -> list[int]:
        y_start, y_end, x_start, x_end = _adjust_feature_coordinates(
            center_y - half_height,
            center_y + half_height,
            center_x - half_width,
            center_x + half_width,
        )
        return [x_start, y_start, x_end, y_end]

    mouth_center = None
    cheek_center = None
    if right_mouth is not None and left_mouth is not None:
        mouth_center = (
            int((right_mouth[0] + left_mouth[0]) / 2),
            int((right_mouth[1] + left_mouth[1]) / 2),
        )
        right_face_edge = x1 + width
        cheek_center_x = (
            int((right_mouth[0] + x1) / 2)
            if right_mouth[0] - x1 > right_face_edge - left_mouth[0]
            else int((right_face_edge + left_mouth[0]) / 2)
        )
        cheek_center = (
            cheek_center_x,
            int((right_mouth[1] + left_mouth[1]) / 2),
        )

    forehead_center = None
    if right_eye is not None and left_eye is not None:
        forehead_center = (
            int(
                (
                    right_eye[0]
                    - width / 10
                    + left_eye[0]
                    + width / 10
                )
                / 2
            ),
            int(
                (
                    y1
                    - height / 50
                    + right_eye[1]
                    - height / 20
                )
                / 2
            ),
        )

    return {
        "right_eye": box(*right_eye) if right_eye is not None else None,
        "left_eye": box(*left_eye) if left_eye is not None else None,
        "nose": box(*nose_tip) if nose_tip is not None else None,
        "mouth": (
            box(*mouth_center, half_width=int(FEATURE_CROP_RADIUS * 1.25))
            if mouth_center is not None
            else None
        ),
        "forehead": (
            box(
                *forehead_center,
                half_width=int(FEATURE_CROP_RADIUS * 1.25),
            )
            if forehead_center is not None
            else None
        ),
        "cheek": box(*cheek_center) if cheek_center is not None else None,
    }


def face_crop_bounds(
    image_size: tuple[int, int],
    face_box: tuple[float, float, float, float],
    margin: float,
) -> tuple[int, int, int, int]:
    if not 0.0 <= margin <= 0.5:
        raise ValueError("Face margin must be between 0 and 0.5.")
    image_width, image_height = image_size
    x, y, width, height = face_box
    if width <= 0 or height <= 0:
        raise ValueError("Invalid YuNet face box.")
    left = max(0, math.floor(x - width * margin))
    top = max(0, math.floor(y - height * margin))
    right = min(image_width, math.ceil(x + width * (1 + margin)))
    bottom = min(image_height, math.ceil(y + height * (1 + margin)))
    if right <= left or bottom <= top:
        raise ValueError("YuNet face box is outside the image.")
    return left, top, right, bottom


def feature_boxes_to_pixel_mask(
    feature_boxes: Mapping[str, list[int] | None],
    selected_features: Iterable[str],
    source_size: tuple[int, int],
    image_size: int,
    face_box: tuple[float, float, float, float] | None = None,
    face_margin: float | None = None,
    stretch_face: bool = False,
) -> np.ndarray:
    if image_size <= 0:
        raise ValueError("Image size must be positive.")
    selected_features = tuple(dict.fromkeys(selected_features))
    unknown_features = set(selected_features) - set(FACIAL_FEATURES)
    if unknown_features:
        raise ValueError(
            f"Unknown facial feature(s): {', '.join(sorted(unknown_features))}."
        )

    image_width, image_height = source_size
    crop_bounds = None
    protected_pixels = np.zeros((1, image_size, image_size), dtype=np.bool_)
    for feature in selected_features:
        box_coordinates = feature_boxes.get(feature)
        if box_coordinates is None:
            continue
        if len(box_coordinates) != 4:
            raise ValueError(
                f"Invalid cached box for facial feature {feature!r}."
            )
        x0, y0, x1, y1 = box_coordinates

        if (
            crop_bounds is None
            and not stretch_face
            and face_margin is not None
        ):
            if face_box is None:
                raise ValueError("A face box is required when mapping through a face crop.")
            crop_bounds = face_crop_bounds(source_size, face_box, face_margin)

        if crop_bounds is None:
            x0 = x0 * image_size / STRETCHED_FACE_SIZE
            x1 = x1 * image_size / STRETCHED_FACE_SIZE
            y0 = y0 * image_size / STRETCHED_FACE_SIZE
            y1 = y1 * image_size / STRETCHED_FACE_SIZE
        else:
            left, top, right, bottom = crop_bounds
            crop_width = right - left
            crop_height = bottom - top
            x0 = (x0 * image_width / STRETCHED_FACE_SIZE - left) * image_size / crop_width
            x1 = (x1 * image_width / STRETCHED_FACE_SIZE - left) * image_size / crop_width
            y0 = (y0 * image_height / STRETCHED_FACE_SIZE - top) * image_size / crop_height
            y1 = (y1 * image_height / STRETCHED_FACE_SIZE - top) * image_size / crop_height

        x0 = max(0, min(image_size, math.floor(x0)))
        y0 = max(0, min(image_size, math.floor(y0)))
        x1 = max(0, min(image_size, math.ceil(x1)))
        y1 = max(0, min(image_size, math.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            continue
        protected_pixels[0, y0:y1, x0:x1] = True
    return protected_pixels


def load_or_create_face_data(
    image_paths: Iterable[Path],
    cache_path: Path,
    stretch_face: bool = False,
    allow_no_face: bool = False,
) -> dict[str, dict]:
    model_path = DEFAULT_YUNET_MODEL.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"YuNet model not found: {model_path}")

    image_paths = list(dict.fromkeys(path.expanduser().resolve() for path in image_paths))
    if not image_paths:
        raise ValueError("Cannot prepare face boxes for an empty image list.")

    model_stat = model_path.stat()
    metadata = {
        "version": CACHE_VERSION,
        "model_path": str(model_path),
        "model_size": model_stat.st_size,
        "model_mtime_ns": model_stat.st_mtime_ns,
        "score_threshold": FACE_SCORE_THRESHOLD,
        "stretch_face": stretch_face,
    }

    cached_images: dict[str, dict] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid face-box cache: {cache_path}") from error
        if not isinstance(cache, dict):
            raise ValueError(f"Invalid face-box cache: {cache_path}")
        if all(cache.get(key) == value for key, value in metadata.items()):
            images = cache.get("images")
            if not isinstance(images, dict):
                raise ValueError(f"Invalid face-box cache entries: {cache_path}")
            cached_images = images

    records: dict[str, dict] = {}
    pending: list[tuple[Path, str, int, int]] = []
    for image_path in image_paths:
        key = str(image_path)
        stat = image_path.stat()
        record = cached_images.get(key)
        if (
            isinstance(record, dict)
            and record.get("size") == stat.st_size
            and record.get("mtime_ns") == stat.st_mtime_ns
            and record.get("status") in {"detected", "no_face", "unreadable"}
            and (
                record["status"] != "detected"
                or (
                    isinstance(record.get("bbox"), list)
                    and len(record["bbox"]) == 4
                    and isinstance(record.get("landmarks"), dict)
                    and all(
                        isinstance(record["landmarks"].get(name), list)
                        and len(record["landmarks"][name]) == 2
                        for name, _ in FACIAL_LANDMARKS
                    )
                    and isinstance(record.get("feature_boxes"), dict)
                    and all(
                        record["feature_boxes"].get(name) is None
                        or (
                            isinstance(record["feature_boxes"].get(name), list)
                            and len(record["feature_boxes"][name]) == 4
                        )
                        for name in FACIAL_FEATURES
                    )
                )
            )
        ):
            records[key] = record
            continue
        pending.append((image_path, key, stat.st_size, stat.st_mtime_ns))

    if pending:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for YuNet face detection.") from error
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV build does not provide FaceDetectorYN.")

        detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (STRETCHED_FACE_SIZE, STRETCHED_FACE_SIZE),
            FACE_SCORE_THRESHOLD,
            0.3,
            5000,
        )
        with tqdm(total=len(pending), desc="YuNet face boxes", unit="img") as pbar:
            for image_path, key, size, mtime_ns in pending:
                image = cv2.imread(str(image_path))
                if image is None:
                    records[key] = {
                        "size": size,
                        "mtime_ns": mtime_ns,
                        "status": "unreadable",
                        "bbox": None,
                        "landmarks": None,
                        "feature_boxes": None,
                        "face_count": 0,
                    }
                else:
                    original_height, original_width = image.shape[:2]
                    detection_image = image
                    if stretch_face:
                        detection_image = cv2.resize(
                            image,
                            (STRETCHED_FACE_SIZE, STRETCHED_FACE_SIZE),
                        )
                    detection_height, detection_width = detection_image.shape[:2]
                    detector.setInputSize((detection_width, detection_height))
                    _, faces = detector.detect(detection_image)
                    if faces is None or len(faces) == 0:
                        records[key] = {
                            "size": size,
                            "mtime_ns": mtime_ns,
                            "status": "no_face",
                            "bbox": None,
                            "landmarks": None,
                            "feature_boxes": None,
                            "face_count": 0,
                        }
                    else:
                        face = (
                            faces[0]
                            if stretch_face
                            else max(
                                faces,
                                key=lambda item: float(item[2] * item[3]),
                            )
                        )
                        scale_x = original_width / detection_width
                        scale_y = original_height / detection_height
                        landmarks = {
                            name: [
                                float(face[index]) * scale_x,
                                float(face[index + 1]) * scale_y,
                            ]
                            for name, index in FACIAL_LANDMARKS
                        }
                        records[key] = {
                            "size": size,
                            "mtime_ns": mtime_ns,
                            "status": "detected",
                            "bbox": [
                                float(face[0]) * scale_x,
                                float(face[1]) * scale_y,
                                float(face[2]) * scale_x,
                                float(face[3]) * scale_y,
                            ],
                            "landmarks": landmarks,
                            "feature_boxes": _feature_boxes(
                                face,
                                detection_width,
                                detection_height,
                            ),
                            "score": float(face[14]),
                            "face_count": len(faces),
                        }
                pbar.update(1)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(cache_path.name + ".tmp")
    cache_data = {**metadata, "images": records}
    temporary_path.write_text(
        json.dumps(cache_data, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)

    multiple_faces = sum(
        record.get("face_count", 0) > 1 for record in records.values()
    )
    failures = [
        (path, records[str(path)]["status"])
        for path in image_paths
        if records[str(path)]["status"] != "detected"
    ]
    cached_count = len(image_paths) - len(pending)
    detected_count = sum(
        records[key]["status"] == "detected"
        for _, key, _, _ in pending
    )
    print(
        f"YuNet face data: {cached_count} cached, {detected_count} detected; "
        f"{multiple_faces} images had multiple faces."
    )
    unreadable = [
        (path, status) for path, status in failures if status == "unreadable"
    ]
    missing_faces = [
        (path, status) for path, status in failures if status == "no_face"
    ]
    if unreadable or (missing_faces and not allow_no_face):
        failures_to_report = unreadable + (
            [] if allow_no_face else missing_faces
        )
        examples = "; ".join(
            f"{path} ({status})" for path, status in failures_to_report[:5]
        )
        raise ValueError(
            f"YuNet could not provide a face box for "
            f"{len(failures_to_report)} image(s): "
            f"{examples}"
        )

    if allow_no_face and missing_faces:
        return records

    return {
        key: record
        for key, record in records.items()
        if record["status"] == "detected"
    }


def load_or_create_face_boxes(
    image_paths: Iterable[Path],
    cache_path: Path,
    stretch_face: bool = False,
) -> dict[str, tuple[float, float, float, float]]:
    face_data = load_or_create_face_data(
        image_paths,
        cache_path,
        stretch_face=stretch_face,
    )
    return {
        key: tuple(record["bbox"])
        for key, record in face_data.items()
    }


class FaceCropTransform:
    def __init__(
        self,
        face_boxes: Mapping[str, tuple[float, float, float, float]],
        margin: float,
        stretch_face: bool = False,
    ):
        if not 0.0 <= margin <= 0.5:
            raise ValueError("Face margin must be between 0 and 0.5.")
        self.face_boxes = face_boxes
        self.margin = margin
        self.stretch_face = stretch_face

    def __call__(self, image: Image.Image, image_path: Path) -> Image.Image:
        if self.stretch_face:
            return image.resize(
                (STRETCHED_FACE_SIZE, STRETCHED_FACE_SIZE),
                Image.Resampling.BILINEAR,
            )

        key = str(image_path.expanduser().resolve())
        face_box = self.face_boxes.get(key)
        if face_box is None:
            return image
        try:
            crop_bounds = face_crop_bounds(image.size, face_box, self.margin)
        except ValueError as error:
            raise ValueError(f"Invalid YuNet face box for {key}.") from error
        return image.crop(crop_bounds)
