"""Load and rasterize MD.ai freeform annotations on a SimpleITK CT grid."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import SimpleITK as sitk

UID_KEYS = ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")
INFECTIOUS_OPACITY_NAMES = {"infectious opacity"}
ATELECTASIS_NAMES = {"atelectasis"}


def load_annotations(annotation_path: str | Path) -> dict[str, Any]:
    """Load an MD.ai JSON export and validate its top-level structure."""

    path = Path(annotation_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig") as file:
        document = json.load(file)

    if not isinstance(document, dict):
        raise ValueError("Annotation JSON must contain an object at the top level.")
    if not isinstance(document.get("labelGroups"), list):
        raise ValueError("Annotation JSON is missing a labelGroups list.")
    if not isinstance(document.get("datasets"), list):
        raise ValueError("Annotation JSON is missing a datasets list.")
    return document


def label_lookup(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return label metadata indexed by MD.ai label ID."""

    return {
        label["id"]: label
        for group in document["labelGroups"]
        for label in group.get("labels", [])
        if isinstance(label, dict) and "id" in label
    }


def flatten_annotations(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten annotations from all datasets while retaining dataset context."""

    records = []
    for dataset in document["datasets"]:
        for annotation in dataset.get("annotations", []):
            if isinstance(annotation, dict):
                records.append(annotation)
    return records


def match_annotations(
    document: dict[str, Any], metadata: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Match annotations to ordered CT slices using all three DICOM UIDs."""

    slices = metadata.get("slices", [])
    slice_lookup = {
        tuple(slice_record.get(key) for key in UID_KEYS): slice_record["slice_index"]
        for slice_record in slices
    }
    labels = label_lookup(document)
    matched = []
    unmatched = 0
    size_mismatches = 0
    unsupported_modes = Counter()

    width, height, _ = metadata["size_xyz"]
    for annotation in flatten_annotations(document):
        key = tuple(annotation.get(key) for key in UID_KEYS)
        slice_index = slice_lookup.get(key)
        if slice_index is None:
            unmatched += 1
            continue

        label = labels.get(annotation.get("labelId"), {})
        mode = label.get("annotationMode")
        if mode != "freeform":
            unsupported_modes[mode] += 1
        if annotation.get("width") not in (None, width) or annotation.get(
            "height"
        ) not in (None, height):
            size_mismatches += 1

        matched.append(
            {
                "annotation": annotation,
                "label": label,
                "slice_index": slice_index,
                "mode": mode,
            }
        )

    summary = {
        "total_annotations": len(flatten_annotations(document)),
        "matched_annotations": len(matched),
        "unmatched_annotations": unmatched,
        "matched_slice_indices": sorted({item["slice_index"] for item in matched}),
        "annotation_size_mismatches": size_mismatches,
        "unsupported_modes": dict(unsupported_modes),
    }
    return matched, summary


def rasterize_annotation(
    vertices: list[list[float]], width: int, height: int
) -> np.ndarray:
    """Rasterize one freeform polygon as a boolean array indexed [row, column]."""

    if len(vertices) < 3:
        raise ValueError("A polygon requires at least three vertices.")
    points = []
    for point in vertices:
        if len(point) != 2 or not all(np.isfinite(point)):
            raise ValueError("Polygon vertices must be finite [x, y] pairs.")
        points.append((float(point[0]), float(point[1])))

    image = Image.new("1", (width, height), 0)
    ImageDraw.Draw(image).polygon(points, fill=1)
    return np.asarray(image, dtype=bool)


def build_annotation_masks(
    matched: list[dict[str, Any]], metadata: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Build one mask per label ID in NumPy [z, y, x] order."""

    width, height, depth = metadata["size_xyz"]
    masks = defaultdict(lambda: np.zeros((depth, height, width), dtype=bool))

    for item in matched:
        if item["mode"] != "freeform":
            continue
        data = item["annotation"].get("data") or {}
        vertices = data.get("vertices")
        if vertices is None:
            raise ValueError(
                f"Freeform annotation has no vertices: {item['annotation'].get('id')}"
            )
        masks[item["annotation"]["labelId"]][
            item["slice_index"]
        ] |= rasterize_annotation(vertices, width, height)
    return dict(masks)


def mask_to_image(mask: np.ndarray, reference: sitk.Image) -> sitk.Image:
    """Convert a [z, y, x] mask to a geometry-preserving SimpleITK image."""

    if tuple(mask.shape) != tuple(reversed(reference.GetSize())):
        raise ValueError("Mask array shape does not match the reference image.")
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(reference)
    return image


def build_named_masks(
    matched: list[dict[str, Any]], metadata: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Return exploratory unions by label name without merging duplicate IDs."""

    masks = build_annotation_masks(matched, metadata)
    named = {}
    for label_id, mask in masks.items():
        name = next(
            item["label"].get("name", "Unknown")
            for item in matched
            if item["annotation"].get("labelId") == label_id
        )
        named.setdefault(name, np.zeros_like(mask))
        named[name] |= mask
    return named
