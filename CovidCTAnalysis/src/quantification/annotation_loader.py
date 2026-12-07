# ===================================================================================
# File: CovidCTAnalysis/src/quantification/annotation_loader.py
# Description: Convert MIDRC-RICORD-1A expert polygon annotations into
# spatially aligned 3D ground-truth segmentation masks.
# ===================================================================================

import argparse
import json
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.path import Path as PolygonPath

INFECTIOUS_OPACITY_LABEL = "L_neeyDn"


def load_annotated_ct(series_directory):
    """Load CT volume and construct a DICOM UID-to-slice mapping."""

    directory = str(series_directory)

    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(directory)

    if not series_ids or len(series_ids) != 1:
        raise ValueError("Expected exactly one DICOM series.")

    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(directory, series_ids[0])

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)

    # Enable access to individual DICOM slice metadata.
    reader.MetaDataDictionaryArrayUpdateOn()

    ct = reader.Execute()

    if ct.GetDimension() != 3:
        raise ValueError("Expected a 3D CT volume.")

    if ct.GetSize()[2] != len(files):
        raise ValueError("DICOM file count does not match CT slice count.")

    study_uid = reader.GetMetaData(0, "0020|000d").strip()

    series_uid = reader.GetMetaData(0, "0020|000e").strip()

    # Map SOP Instance UIDs to the actual volume slice order.
    sop_to_slice = {}

    for z in range(len(files)):
        sop_uid = reader.GetMetaData(z, "0008|0018").strip()

        if sop_uid in sop_to_slice:
            raise ValueError(f"Duplicate SOP Instance UID: {sop_uid}")

        sop_to_slice[sop_uid] = z

    return ct, study_uid, series_uid, sop_to_slice


def load_annotation_records(json_path, study_uid, series_uid):
    """Extract annotation records belonging to the selected CT."""

    with open(json_path, "r", encoding="utf-8-sig") as file:
        annotation_json = json.load(file)

    records = []

    for dataset in annotation_json["datasets"]:
        for record in dataset["annotations"]:

            if (
                record.get("StudyInstanceUID") == study_uid
                and record.get("SeriesInstanceUID") == series_uid
            ):
                records.append(record)

    if not records:
        raise ValueError("No annotations found for the selected CT series.")

    return records


def rasterize_polygon(vertices, height, width):
    """Convert a polygon into a 2D binary mask."""

    vertices = np.asarray(vertices, dtype=np.float64)

    if (
        vertices.ndim != 2
        or vertices.shape[1] != 2
        or len(vertices) < 3
        or not np.all(np.isfinite(vertices))
    ):
        raise ValueError("Invalid polygon vertices.")

    # Restrict calculations to the polygon bounding box.
    xmin = max(0, int(np.floor(vertices[:, 0].min())))
    xmax = min(width - 1, int(np.ceil(vertices[:, 0].max())))

    ymin = max(0, int(np.floor(vertices[:, 1].min())))
    ymax = min(height - 1, int(np.ceil(vertices[:, 1].max())))

    mask = np.zeros((height, width), dtype=np.uint8)

    if xmin > xmax or ymin > ymax:
        return mask

    # JSON vertices are assumed to use (x, y) coordinates.
    # NumPy images use (row, column), corresponding to (y, x).
    xx, yy = np.meshgrid(np.arange(xmin, xmax + 1), np.arange(ymin, ymax + 1))

    points = np.column_stack([xx.ravel(), yy.ravel()])

    # Explicitly close the polygon.
    closed_vertices = np.vstack([vertices, vertices[0]])

    polygon = PolygonPath(closed_vertices)

    inside = polygon.contains_points(points)

    mask[ymin : ymax + 1, xmin : xmax + 1] = inside.reshape(xx.shape).astype(np.uint8)

    return mask


def array_to_image(array, reference):
    """Convert a NumPy mask into a spatially aligned SITK image."""

    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)

    return image


def build_ground_truth(ct, records, sop_to_slice, label_id=INFECTIOUS_OPACITY_LABEL):
    """Rasterize selected annotations into a 3D binary volume."""

    width, height, depth = ct.GetSize()

    ground_truth = np.zeros((depth, height, width), dtype=np.uint8)

    coverage = np.zeros_like(ground_truth)

    annotated_slices = set()
    any_annotation_slices = set()

    matched_records = 0
    unmatched_records = []
    unsupported_records = []

    target_records = [record for record in records if record.get("labelId") == label_id]

    if not target_records:
        raise ValueError("No target-label annotations found for this series.")

    for record in records:

        sop_uid = record.get("SOPInstanceUID")

        if sop_uid in sop_to_slice:
            any_annotation_slices.add(sop_to_slice[sop_uid])

    for record in target_records:

        sop_uid = record.get("SOPInstanceUID")

        if sop_uid not in sop_to_slice:
            unmatched_records.append(record.get("id"))
            continue

        z = sop_to_slice[sop_uid]

        if record.get("width") != width or record.get("height") != height:
            raise ValueError(f"Annotation dimensions mismatch: " f"{record.get('id')}")

        data = record.get("data") or {}
        vertices = data.get("vertices")

        # Nested annotations may require additional interpretation.
        if vertices is None or record.get("parentId") is not None:
            unsupported_records.append(record.get("id"))
            continue

        polygon_mask = rasterize_polygon(vertices, height, width)

        if not np.any(polygon_mask):
            unsupported_records.append(record.get("id"))
            continue

        # Union multiple annotations on the same slice.
        ground_truth[z] |= polygon_mask

        annotated_slices.add(z)
        matched_records += 1

    if unmatched_records or unsupported_records:
        raise ValueError(
            "Cannot construct a complete target mask. "
            f"Unmatched records: {unmatched_records}; "
            f"Unsupported records: {unsupported_records}"
        )

    if not annotated_slices:
        raise ValueError("No infectious opacity polygons were rasterized.")

    # Conservative evaluation domain:
    # include only slices with target-label annotations.
    for z in annotated_slices:
        coverage[z, :, :] = 1

    voxel_count = int(np.count_nonzero(ground_truth))

    voxel_volume = float(np.prod(ct.GetSpacing()))

    statistics = {
        "label_id": label_id,
        "total_series_annotations": len(records),
        "target_annotations": len(target_records),
        "matched_target_annotations": matched_records,
        "unmatched_target_annotations": unmatched_records,
        "unsupported_target_annotations": unsupported_records,
        "total_ct_slices": depth,
        "slices_with_any_annotation": len(any_annotation_slices),
        "slices_with_target_annotation": len(annotated_slices),
        "target_slice_indices": sorted(annotated_slices),
        "any_annotation_slice_indices": sorted(any_annotation_slices),
        "target_slice_coverage_percent": (100.0 * len(annotated_slices) / depth),
        "ground_truth_voxels": voxel_count,
        "voxel_volume_mm3": voxel_volume,
        "ground_truth_volume_ml": (voxel_count * voxel_volume / 1000.0),
        "evaluation_domain": "target_annotated_slices_only",
    }

    return (array_to_image(ground_truth, ct), array_to_image(coverage, ct), statistics)


def save_annotation_comparison(ct, ground_truth, annotated_slices, output_path):
    """Display expert annotations across representative axial slices."""

    ct_array = sitk.GetArrayViewFromImage(ct)
    mask_array = sitk.GetArrayViewFromImage(ground_truth)

    # Select up to five annotated slices across the volume.
    positions = np.linspace(
        0, len(annotated_slices) - 1, min(5, len(annotated_slices)), dtype=int
    )

    selected_slices = [annotated_slices[i] for i in positions]

    fig, axes = plt.subplots(
        len(selected_slices), 3, figsize=(12, 4 * len(selected_slices)), squeeze=False
    )

    sx, sy, _ = ct.GetSpacing()

    for row, z in enumerate(selected_slices):

        original = ct_array[z]
        mask = mask_array[z]

        axes[row, 0].imshow(original, cmap="gray", vmin=-1000, vmax=400, aspect=sy / sx)

        axes[row, 0].set_title(f"Original CT - Slice {z}")

        axes[row, 1].imshow(mask, cmap="gray", vmin=0, vmax=1, aspect=sy / sx)

        axes[row, 1].set_title("Expert binary mask")

        axes[row, 2].imshow(original, cmap="gray", vmin=-1000, vmax=400, aspect=sy / sx)

        axes[row, 2].imshow(
            np.ma.masked_where(mask == 0, mask),
            cmap="autumn_r",
            vmin=0,
            vmax=1,
            alpha=0.45,
            aspect=sy / sx,
        )

        axes[row, 2].set_title("Expert annotation overlay")

        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()

    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="MIDRC-RICORD expert annotation loader"
    )

    parser.add_argument("ct_series")
    parser.add_argument("annotation_json")

    parser.add_argument("--label-id", default=INFECTIOUS_OPACITY_LABEL)

    parser.add_argument("--out", default="results/quantification/Q2_ground_truth")

    args = parser.parse_args()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    ct, study_uid, series_uid, sop_to_slice = load_annotated_ct(args.ct_series)

    records = load_annotation_records(args.annotation_json, study_uid, series_uid)

    ground_truth, coverage, statistics = build_ground_truth(
        ct, records, sop_to_slice, args.label_id
    )

    metrics = {
        "configuration": vars(args),
        "study_uid": study_uid,
        "series_uid": series_uid,
        "image_size": list(ct.GetSize()),
        "image_spacing_mm": list(ct.GetSpacing()),
        "statistics": statistics,
    }

    sitk.WriteImage(ground_truth, str(output / "ground_truth_mask.nii.gz"))

    sitk.WriteImage(coverage, str(output / "evaluation_coverage_mask.nii.gz"))

    save_annotation_comparison(
        ct,
        ground_truth,
        statistics["target_slice_indices"],
        output / "annotation_comparison.png",
    )

    with open(output / "annotation_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("Expert annotation conversion completed.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
