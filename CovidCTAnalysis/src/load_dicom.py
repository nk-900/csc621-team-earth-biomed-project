
# File: CovidCTAnalysis/src/load_dicom.py
# Description: Load and verify 3D DICOM CT volumes,
#   export metadata, and identify matching expert annotations.
# Sources: simpleitk official documentation and github:
#   Dicom Series Reader
#   Dicom Series Read Modify Write
#   Fundamenal Concepts

import argparse
import json
from collections import Counter
from pathlib import Path

import SimpleITK as sitk
import numpy as np


def read_ct(series_directory, series_id=None):
    """Load a CT volume and retain its per-slice metadata."""

    series_directory = Path(series_directory)

    if not series_directory.is_dir():
        raise FileNotFoundError(series_directory)

    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(
        str(series_directory)
    )

    if not series_ids:
        raise ValueError("No DICOM series found.")

    if series_id is None:
        if len(series_ids) != 1:
            raise ValueError(
                f"Multiple series found: {series_ids}. "
                "Specify --series-id."
            )
        series_id = series_ids[0]

    if series_id not in series_ids:
        raise ValueError(f"Series not found: {series_id}")

    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        str(series_directory), series_id
    )

    reader = sitk.ImageSeriesReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()

    image = reader.Execute()

    if image.GetDimension() != 3:
        raise ValueError("Expected a 3D CT volume.")

    if image.GetSize()[2] != len(files):
        raise ValueError(
            "Expected one DICOM file per CT slice."
        )

    return image, reader, files


def load_ct(series_directory, series_id=None):
    """Preserve the original image-loading interface."""

    image, _, _ = read_ct(series_directory, series_id)
    return image


def get_tag(reader, index, tag):
    """Return a DICOM tag if it is present."""

    if reader.HasMetaDataKey(index, tag):
        return reader.GetMetaData(index, tag).strip()

    return None


def inspect_ct(image, reader, files):
    """Collect image geometry, intensity and UID information."""

    array = sitk.GetArrayViewFromImage(image)

    slices = []

    for z, filename in enumerate(files):
        position = get_tag(reader, z, "0020|0032")

        geometry_error = None

        if position is not None:
            dicom_position = np.array(
                [float(v) for v in position.split("\\")]
            )

            image_position = np.array(
                image.TransformIndexToPhysicalPoint((0, 0, z))
            )

            geometry_error = float(
                np.linalg.norm(dicom_position - image_position)
            )

        slices.append({
            "slice_index": z,
            "filename": Path(filename).name,
            "modality": get_tag(reader, z, "0008|0060"),
            "StudyInstanceUID": get_tag(
                reader, z, "0020|000d"
            ),
            "SeriesInstanceUID": get_tag(
                reader, z, "0020|000e"
            ),
            "SOPInstanceUID": get_tag(
                reader, z, "0008|0018"
            ),
            "rescale_intercept": get_tag(
                reader, z, "0028|1052"
            ),
            "rescale_slope": get_tag(
                reader, z, "0028|1053"
            ),
            "rescale_type": get_tag(
                reader, z, "0028|1054"
            ),
            "position_error_mm": geometry_error
        })

    if any(s["modality"] != "CT" for s in slices):
        raise ValueError("The selected series is not entirely CT.")

    for key in ("StudyInstanceUID", "SeriesInstanceUID"):
        values = {s[key] for s in slices}

        if None in values or len(values) != 1:
            raise ValueError(f"Inconsistent or missing {key}")

    sop_uids = {s["SOPInstanceUID"] for s in slices}

    if None in sop_uids or len(sop_uids) != len(slices):
        raise ValueError("Missing or duplicate SOP Instance UIDs.")

    errors = [
        s["position_error_mm"]
        for s in slices
        if s["position_error_mm"] is not None
    ]

    return {
        "size_xyz": image.GetSize(),
        "array_shape_zyx": array.shape,
        "spacing_mm": image.GetSpacing(),
        "origin_mm": image.GetOrigin(),
        "direction": image.GetDirection(),
        "pixel_type": image.GetPixelIDTypeAsString(),
        "voxel_volume_mm3": float(
            np.prod(image.GetSpacing())
        ),
        "intensity_min": float(array.min()),
        "intensity_max": float(array.max()),
        "intensity_mean": float(array.mean()),
        "max_position_error_mm": max(errors, default=None),
        "slices_with_position": len(errors),
        "slice_count": len(slices),
        "slices": slices
    }


def inspect_annotations(annotation_path, metadata):
    """Inventory MD.ai annotations matching the CT's DICOM UIDs."""

    annotation_path = Path(annotation_path)

    if not annotation_path.is_file():
        raise ValueError(
            f"Expected an annotation JSON file, "
            f"but received: {annotation_path.resolve()}"
        )

    with open(annotation_path, encoding="utf-8-sig") as file:
        document = json.load(file)

    labels = {
        label["id"]: label
        for group in document.get("labelGroups", [])
        for label in group.get("labels", [])
    }

    uid_keys = (
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID"
    )

    slice_lookup = {
        tuple(s[key] for key in uid_keys): s["slice_index"]
        for s in metadata["slices"]
    }

    counts = Counter()
    matched_slices = set()
    size_mismatches = 0

    width, height, _ = metadata["size_xyz"]

    for dataset in document.get("datasets", []):
        for annotation in dataset.get("annotations", []):
            key = tuple(
                annotation.get(k) for k in uid_keys
            )

            if key not in slice_lookup:
                continue

            label_id = annotation.get("labelId")
            counts[label_id] += 1
            matched_slices.add(slice_lookup[key])

            if (
                annotation.get("width") not in (None, width)
                or annotation.get("height") not in (None, height)
            ):
                size_mismatches += 1

    return {
        "matched_annotations": sum(counts.values()),
        "matched_slice_count": len(matched_slices),
        "matched_slice_indices": sorted(matched_slices),
        "annotation_size_mismatches": size_mismatches,
        "matched_labels": [
            {
                "label_id": label_id,
                "name": labels.get(label_id, {}).get("name"),
                "mode": labels.get(label_id, {}).get(
                    "annotationMode"
                ),
                "count": count
            }
            for label_id, count in counts.items()
        ]
    }


def export_figures(image, output):
    """Save representative CT slices and an intensity histogram."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    array = sitk.GetArrayViewFromImage(image)
    z, y, x = array.shape
    sx, sy, sz = image.GetSpacing()

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    planes = [
        (array[z // 2, :, :], "Axial index plane", sy / sx),
        (array[:, y // 2, :], "Coronal index plane", sz / sx),
        (array[:, :, x // 2], "Sagittal index plane", sz / sy)
    ]

    for ax, (plane, title, aspect) in zip(axes, planes):
        ax.imshow(
            plane,
            cmap="gray",
            vmin=-1000,
            vmax=400,
            aspect=aspect
        )
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output / "ct_slices.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.hist(
        array.ravel(),
        bins=200,
        range=(-1024, 1000)
    )

    ax.set_xlabel("CT intensity (expected HU)")
    ax.set_ylabel("Voxel count")
    ax.set_title("CT intensity histogram")

    fig.tight_layout()
    fig.savefig(output / "ct_histogram.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("series_directory")
    parser.add_argument("--series-id")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results" / "data_verification"
    )

    args = parser.parse_args()

    ct, reader, files = read_ct(
        args.series_directory,
        args.series_id
    )

    metadata = inspect_ct(ct, reader, files)

    if args.annotations:
        metadata["annotation_summary"] = inspect_annotations(
            args.annotations, metadata
        )

    args.out.mkdir(parents=True, exist_ok=True)

    with open(
        args.out / "metadata.json", "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    export_figures(ct, args.out)

    summary = {
        key: value
        for key, value in metadata.items()
        if key != "slices"
    }

    print(json.dumps(summary, indent=2))

    print("\nCT loaded successfully.")
    print("Results saved to:", args.out)
