# ===================================================================================
# File: CovidCTAnalysis/src/segmentation/segmentation.py
# Description: B1 anatomical lung segmentation using edge-preserving smoothing,
# thresholding, connected-component analysis, and morphological operations.
# ===================================================================================

import argparse
import json
import math
import sys
import time
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_dicom import load_ct


def smooth_ct(image, iterations=5, conductance=3.0):
    """Apply 3D edge-preserving anisotropic diffusion."""

    image = sitk.Cast(image, sitk.sitkFloat32)

    if iterations == 0:
        return image

    return sitk.CurvatureAnisotropicDiffusion(
        image,
        timeStep=0.01,
        conductanceParameter=conductance,
        numberOfIterations=iterations,
    )


def threshold_ct(image, lower_threshold, upper_threshold):
    """Create a binary mask using an intensity interval."""

    return sitk.BinaryThreshold(
        image,
        lowerThreshold=lower_threshold,
        upperThreshold=upper_threshold,
        insideValue=1,
        outsideValue=0,
    )


def remove_exterior_air(mask):
    """Remove air components connected to lateral image boundaries."""

    labels = sitk.ConnectedComponent(mask)
    array = sitk.GetArrayFromImage(labels)

    # SimpleITK arrays are ordered (z, y, x).
    # Exclude superior/inferior faces because the scan
    # may terminate within the lungs.
    boundary_labels = np.unique(
        np.concatenate(
            [
                array[:, 0, :].ravel(),
                array[:, -1, :].ravel(),
                array[:, :, 0].ravel(),
                array[:, :, -1].ravel(),
            ]
        )
    )

    boundary_labels = boundary_labels[boundary_labels != 0]

    internal = ((array != 0) & ~np.isin(array, boundary_labels)).astype(np.uint8)

    result = sitk.GetImageFromArray(internal)
    result.CopyInformation(mask)

    return result


def retain_largest_components(mask, count=2):
    """Retain the largest internal connected components."""

    labels = sitk.ConnectedComponent(mask)

    ranked = sitk.RelabelComponent(labels, sortByObjectSize=True)

    return sitk.BinaryThreshold(
        ranked, lowerThreshold=1, upperThreshold=count, insideValue=1, outsideValue=0
    )


def close_lung_mask(mask, radius_mm=5.0):
    """Close small gaps using a physical-space kernel."""

    if radius_mm == 0:
        return mask

    radius = [math.ceil(radius_mm / spacing) for spacing in mask.GetSpacing()]

    return sitk.BinaryMorphologicalClosing(
        mask, kernelRadius=radius, kernelType=sitk.sitkBall, foregroundValue=1
    )


def fill_lung_holes(mask):
    """Fill enclosed regions in individual axial slices."""

    array = sitk.GetArrayFromImage(mask)
    filled = np.zeros_like(array)

    for z in range(array.shape[0]):
        slice_image = sitk.GetImageFromArray(array[z])

        filled_slice = sitk.BinaryFillhole(slice_image, foregroundValue=1)

        filled[z] = sitk.GetArrayFromImage(filled_slice)

    result = sitk.GetImageFromArray(filled)
    result.CopyInformation(mask)

    return result


def segment_lungs(
    image,
    lower_threshold=-1000,
    upper_threshold=-300,
    iterations=5,
    conductance=3.0,
    closing_radius_mm=5.0,
    component_count=2,
    return_intermediates=False,
):
    """B1 lung segmentation with anatomical mask cleanup."""

    smoothed = smooth_ct(image, iterations, conductance)

    initial_mask = threshold_ct(smoothed, lower_threshold, upper_threshold)

    internal_mask = remove_exterior_air(initial_mask)

    component_mask = retain_largest_components(internal_mask, component_count)

    closed_mask = close_lung_mask(component_mask, closing_radius_mm)

    lung_mask = fill_lung_holes(closed_mask)

    if return_intermediates:
        return {
            "smoothed_ct": smoothed,
            "initial_mask": initial_mask,
            "internal_mask": internal_mask,
            "component_mask": component_mask,
            "closed_mask": closed_mask,
            "lung_mask": lung_mask,
        }

    return lung_mask


def segment_candidate_opacities(
    image, lung_mask, lower_threshold=-700, upper_threshold=-200
):
    """Identify candidate elevated-density regions inside the lungs."""

    intensity_mask = threshold_ct(image, lower_threshold, upper_threshold)

    return sitk.And(intensity_mask, lung_mask)


def mask_statistics(mask):
    """Calculate voxel count and physical volume."""

    array = sitk.GetArrayViewFromImage(mask)

    voxel_count = int(np.count_nonzero(array))
    voxel_volume = math.prod(mask.GetSpacing())
    volume_mm3 = voxel_count * voxel_volume

    return {
        "voxel_count": voxel_count,
        "voxel_volume_mm3": voxel_volume,
        "volume_mm3": volume_mm3,
        "volume_ml": volume_mm3 / 1000.0,
        "volume_liters": volume_mm3 / 1000000.0,
    }


def save_comparison(image, stages, opacity_mask, output_path):
    """Visualize segmentation results in three anatomical planes."""

    arrays = [
        sitk.GetArrayViewFromImage(image),
        sitk.GetArrayViewFromImage(stages["smoothed_ct"]),
        sitk.GetArrayViewFromImage(stages["initial_mask"]),
        sitk.GetArrayViewFromImage(stages["component_mask"]),
        sitk.GetArrayViewFromImage(stages["lung_mask"]),
        sitk.GetArrayViewFromImage(opacity_mask),
    ]

    titles = [
        "Original CT",
        "Smoothed CT",
        "Initial threshold",
        "Internal components",
        "Lung field",
        "Candidate opacities",
    ]

    planes = ["Axial", "Coronal", "Sagittal"]

    sx, sy, sz = image.GetSpacing()
    aspects = [sy / sx, sz / sx, sz / sy]

    fig, axes = plt.subplots(3, 6, figsize=(20, 10))

    for axis in range(3):
        index = arrays[0].shape[axis] // 2

        for column, array in enumerate(arrays):
            section = np.take(array, index, axis=axis)
            original = np.take(arrays[0], index, axis=axis)

            ax = axes[axis, column]

            if column < 2:
                ax.imshow(
                    section, cmap="gray", vmin=-1000, vmax=400, aspect=aspects[axis]
                )
            else:
                ax.imshow(
                    original, cmap="gray", vmin=-1000, vmax=400, aspect=aspects[axis]
                )

                ax.imshow(
                    np.ma.masked_where(section == 0, section),
                    cmap="autumn" if column == 5 else "winter",
                    vmin=0,
                    vmax=1,
                    alpha=0.45,
                    aspect=aspects[axis],
                )

            ax.set_title(f"{planes[axis]}: {titles[column]}")
            ax.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="B1 anatomical lung segmentation")

    parser.add_argument("ct_series")
    parser.add_argument("--lower", type=float, default=-1000)
    parser.add_argument("--upper", type=float, default=-300)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--conductance", type=float, default=3.0)
    parser.add_argument("--closing-mm", type=float, default=5.0)
    parser.add_argument("--components", type=int, default=2)
    parser.add_argument("--opacity-lower", type=float, default=-700)
    parser.add_argument("--opacity-upper", type=float, default=-200)
    parser.add_argument("--out", default="results/segmentation/B1_baseline")

    args = parser.parse_args()

    if args.lower > args.upper:
        parser.error("Invalid lung threshold interval.")

    if args.opacity_lower > args.opacity_upper:
        parser.error("Invalid opacity threshold interval.")

    if (
        args.iterations < 0
        or args.conductance <= 0
        or args.closing_mm < 0
        or args.components < 1
    ):
        parser.error("Invalid segmentation parameters.")

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    ct = load_ct(args.ct_series)

    start = time.perf_counter()

    stages = segment_lungs(
        ct,
        lower_threshold=args.lower,
        upper_threshold=args.upper,
        iterations=args.iterations,
        conductance=args.conductance,
        closing_radius_mm=args.closing_mm,
        component_count=args.components,
        return_intermediates=True,
    )

    lung_mask = stages["lung_mask"]

    if not np.any(sitk.GetArrayViewFromImage(lung_mask)):
        raise RuntimeError(
            "Empty lung mask. Review threshold and component parameters."
        )

    opacity_mask = segment_candidate_opacities(
        stages["smoothed_ct"], lung_mask, args.opacity_lower, args.opacity_upper
    )

    runtime = time.perf_counter() - start

    lung_stats = mask_statistics(lung_mask)
    opacity_stats = mask_statistics(opacity_mask)

    metrics = {
        "configuration": vars(args),
        "image_size": list(ct.GetSize()),
        "image_spacing_mm": list(ct.GetSpacing()),
        "segmentation_runtime_seconds": runtime,
        "stages": {
            name: mask_statistics(mask)
            for name, mask in stages.items()
            if name != "smoothed_ct"
        },
        "lung": lung_stats,
        "candidate_opacity": opacity_stats,
        "candidate_opacity_percent": (
            100.0 * opacity_stats["voxel_count"] / lung_stats["voxel_count"]
        ),
    }

    sitk.WriteImage(ct, str(output / "original_ct.nii.gz"))

    for name, image in stages.items():
        sitk.WriteImage(image, str(output / f"{name}.nii.gz"))

    sitk.WriteImage(opacity_mask, str(output / "candidate_opacity_mask.nii.gz"))

    save_comparison(ct, stages, opacity_mask, output / "segmentation_comparison.png")

    with open(output / "segmentation_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("Segmentation completed.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
