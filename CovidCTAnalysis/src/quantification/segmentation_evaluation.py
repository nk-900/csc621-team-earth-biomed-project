# ===================================================================================
# File: CovidCTAnalysis/src/quantification/segmentation_evaluation.py
# Description: Evaluate B1 segmentation against MIDRC-RICORD expert annotations
# using voxel-wise accuracy metrics, lung coverage, and visual comparisons.
# ===================================================================================

import argparse
import csv
import json
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# ===================================================================================
# Image validation
# ===================================================================================


def verify_geometry(reference, image, name):
    """Verify that an image occupies the same physical space as the reference."""

    if reference.GetDimension() != 3 or image.GetDimension() != 3:
        raise ValueError(f"{name}: expected 3D images.")

    if reference.GetSize() != image.GetSize():
        raise ValueError(f"{name}: image size mismatch.")

    properties = [
        ("spacing", reference.GetSpacing(), image.GetSpacing()),
        ("origin", reference.GetOrigin(), image.GetOrigin()),
        ("direction", reference.GetDirection(), image.GetDirection()),
    ]

    for property_name, expected, actual in properties:

        if not np.allclose(expected, actual, rtol=0, atol=1e-4):
            raise ValueError(f"{name}: {property_name} mismatch.")


def read_binary_mask(path):
    """Read and validate a binary segmentation mask."""

    image = sitk.ReadImage(str(path))

    if image.GetDimension() != 3:
        raise ValueError(f"{path}: expected a 3D mask.")

    array = sitk.GetArrayFromImage(image)

    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{path}: mask is not binary.")

    return image, array.astype(bool)


def safe_divide(numerator, denominator):
    """Return None when a metric is mathematically undefined."""

    if denominator == 0:
        return None

    return float(numerator / denominator)


# ===================================================================================
# Quantitative evaluation
# ===================================================================================


def calculate_metrics(prediction, ground_truth, coverage, voxel_volume_mm3):
    """Calculate voxel-wise metrics within the annotation coverage."""

    predicted = prediction[coverage]
    reference = ground_truth[coverage]

    tp = int(np.count_nonzero(predicted & reference))
    tn = int(np.count_nonzero(~predicted & ~reference))
    fp = int(np.count_nonzero(predicted & ~reference))
    fn = int(np.count_nonzero(~predicted & reference))

    evaluated_voxels = int(np.count_nonzero(coverage))

    if tp + tn + fp + fn != evaluated_voxels:
        raise RuntimeError("Confusion matrix count mismatch.")

    predicted_voxels = tp + fp
    reference_voxels = tp + fn

    predicted_volume_ml = predicted_voxels * voxel_volume_mm3 / 1000.0

    reference_volume_ml = reference_voxels * voxel_volume_mm3 / 1000.0

    relative_error = safe_divide(predicted_voxels - reference_voxels, reference_voxels)

    return {
        "evaluated_voxels": evaluated_voxels,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "dice": safe_divide(2 * tp, 2 * tp + fp + fn),
        "jaccard": safe_divide(tp, tp + fp + fn),
        "sensitivity": safe_divide(tp, tp + fn),
        "specificity": safe_divide(tn, tn + fp),
        "precision": safe_divide(tp, tp + fp),
        "accuracy": safe_divide(tp + tn, evaluated_voxels),
        "predicted_voxels": predicted_voxels,
        "reference_voxels": reference_voxels,
        "predicted_volume_ml": predicted_volume_ml,
        "reference_volume_ml": reference_volume_ml,
        "relative_volume_error_percent": (
            100.0 * relative_error if relative_error is not None else None
        ),
        "absolute_volume_error_ml": abs(predicted_volume_ml - reference_volume_ml),
        "prediction_voxels_outside_evaluation": int(
            np.count_nonzero(prediction & ~coverage)
        ),
    }


def calculate_lung_coverage(
    lung_mask, prediction, ground_truth, coverage, voxel_volume_mm3
):
    """
    Determine how much of the expert opacity mask is contained
    within the anatomical lung segmentation.
    """

    reference = ground_truth & coverage

    reference_voxels = int(np.count_nonzero(reference))

    included = int(np.count_nonzero(reference & lung_mask))

    excluded = int(np.count_nonzero(reference & ~lung_mask))

    missed_inside_lung = int(np.count_nonzero(reference & lung_mask & ~prediction))

    missed_outside_lung = int(np.count_nonzero(reference & ~lung_mask & ~prediction))

    return {
        "reference_voxels_inside_lung": included,
        "reference_voxels_outside_lung": excluded,
        "reference_coverage_by_lung": safe_divide(included, reference_voxels),
        "reference_volume_excluded_by_lung_ml": (excluded * voxel_volume_mm3 / 1000.0),
        "false_negatives_inside_lung": (missed_inside_lung),
        "false_negatives_outside_lung": (missed_outside_lung),
        "false_negative_volume_inside_lung_ml": (
            missed_inside_lung * voxel_volume_mm3 / 1000.0
        ),
        "false_negative_volume_outside_lung_ml": (
            missed_outside_lung * voxel_volume_mm3 / 1000.0
        ),
        # Since prediction is constrained to the lung mask,
        # lung coverage establishes an upper bound on sensitivity.
        "maximum_possible_sensitivity_given_lung": (
            safe_divide(included, reference_voxels)
        ),
    }


# ===================================================================================
# Visual evaluation
# ===================================================================================


def save_comparison(ct, ground_truth, prediction, coverage, output_path):
    """Generate representative axial segmentation comparisons."""

    ct_array = sitk.GetArrayViewFromImage(ct)

    eligible_slices = np.flatnonzero(np.any(coverage, axis=(1, 2)))

    positions = np.linspace(
        0, len(eligible_slices) - 1, min(5, len(eligible_slices)), dtype=int
    )

    selected_slices = eligible_slices[positions]

    sx, sy, _ = ct.GetSpacing()

    fig, axes = plt.subplots(
        len(selected_slices), 4, figsize=(16, 4 * len(selected_slices)), squeeze=False
    )

    # Error map:
    # 0 = Background
    # 1 = True positive
    # 2 = False positive
    # 3 = False negative

    error_cmap = ListedColormap(["black", "#22c55e", "#f59e0b", "#ef4444"])

    reference_cmap = ListedColormap(["black", "#ef4444"])

    prediction_cmap = ListedColormap(["black", "#38bdf8"])

    for row, z in enumerate(selected_slices):

        original = ct_array[z]

        reference = ground_truth[z] & coverage[z]
        predicted = prediction[z] & coverage[z]

        tp = predicted & reference
        fp = predicted & ~reference & coverage[z]
        fn = ~predicted & reference

        error_map = np.zeros(reference.shape, dtype=np.uint8)

        error_map[tp] = 1
        error_map[fp] = 2
        error_map[fn] = 3

        for ax in axes[row]:

            ax.imshow(original, cmap="gray", vmin=-1000, vmax=400, aspect=sy / sx)

            ax.axis("off")

        axes[row, 0].set_title(f"Original CT - Slice {z}")

        axes[row, 1].imshow(
            np.ma.masked_where(~reference, reference),
            cmap=reference_cmap,
            vmin=0,
            vmax=1,
            alpha=0.45,
            aspect=sy / sx,
        )

        axes[row, 1].set_title("Expert annotation")

        axes[row, 2].imshow(
            np.ma.masked_where(~predicted, predicted),
            cmap=prediction_cmap,
            vmin=0,
            vmax=1,
            alpha=0.45,
            aspect=sy / sx,
        )

        axes[row, 2].set_title("Predicted opacity")

        axes[row, 3].imshow(
            np.ma.masked_where(error_map == 0, error_map),
            cmap=error_cmap,
            vmin=0,
            vmax=3,
            alpha=0.55,
            aspect=sy / sx,
        )

        slice_dice = safe_divide(
            2 * int(np.count_nonzero(tp)),
            int(np.count_nonzero(reference)) + int(np.count_nonzero(predicted)),
        )

        dice_text = f"{slice_dice:.4f}" if slice_dice is not None else "N/A"

        axes[row, 3].set_title(f"Overlap - Dice: {dice_text}")

    legend = [
        Patch(color="#22c55e", label="True positive"),
        Patch(color="#f59e0b", label="False positive"),
        Patch(color="#ef4444", label="False negative"),
    ]

    fig.legend(handles=legend, loc="lower center", ncol=3)

    plt.tight_layout(rect=[0, 0.03, 1, 1])

    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


# ===================================================================================
# Individual experiment evaluation
# ===================================================================================


def evaluate_experiment(
    experiment,
    reference_image,
    ground_truth,
    coverage,
    output_directory,
    save_figures=True,
):
    """Evaluate one previously generated segmentation configuration."""

    experiment = Path(experiment)

    prediction_image, prediction = read_binary_mask(
        experiment / "candidate_opacity_mask.nii.gz"
    )

    lung_image, lung_mask = read_binary_mask(experiment / "lung_mask.nii.gz")

    ct = sitk.ReadImage(str(experiment / "original_ct.nii.gz"))

    verify_geometry(reference_image, prediction_image, "Candidate opacity mask")

    verify_geometry(reference_image, lung_image, "Lung mask")

    verify_geometry(reference_image, ct, "Original CT")

    # The B1 opacity mask should always be constrained
    # to the anatomical lung mask.
    if np.any(prediction & ~lung_mask):
        raise ValueError("Candidate opacity mask extends outside lung mask.")

    with open(experiment / "segmentation_metrics.json", "r", encoding="utf-8") as file:
        segmentation_metrics = json.load(file)

    voxel_volume = float(np.prod(reference_image.GetSpacing()))

    metrics = calculate_metrics(prediction, ground_truth, coverage, voxel_volume)

    lung_coverage = calculate_lung_coverage(
        lung_mask, prediction, ground_truth, coverage, voxel_volume
    )

    if (
        lung_coverage["false_negatives_inside_lung"]
        + lung_coverage["false_negatives_outside_lung"]
        != metrics["false_negative"]
    ):
        raise RuntimeError("False-negative decomposition mismatch.")

    result = {
        "experiment": experiment.name,
        "configuration": (segmentation_metrics["configuration"]),
        "evaluation_domain": ("target_annotated_slices_only"),
        "evaluated_slices": int(np.count_nonzero(np.any(coverage, axis=(1, 2)))),
        "voxel_volume_mm3": voxel_volume,
        "segmentation_runtime_seconds": (
            segmentation_metrics["segmentation_runtime_seconds"]
        ),
        "whole_volume_lung_ml": (segmentation_metrics["lung"]["volume_ml"]),
        "whole_volume_opacity_ml": (
            segmentation_metrics["candidate_opacity"]["volume_ml"]
        ),
        "metrics": metrics,
        "lung_coverage": lung_coverage,
    }

    experiment_output = output_directory / experiment.name

    experiment_output.mkdir(parents=True, exist_ok=True)

    with open(
        experiment_output / "evaluation_metrics.json", "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2)

    if save_figures:

        save_comparison(
            ct,
            ground_truth,
            prediction,
            coverage,
            experiment_output / "evaluation_comparison.png",
        )

    return result


# ===================================================================================
# Experiment summary and ranking
# ===================================================================================


def save_summary(results, output_directory):
    """Rank configurations by Dice and export comparative metrics."""

    rows = []

    for result in results:

        config = result["configuration"]
        metrics = result["metrics"]
        lung = result["lung_coverage"]

        rows.append(
            {
                "experiment": result["experiment"],
                "lower": config.get("lower"),
                "upper": config.get("upper"),
                "iterations": config.get("iterations"),
                "conductance": config.get("conductance"),
                "closing_mm": config.get("closing_mm"),
                "components": config.get("components"),
                "opacity_lower": config.get("opacity_lower"),
                "opacity_upper": config.get("opacity_upper"),
                "dice": metrics["dice"],
                "jaccard": metrics["jaccard"],
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
                "precision": metrics["precision"],
                "accuracy": metrics["accuracy"],
                "true_positive": metrics["true_positive"],
                "true_negative": metrics["true_negative"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "reference_coverage_by_lung": (lung["reference_coverage_by_lung"]),
                "false_negatives_inside_lung": (lung["false_negatives_inside_lung"]),
                "false_negatives_outside_lung": (lung["false_negatives_outside_lung"]),
                "reference_volume_ml": (metrics["reference_volume_ml"]),
                "predicted_volume_ml": (metrics["predicted_volume_ml"]),
                "relative_volume_error_percent": (
                    metrics["relative_volume_error_percent"]
                ),
                "runtime_seconds": (result["segmentation_runtime_seconds"]),
            }
        )

    rows.sort(
        key=lambda row: (row["dice"] if row["dice"] is not None else -1), reverse=True
    )

    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    fieldnames = ["rank"] + [key for key in rows[0] if key != "rank"]

    with open(
        output_directory / "evaluation_summary.csv", "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(rows)

    with open(
        output_directory / "evaluation_summary.json", "w", encoding="utf-8"
    ) as file:
        json.dump(rows, file, indent=2)

    # Export comparative Dice chart.
    chart_rows = [row for row in rows if row["dice"] is not None]

    if chart_rows:

        names = [row["experiment"] for row in chart_rows]

        scores = [row["dice"] for row in chart_rows]

        fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.38)))

        bars = ax.barh(names, scores, color="#64748b")

        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Dice coefficient")
        ax.set_title("Segmentation accuracy by configuration")

        ax.grid(axis="x", alpha=0.25)

        ax.bar_label(bars, fmt="%.4f", padding=4)

        plt.tight_layout()

        fig.savefig(
            output_directory / "dice_comparison.png", dpi=150, bbox_inches="tight"
        )

        plt.close(fig)

    return rows


# ===================================================================================
# Command-line execution
# ===================================================================================


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate B1 segmentation against expert annotations."
    )

    parser.add_argument("ground_truth_directory")

    parser.add_argument(
        "experiments",
        nargs="+",
        help="One or more segmentation experiment directories.",
    )

    parser.add_argument(
        "--batch", action="store_true", help="Evaluate experiment subdirectories."
    )

    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Skip individual visual comparisons.",
    )

    parser.add_argument("--out", default="results/quantification/Q2_evaluation")

    args = parser.parse_args()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    reference_directory = Path(args.ground_truth_directory)

    reference_image, ground_truth = read_binary_mask(
        reference_directory / "ground_truth_mask.nii.gz"
    )

    coverage_image, coverage = read_binary_mask(
        reference_directory / "evaluation_coverage_mask.nii.gz"
    )

    verify_geometry(reference_image, coverage_image, "Evaluation coverage mask")

    if not np.any(coverage):
        raise ValueError("Evaluation coverage is empty.")

    if not np.any(ground_truth):
        raise ValueError("Ground-truth mask is empty.")

    if np.any(ground_truth & ~coverage):
        raise ValueError("Ground truth extends outside evaluation coverage.")

    required_files = [
        "candidate_opacity_mask.nii.gz",
        "lung_mask.nii.gz",
        "original_ct.nii.gz",
        "segmentation_metrics.json",
    ]

    experiments = []

    for directory in args.experiments:

        path = Path(directory)

        if not path.is_dir():
            raise FileNotFoundError(path)

        if args.batch:

            for child in sorted(path.iterdir()):

                if not child.is_dir():
                    continue

                if all((child / name).is_file() for name in required_files):
                    experiments.append(child)

                else:
                    print(f"Skipping incomplete directory: {child}")

        else:
            experiments.append(path)

    # Avoid evaluating the same directory twice.
    experiments = list(dict.fromkeys(path.resolve() for path in experiments))

    if not experiments:
        raise ValueError("No segmentation experiments found.")

    if len({path.name for path in experiments}) != len(experiments):
        raise ValueError("Experiment directory names must be unique.")

    results = []

    for experiment in experiments:

        print(f"\nEvaluating: {experiment.name}")

        result = evaluate_experiment(
            experiment,
            reference_image,
            ground_truth,
            coverage,
            output,
            save_figures=not args.metrics_only,
        )

        results.append(result)

        dice = result["metrics"]["dice"]

        if dice is not None:
            print(f"Dice: {dice:.6f}")

        else:
            print("Dice: undefined")

    ranked = save_summary(results, output)

    print("\nSegmentation evaluation completed.")

    print(f"Configurations evaluated: {len(ranked)}")

    print("\nRanking by Dice coefficient:")

    for row in ranked:

        dice = row["dice"]

        dice_text = f"{dice:.6f}" if dice is not None else "N/A"

        print(f"{row['rank']:>2}. " f"{row['experiment']:<30} " f"Dice: {dice_text}")


if __name__ == "__main__":
    main()
