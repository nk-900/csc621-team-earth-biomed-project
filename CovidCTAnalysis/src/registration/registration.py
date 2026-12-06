# File: CovidCTAnalysis/src/registration/registration.py
# Description: Rigid 3D CT registration and controlled evaluation.

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import SimpleITK as sitk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from load_dicom import load_ct
from quantification.metrics import (
    registration_metrics,
    transformation_error,
    percentage_reduction,
)


def resample(image, reference, transform, background=-1024.0):
    """Resample an image into the reference physical space."""

    return sitk.Resample(
        image, reference, transform, sitk.sitkLinear, background, sitk.sitkFloat32
    )


def support_mask(image):
    """Create an image marking the original valid image domain."""

    mask = sitk.Image(image.GetSize(), sitk.sitkFloat32)
    mask.CopyInformation(image)

    return mask + 1.0


def create_synthetic_moving(fixed):
    """Create a moving CT with a known rigid displacement."""

    center_index = tuple((s - 1) / 2.0 for s in fixed.GetSize())

    center = fixed.TransformContinuousIndexToPhysicalPoint(center_index)

    known = sitk.Euler3DTransform()

    known.SetCenter(center)

    known.SetRotation(np.deg2rad(3.0), np.deg2rad(-2.0), np.deg2rad(5.0))

    known.SetTranslation((12.0, -8.0, 6.0))

    inverse = known.GetInverse()

    moving = resample(fixed, fixed, inverse)

    # Track which moving voxels contain original image data.
    support = resample(support_mask(fixed), fixed, inverse, background=0.0)

    support = sitk.Cast(support >= 0.999, sitk.sitkFloat32)

    return moving, known, support


def register_ct(
    fixed,
    moving,
    bins=50,
    sampling=0.02,
    seed=42,
    learning_rate=2.0,
    iterations=100,
    shrink_factors=(4, 2, 1),
    smoothing_sigmas=(2, 1, 0),
):
    """A2: Rigid registration using Mattes mutual information."""

    fixed = sitk.Cast(fixed, sitk.sitkFloat32)
    moving = sitk.Cast(moving, sitk.sitkFloat32)

    initial = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    registration = sitk.ImageRegistrationMethod()

    # Intensity similarity metric
    registration.SetMetricAsMattesMutualInformation(bins)

    registration.SetMetricSamplingStrategy(registration.RANDOM)

    registration.SetMetricSamplingPercentage(sampling, seed)

    registration.SetInterpolator(sitk.sitkLinear)

    # Optimization
    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=learning_rate, minStep=0.001, numberOfIterations=iterations
    )

    registration.SetOptimizerScalesFromPhysicalShift()

    # Multiresolution processing
    registration.SetShrinkFactorsPerLevel(shrink_factors)
    registration.SetSmoothingSigmasPerLevel(smoothing_sigmas)

    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    registration.SetInitialTransform(initial, inPlace=False)

    def print_level():
        print("Resolution level:", registration.GetCurrentLevel(), flush=True)

    registration.AddCommand(sitk.sitkMultiResolutionIterationEvent, print_level)

    start = perf_counter()

    final = registration.Execute(fixed, moving)

    elapsed = perf_counter() - start

    aligned = resample(moving, fixed, final)

    optimizer_info = {
        "final_optimizer_metric": registration.GetMetricValue(),
        "stop_condition": registration.GetOptimizerStopConditionDescription(),
        "registration_runtime_seconds": elapsed,
    }

    return aligned, final, initial, optimizer_info


def valid_overlap(fixed, moving_support, initial, final):
    """Use the same valid voxel domain before and after registration."""

    valid_before = resample(moving_support, fixed, initial, 0.0) >= 0.999

    valid_after = resample(moving_support, fixed, final, 0.0) >= 0.999

    common = sitk.And(valid_before, valid_after)

    def coverage(mask):
        array = sitk.GetArrayViewFromImage(mask)
        return float(100 * np.count_nonzero(array) / array.size)

    return common, {
        "before_overlap_percent": coverage(valid_before),
        "after_overlap_percent": coverage(valid_after),
        "common_overlap_percent": coverage(common),
    }


def save_difference(fixed, moving, common, path):
    """Save an absolute difference map within valid overlap."""

    difference = sitk.Abs(fixed - moving)

    difference = sitk.Mask(difference, common)

    sitk.WriteImage(difference, str(path))


def export_comparison(fixed, before, after, common, output):
    """Export registration comparisons in three index planes."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = sitk.GetArrayViewFromImage(fixed)
    b = sitk.GetArrayViewFromImage(before)
    a = sitk.GetArrayViewFromImage(after)
    mask = sitk.GetArrayViewFromImage(common)

    z, y, x = f.shape
    sx, sy, sz = fixed.GetSpacing()

    planes = [
        ("Axial", (z // 2, slice(None), slice(None)), sy / sx, "upper"),
        ("Coronal", (slice(None), y // 2, slice(None)), sz / sx, "lower"),
        ("Sagittal", (slice(None), slice(None), x // 2), sz / sy, "lower"),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(17, 10))

    titles = [
        "Fixed CT",
        "Before registration",
        "After registration",
        "Before difference",
        "After difference",
    ]

    for row, (name, index, aspect, origin) in enumerate(planes):

        valid = mask[index] != 0

        diff_before = np.ma.masked_where(~valid, np.abs(f[index] - b[index]))

        diff_after = np.ma.masked_where(~valid, np.abs(f[index] - a[index]))

        images = [f[index], b[index], a[index], diff_before, diff_after]

        for col, image in enumerate(images):

            ax = axes[row, col]

            ax.imshow(
                image,
                cmap="gray" if col < 3 else "inferno",
                vmin=-1000 if col < 3 else 0,
                vmax=400 if col < 3 else 500,
                aspect=aspect,
                origin=origin,
            )

            ax.set_title(f"{name}: {titles[col]}", fontsize=9)
            ax.axis("off")

    fig.tight_layout()

    fig.savefig(output / "registration_comparison.png", dpi=200)

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("fixed_series")
    parser.add_argument("moving_series", nargs="?")
    parser.add_argument("--synthetic", action="store_true")

    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--sampling", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2.0)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)

    parser.add_argument("--shrink", type=int, nargs="+", default=[4, 2, 1])

    parser.add_argument("--sigmas", type=float, nargs="+", default=[2, 1, 0])

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "results"
        / "registration"
        / "baseline",
    )

    args = parser.parse_args()

    if args.synthetic == bool(args.moving_series):
        parser.error("Provide either --synthetic or a moving CT directory.")

    if not 0 < args.sampling <= 1:
        parser.error("Sampling must be between 0 and 1.")

    if args.bins < 5 or args.iterations < 1:
        parser.error("Invalid bins or iteration count.")

    if args.seed <= 0 or args.threads < 1:
        parser.error("Seed and thread count must be positive.")

    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    if len(args.shrink) != len(args.sigmas):
        parser.error("Shrink and sigma lists must have equal length.")

    if any(v < 1 for v in args.shrink):
        parser.error("Shrink factors must be positive.")

    if any(v < 0 for v in args.sigmas):
        parser.error("Smoothing sigmas cannot be negative.")

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)

    output = args.out
    output.mkdir(parents=True, exist_ok=True)

    fixed = sitk.Cast(load_ct(args.fixed_series), sitk.sitkFloat32)

    known = None

    if args.synthetic:

        moving, known, support = create_synthetic_moving(fixed)

    else:

        moving = sitk.Cast(load_ct(args.moving_series), sitk.sitkFloat32)

        support = support_mask(moving)

    print("Starting registration...", flush=True)

    aligned, final, initial, optimizer = register_ct(
        fixed,
        moving,
        bins=args.bins,
        sampling=args.sampling,
        seed=args.seed,
        learning_rate=args.learning_rate,
        iterations=args.iterations,
        shrink_factors=args.shrink,
        smoothing_sigmas=args.sigmas,
    )

    print("Evaluating registration...", flush=True)

    before = resample(moving, fixed, initial)

    common, coverage = valid_overlap(fixed, support, initial, final)

    before_metrics = registration_metrics(fixed, before, common)

    after_metrics = registration_metrics(fixed, aligned, common)

    results = {
        "configuration": {**vars(args), "out": str(output)},
        "optimizer": optimizer,
        "initial_parameters": initial.GetParameters(),
        "final_parameters": final.GetParameters(),
        "evaluation_mi_bins": 50,
        "evaluation_mi_range_hu": [-1024, 1000],
        "overlap": coverage,
        "before": before_metrics,
        "after": after_metrics,
        "msd_reduction_percent": percentage_reduction(
            before_metrics["msd_hu_squared"], after_metrics["msd_hu_squared"]
        ),
        "mae_reduction_percent": percentage_reduction(
            before_metrics["mae_hu"], after_metrics["mae_hu"]
        ),
    }

    if known is not None:

        results["known_parameters"] = known.GetParameters()

        results["transform_error_before"] = transformation_error(fixed, initial, known)

        results["transform_error_after"] = transformation_error(fixed, final, known)

        sitk.WriteTransform(known, str(output / "known_transform.tfm"))

    # Save quantitative results.
    with open(output / "registration_metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(json.dumps(results, indent=2), flush=True)

    # Save volumes.
    images = {
        "fixed": fixed,
        "moving": moving,
        "before": before,
        "aligned": aligned,
        "valid_overlap": common,
    }

    for name, image in images.items():

        sitk.WriteImage(image, str(output / f"{name}.nii.gz"))

    sitk.WriteTransform(initial, str(output / "initial_transform.tfm"))

    sitk.WriteTransform(final, str(output / "transform.tfm"))

    save_difference(fixed, before, common, output / "difference_before.nii.gz")

    save_difference(fixed, aligned, common, output / "difference_after.nii.gz")

    export_comparison(fixed, before, aligned, common, output)

    print("Registration experiment completed.")
    print("Results saved to:", output)


if __name__ == "__main__":
    main()
