# File: CovidCTAnalysis/src/quantification/metrics.py
# Description: Quantitative evaluation of biomedical image analysis.

import itertools

import numpy as np
import SimpleITK as sitk


def registration_metrics(fixed, moving, valid_mask, bins=50):
    """
    Evaluate spatially corresponding CT voxels.

    MI: bits
    MAE: HU
    MSD: HU squared

    All measurements are restricted to valid_mask.
    """

    if not fixed.IsSameImageGeometryAs(moving):
        raise ValueError("Image geometry mismatch.")

    if not fixed.IsSameImageGeometryAs(valid_mask):
        raise ValueError("Mask geometry mismatch.")

    f = sitk.GetArrayViewFromImage(fixed)
    m = sitk.GetArrayViewFromImage(moving)
    valid = sitk.GetArrayViewFromImage(valid_mask)

    joint_hist = np.zeros((bins, bins), dtype=np.float64)

    absolute_sum = 0.0
    squared_sum = 0.0
    count = 0

    # Fixed histogram boundaries for consistent MI evaluation.
    edges = np.linspace(-1024, 1000, bins + 1)

    # Process one slice at a time to reduce memory usage.
    for z in range(f.shape[0]):

        mask = valid[z] != 0

        a = f[z][mask].astype(np.float64)
        b = m[z][mask].astype(np.float64)

        difference = a - b

        absolute_sum += np.abs(difference).sum()
        squared_sum += np.square(difference).sum()
        count += a.size

        hist, _, _ = np.histogram2d(
            np.clip(a, -1024, 1000), np.clip(b, -1024, 1000), bins=[edges, edges]
        )

        joint_hist += hist

    if count == 0:
        raise ValueError("No valid overlapping voxels.")

    # Convert the joint histogram into probabilities.
    p_ab = joint_hist / joint_hist.sum()

    p_a = p_ab.sum(axis=1)
    p_b = p_ab.sum(axis=0)

    independent = np.outer(p_a, p_b)
    nonzero = p_ab > 0

    mi = np.sum(p_ab[nonzero] * np.log2(p_ab[nonzero] / independent[nonzero]))

    return {
        "mutual_information_bits": float(mi),
        "mae_hu": float(absolute_sum / count),
        "msd_hu_squared": float(squared_sum / count),
        "valid_voxels": int(count),
        "overlap_percent": float(100 * count / f.size),
    }


def transformation_error(reference, estimated, known):
    """
    Compare an estimated and known transformation
    at 27 physical points distributed through the CT.
    """

    size = reference.GetSize()

    errors = []

    for fractions in itertools.product((0.25, 0.50, 0.75), repeat=3):

        index = tuple(
            int(round((s - 1) * fraction)) for s, fraction in zip(size, fractions)
        )

        point = reference.TransformIndexToPhysicalPoint(index)

        expected = np.array(known.TransformPoint(point))
        actual = np.array(estimated.TransformPoint(point))

        errors.append(np.linalg.norm(expected - actual))

    errors = np.array(errors)

    return {
        "mean_point_error_mm": float(errors.mean()),
        "rms_point_error_mm": float(np.sqrt(np.mean(errors**2))),
        "max_point_error_mm": float(errors.max()),
    }


def percentage_reduction(before, after):

    if before == 0:
        return None

    return float(100 * (before - after) / before)
