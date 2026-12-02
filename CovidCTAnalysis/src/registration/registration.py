# ===================================================================================
# File: CovidCTAnalysis/src/registration/registration.py
# Description: Rigid 3D registration of CT scans using mutual information.
# To run: python src\registration\registration.py "<PATH_TO_FIXED_CT_SERIES>" "<PATH_TO_MOVING_CT_SERIES>"
# ====================================================================================
import sys
from pathlib import Path

import SimpleITK as sitk

# Allow importing the existing DICOM loader.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_dicom import load_ct


def register_ct(fixed, moving):
    """Rigid 3D registration using mutual information."""

    fixed = sitk.Cast(fixed, sitk.sitkFloat32)
    moving = sitk.Cast(moving, sitk.sitkFloat32)

    # Initial rigid transform (rotation + translation)
    initial_transform = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )

    registration = sitk.ImageRegistrationMethod()

    # Mutual information metric
    registration.SetMetricAsMattesMutualInformation(50)
    registration.SetMetricSamplingStrategy(
        registration.RANDOM
    )
    registration.SetMetricSamplingPercentage(0.02)

    # Interpolation
    registration.SetInterpolator(sitk.sitkLinear)

    # Optimization
    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=0.001,
        numberOfIterations=100
    )
    registration.SetOptimizerScalesFromPhysicalShift()

    # Multiresolution registration
    registration.SetShrinkFactorsPerLevel([4, 2, 1])
    registration.SetSmoothingSigmasPerLevel([2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    registration.SetInitialTransform(
        initial_transform,
        inPlace=False
    )

    final_transform = registration.Execute(fixed, moving)

    # Resample moving image into fixed image space
    aligned = sitk.Resample(
        moving,
        fixed,
        final_transform,
        sitk.sitkLinear,
        -1000.0,
        moving.GetPixelID()
    )

    print("Registration completed.")
    print("Final metric:", registration.GetMetricValue())
    print("Stop condition:", registration.GetOptimizerStopConditionDescription())

    return aligned, final_transform


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python src/registration/registration.py "
            "<fixed_series_directory> <moving_series_directory>"
        )

    fixed = load_ct(sys.argv[1])
    moving = load_ct(sys.argv[2])

    aligned, transform = register_ct(fixed, moving)

    output = Path(__file__).resolve().parents[2] / "results" / "registration"
    output.mkdir(parents=True, exist_ok=True)

    sitk.WriteImage(aligned, str(output / "aligned.nii.gz"))
    sitk.WriteTransform(transform, str(output / "transform.tfm"))

    print("Results saved to:", output)
