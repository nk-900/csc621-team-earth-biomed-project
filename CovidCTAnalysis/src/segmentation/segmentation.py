# ===================================================================================
# File: CovidCTAnalysis/src/segmentation/segmentation.py
# Description: Initial 3D lung-air segmentation using edge-preserving smoothing and intensity thresholding.
# To run: python src\segmentation\segmentation.py "<PATH_TO_CT_SERIES
# ====================================================================================
import SimpleITK as sitk


def segment_lungs(
    image,
    lower_threshold=-1000,
    upper_threshold=-300,
    iterations=5,
    conductance=3.0
):
    """
    Initial 3D lung-air segmentation.

    B1: Edge-preserving smoothing followed by
    intensity thresholding.
    """

    image = sitk.Cast(image, sitk.sitkFloat32)

    # 1. Edge-preserving smoothing
    smoothed = sitk.CurvatureAnisotropicDiffusion(
        image,
        timeStep=0.01,
        conductanceParameter=conductance,
        numberOfIterations=iterations
    )

    # 2. Threshold-based segmentation
    mask = sitk.BinaryThreshold(
        smoothed,
        lowerThreshold=lower_threshold,
        upperThreshold=upper_threshold,
        insideValue=1,
        outsideValue=0
    )

    return mask
