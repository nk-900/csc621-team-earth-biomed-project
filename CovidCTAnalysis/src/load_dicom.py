
from pathlib import Path
import SimpleITK as sitk


def load_ct(series_directory):
    """Load one DICOM CT series as a 3D SimpleITK image."""

    series_directory = Path(series_directory)

    if not series_directory.is_dir():
        raise FileNotFoundError(series_directory)

    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(
        str(series_directory)
    )

    if not series_ids:
        raise ValueError("No DICOM series found.")

    if len(series_ids) != 1:
        raise ValueError(
            f"Expected one series, found {len(series_ids)}"
        )

    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        str(series_directory), series_ids[0]
    )

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)

    image = reader.Execute()

    if image.GetDimension() != 3:
        raise ValueError("Expected a 3D CT volume.")

    return image


if __name__ == "__main__":
    # Replace this with a real downloaded series directory.
    series_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "raw"
        / "midrc_ricord_1a"
        / "MIDRC-RICORD-1A-SITE2-000296" # replace with "PATIENT_FOLDER" for targeting the entire dataset
        / "1.2.826.0.1.3680043.10.474.2527837690187094708822812540078409732" # replace with "STUDY_FOLDER" for targeting the entire dataset
        / "CT_1.2.826.0.1.3680043.10.474.1179669081598662164507442883845162435" # replace with "SERIES_FOLDER" for targeting the entire dataset
    )

    ct = load_ct(series_path)

    print("CT loaded successfully")
    print("Dimensions:", ct.GetDimension())
    print("Size:", ct.GetSize())
    print("Spacing:", ct.GetSpacing())
