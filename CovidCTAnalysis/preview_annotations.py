import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from src.load_dicom import load_ct

print("Script started", flush=True)
print("CT_SERIES:", os.environ.get("CT_SERIES"), flush=True)

ct = load_ct(os.environ["CT_SERIES"])
ct_array = sitk.GetArrayFromImage(ct)

out = Path("results") / "annotation_verification"

infectious = (
    sitk.GetArrayFromImage(
        sitk.ReadImage(str(out / "L_neeyDn.mha"))
    )
    | sitk.GetArrayFromImage(
        sitk.ReadImage(str(out / "L_ngve9m.mha"))
    )
)

atelectasis = (
    sitk.GetArrayFromImage(
        sitk.ReadImage(str(out / "L_mXxVwm.mha"))
    )
    | sitk.GetArrayFromImage(
        sitk.ReadImage(str(out / "L_MAYK1M.mha"))
    )
)

for z in (30, 64, 99):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(ct_array[z], cmap="gray", vmin=-1000, vmax=400)

    ax.imshow(
        np.ma.masked_where(infectious[z] == 0, infectious[z]),
        cmap="Reds",
        alpha=0.45,
        vmin=0,
        vmax=1,
    )

    ax.imshow(
        np.ma.masked_where(atelectasis[z] == 0, atelectasis[z]),
        cmap="Blues",
        alpha=0.45,
        vmin=0,
        vmax=1,
    )

    ax.set_title(f"Annotation overlay - slice {z}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"overlay_slice_{z:03d}.png", dpi=160)
    plt.close(fig)
    

print("Created overlay images.")
