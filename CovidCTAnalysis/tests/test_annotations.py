import unittest
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quantification.annotations import (
    build_annotation_masks,
    mask_to_image,
    rasterize_annotation,
)


class AnnotationTests(unittest.TestCase):
    def test_polygon_is_filled_in_xy_order(self):
        mask = rasterize_annotation([[1, 1], [4, 1], [4, 4], [1, 4]], 8, 8)
        self.assertTrue(mask[2, 2])
        self.assertFalse(mask[0, 0])
        self.assertEqual(mask.shape, (8, 8))

    def test_mask_preserves_ct_geometry(self):
        reference = sitk.Image([8, 8, 2], sitk.sitkInt16)
        reference.SetSpacing((0.7, 0.8, 3.0))
        reference.SetOrigin((-10.0, 2.0, 5.0))
        mask = np.zeros((2, 8, 8), dtype=bool)
        image = mask_to_image(mask, reference)
        self.assertTrue(image.IsSameImageGeometryAs(reference))

    def test_duplicate_label_ids_remain_separate(self):
        metadata = {"size_xyz": (8, 8, 1)}
        matched = [
            {
                "annotation": {
                    "labelId": "reader_a",
                    "data": {"vertices": [[1, 1], [3, 1], [3, 3]]},
                },
                "label": {"name": "Infectious opacity"},
                "mode": "freeform",
                "slice_index": 0,
            },
            {
                "annotation": {
                    "labelId": "reader_b",
                    "data": {"vertices": [[4, 4], [6, 4], [6, 6]]},
                },
                "label": {"name": "Infectious opacity"},
                "mode": "freeform",
                "slice_index": 0,
            },
        ]
        masks = build_annotation_masks(matched, metadata)
        self.assertEqual(set(masks), {"reader_a", "reader_b"})


if __name__ == "__main__":
    unittest.main()
