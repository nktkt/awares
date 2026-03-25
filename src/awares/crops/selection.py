"""Crop target selection via IoU-based mapping.

Implements the paper's Stage 2: crop target construction.
Given an oracle bounding box b, the target crop subset is:
    C* = { c in C | IoU(b, c) >= tau }
"""

from __future__ import annotations

import logging

from awares.crops.candidates import CropCandidate, CropCandidateSet

logger = logging.getLogger(__name__)


class CropSelector:
    """Select target crops from oracle bounding boxes using IoU threshold.

    Implements Equation (3) from the paper:
        C* = { c in C | IoU(b, c) >= tau }
    """

    def __init__(
        self,
        crop_set: CropCandidateSet | None = None,
        iou_threshold: float = 0.5,
    ):
        self.crop_set = crop_set or CropCandidateSet()
        self.iou_threshold = iou_threshold

    def select_from_box(
        self,
        box: tuple[float, float, float, float],
    ) -> list[CropCandidate]:
        """Select crops that overlap with the oracle bounding box above threshold.

        Args:
            box: Oracle bounding box (x1, y1, x2, y2) in normalized [0,1] coordinates.

        Returns:
            List of matching CropCandidates.
        """
        selected = []
        for crop in self.crop_set.candidates:
            iou = crop.iou_with_box(box)
            if iou >= self.iou_threshold:
                selected.append(crop)
        return selected

    def select_names_from_box(
        self,
        box: tuple[float, float, float, float],
    ) -> list[str]:
        """Select crop names matching the oracle bounding box."""
        return [c.name for c in self.select_from_box(box)]

    def select_best_crop(
        self,
        box: tuple[float, float, float, float],
    ) -> CropCandidate | None:
        """Select the single best crop (highest IoU) for the given bounding box."""
        best_crop = None
        best_iou = 0.0
        for crop in self.crop_set.candidates:
            iou = crop.iou_with_box(box)
            if iou > best_iou:
                best_iou = iou
                best_crop = crop
        if best_crop and best_iou >= self.iou_threshold:
            return best_crop
        return None

    def compute_all_ious(
        self,
        box: tuple[float, float, float, float],
    ) -> dict[str, float]:
        """Compute IoU of every crop candidate with the given bounding box."""
        return {crop.name: crop.iou_with_box(box) for crop in self.crop_set.candidates}
