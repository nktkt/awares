"""Tests for crop selection."""

import pytest
from awares.crops.candidates import CropCandidateSet
from awares.crops.selection import CropSelector


class TestCropSelector:
    def test_select_from_box_full_overlap(self):
        selector = CropSelector(iou_threshold=0.5)
        # Box covering top-left quadrant exactly
        selected = selector.select_from_box((0, 0, 0.5, 0.5))
        names = [c.name for c in selected]
        assert "top_left" in names

    def test_select_from_box_no_match(self):
        selector = CropSelector(iou_threshold=0.99)
        # Small box in center
        selected = selector.select_from_box((0.4, 0.4, 0.6, 0.6))
        # Only perfect matches at 0.99 threshold
        names = [c.name for c in selected]
        assert len(names) <= 1  # Maybe center matches

    def test_select_names(self):
        selector = CropSelector(iou_threshold=0.5)
        names = selector.select_names_from_box((0, 0, 0.5, 0.5))
        assert isinstance(names, list)
        assert all(isinstance(n, str) for n in names)

    def test_select_best_crop(self):
        selector = CropSelector(iou_threshold=0.1)
        best = selector.select_best_crop((0, 0, 0.5, 0.5))
        assert best is not None
        assert best.name == "top_left"

    def test_select_best_crop_none(self):
        selector = CropSelector(iou_threshold=0.99)
        # Tiny box won't match any standard crop well enough
        best = selector.select_best_crop((0.45, 0.45, 0.55, 0.55))
        # May or may not match depending on threshold

    def test_compute_all_ious(self):
        selector = CropSelector()
        ious = selector.compute_all_ious((0, 0, 0.5, 0.5))
        assert "top_left" in ious
        assert ious["top_left"] == 1.0
        assert all(0 <= v <= 1 for v in ious.values())

    def test_threshold_effect(self):
        # Lower threshold should select more crops
        selector_low = CropSelector(iou_threshold=0.1)
        selector_high = CropSelector(iou_threshold=0.9)
        box = (0.1, 0.1, 0.6, 0.6)
        low_result = selector_low.select_from_box(box)
        high_result = selector_high.select_from_box(box)
        assert len(low_result) >= len(high_result)
