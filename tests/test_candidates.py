"""Tests for crop candidates."""

import pytest
from awares.crops.candidates import CropCandidate, CropCandidateSet, compute_iou, STANDARD_CROPS


class TestComputeIoU:
    def test_identical(self):
        assert compute_iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0

    def test_no_overlap(self):
        assert compute_iou((0, 0, 0.5, 0.5), (0.6, 0.6, 1, 1)) == 0.0

    def test_partial_overlap(self):
        iou = compute_iou((0, 0, 0.5, 0.5), (0.25, 0.25, 0.75, 0.75))
        assert 0 < iou < 1

    def test_contained(self):
        iou = compute_iou((0, 0, 1, 1), (0.25, 0.25, 0.75, 0.75))
        assert abs(iou - 0.25) < 1e-6  # inner area / outer area

    def test_zero_area(self):
        assert compute_iou((0, 0, 0, 0), (0, 0, 1, 1)) == 0.0


class TestCropCandidate:
    def test_properties(self):
        c = CropCandidate("test", 0.0, 0.0, 0.5, 0.5)
        assert c.width == 0.5
        assert c.height == 0.5
        assert c.area == 0.25

    def test_to_pixel_box(self):
        c = CropCandidate("test", 0.0, 0.0, 0.5, 0.5)
        box = c.to_pixel_box(100, 200)
        assert box == (0, 0, 50, 100)

    def test_iou(self):
        c1 = CropCandidate("a", 0, 0, 0.5, 0.5)
        c2 = CropCandidate("b", 0, 0, 0.5, 0.5)
        assert c1.iou(c2) == 1.0

    def test_iou_with_box(self):
        c = CropCandidate("test", 0, 0, 0.5, 0.5)
        assert c.iou_with_box((0, 0, 0.5, 0.5)) == 1.0
        assert c.iou_with_box((0.6, 0.6, 1, 1)) == 0.0

    def test_frozen(self):
        c = CropCandidate("test", 0, 0, 1, 1)
        with pytest.raises(AttributeError):
            c.name = "changed"


class TestStandardCrops:
    def test_count(self):
        assert len(STANDARD_CROPS) == 10

    def test_names(self):
        names = {c.name for c in STANDARD_CROPS}
        expected = {
            "top_left", "top_right", "bottom_left", "bottom_right",
            "center", "top_half", "bottom_half", "left_half", "right_half", "full",
        }
        assert names == expected

    def test_quadrant_areas(self):
        for c in STANDARD_CROPS[:4]:
            assert abs(c.area - 0.25) < 1e-6

    def test_full_area(self):
        full = [c for c in STANDARD_CROPS if c.name == "full"][0]
        assert full.area == 1.0


class TestCropCandidateSet:
    def test_get_by_name(self):
        cs = CropCandidateSet()
        assert cs.get_by_name("top_left") is not None
        assert cs.get_by_name("nonexistent") is None

    def test_get_by_names(self):
        cs = CropCandidateSet()
        result = cs.get_by_names(["top_left", "center"])
        assert len(result) == 2

    def test_names(self):
        cs = CropCandidateSet()
        assert len(cs.names) == 10

    def test_size(self):
        cs = CropCandidateSet()
        assert cs.size == 10

    def test_total_area(self):
        cs = CropCandidateSet()
        area = cs.total_area(["top_left"])
        assert abs(area - 0.25) < 1e-6
        area2 = cs.total_area(["top_left", "top_right"])
        assert abs(area2 - 0.5) < 1e-6

    def test_total_area_empty(self):
        cs = CropCandidateSet()
        assert cs.total_area([]) == 0.0

    def test_custom_candidates(self):
        custom = [CropCandidate("custom", 0, 0, 0.3, 0.3)]
        cs = CropCandidateSet(custom)
        assert cs.size == 1
        assert cs.get_by_name("custom") is not None
