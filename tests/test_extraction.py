"""Tests for crop extraction."""

import pytest
from PIL import Image
from awares.crops.candidates import CropCandidate, CropCandidateSet
from awares.crops.extraction import CropExtractor


@pytest.fixture
def sample_image():
    return Image.new("RGB", (800, 600), color=(255, 0, 0))


class TestCropExtractor:
    def test_create_low_res(self, sample_image):
        extractor = CropExtractor(low_res_size=(384, 384))
        low_res = extractor.create_low_res(sample_image)
        assert low_res.size == (384, 384)

    def test_extract_crop(self, sample_image):
        extractor = CropExtractor(high_res_size=(256, 256))
        crop = CropCandidate("test", 0, 0, 0.5, 0.5)
        result = extractor.extract_crop(sample_image, crop)
        assert result.size == (256, 256)

    def test_extract_crop_no_resize(self, sample_image):
        extractor = CropExtractor()
        crop = CropCandidate("test", 0, 0, 0.5, 0.5)
        result = extractor.extract_crop(sample_image, crop, resize=False)
        assert result.size == (400, 300)  # Half of 800x600

    def test_extract_crops_by_name(self, sample_image):
        extractor = CropExtractor()
        result = extractor.extract_crops(sample_image, ["top_left", "center"])
        assert len(result) == 2
        assert "top_left" in result
        assert "center" in result

    def test_extract_unknown_crop(self, sample_image):
        extractor = CropExtractor()
        result = extractor.extract_crops(sample_image, ["nonexistent"])
        assert len(result) == 0

    def test_extract_all_crops(self, sample_image):
        extractor = CropExtractor()
        result = extractor.extract_all_crops(sample_image)
        assert len(result) == 10

    def test_image_to_bytes(self, sample_image):
        data = CropExtractor.image_to_bytes(sample_image)
        assert isinstance(data, bytes)
        assert len(data) > 0
