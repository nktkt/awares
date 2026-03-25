"""Crop extraction from images."""

from __future__ import annotations

import logging
from io import BytesIO

from PIL import Image

from awares.crops.candidates import CropCandidate, CropCandidateSet

logger = logging.getLogger(__name__)


class CropExtractor:
    """Extract and resize crop regions from images.

    Handles the mechanics of:
    1. Creating the low-resolution global view I_low
    2. Extracting high-resolution crops from the original image
    """

    def __init__(
        self,
        low_res_size: tuple[int, int] = (384, 384),
        high_res_size: tuple[int, int] = (768, 768),
        crop_set: CropCandidateSet | None = None,
    ):
        self.low_res_size = low_res_size
        self.high_res_size = high_res_size
        self.crop_set = crop_set or CropCandidateSet()

    def create_low_res(self, image: Image.Image) -> Image.Image:
        """Create the low-resolution global view I_low by downsampling."""
        return image.resize(self.low_res_size, Image.LANCZOS)

    def extract_crop(
        self,
        image: Image.Image,
        crop: CropCandidate,
        resize: bool = True,
    ) -> Image.Image:
        """Extract a single high-resolution crop from the original image.

        Args:
            image: Original full-resolution image.
            crop: The crop candidate to extract.
            resize: Whether to resize the crop to high_res_size.

        Returns:
            Cropped (and optionally resized) image.
        """
        box = crop.to_pixel_box(image.width, image.height)
        cropped = image.crop(box)
        if resize:
            cropped = cropped.resize(self.high_res_size, Image.LANCZOS)
        return cropped

    def extract_crops(
        self,
        image: Image.Image,
        crop_names: list[str],
        resize: bool = True,
    ) -> dict[str, Image.Image]:
        """Extract multiple crops by name.

        Args:
            image: Original full-resolution image.
            crop_names: List of crop candidate names to extract.
            resize: Whether to resize crops.

        Returns:
            Dict mapping crop name to extracted image.
        """
        result = {}
        for name in crop_names:
            crop = self.crop_set.get_by_name(name)
            if crop is None:
                logger.warning("Unknown crop name: %s", name)
                continue
            result[name] = self.extract_crop(image, crop, resize=resize)
        return result

    def extract_all_crops(
        self,
        image: Image.Image,
        resize: bool = True,
    ) -> dict[str, Image.Image]:
        """Extract all crop candidates from an image."""
        return self.extract_crops(
            image, [c.name for c in self.crop_set.candidates], resize=resize
        )

    @staticmethod
    def image_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
        """Convert PIL Image to bytes."""
        buffer = BytesIO()
        image.save(buffer, format=format)
        return buffer.getvalue()
