"""Crop candidate system: definition, extraction, and IoU-based selection."""

from awares.crops.candidates import CropCandidate, CropCandidateSet, STANDARD_CROPS
from awares.crops.extraction import CropExtractor
from awares.crops.selection import CropSelector

__all__ = [
    "CropCandidate",
    "CropCandidateSet",
    "CropExtractor",
    "CropSelector",
    "STANDARD_CROPS",
]
