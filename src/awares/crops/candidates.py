"""Crop candidate definitions.

The paper defines a discrete crop candidate set C that includes:
- 4 quadrants (top-left, top-right, bottom-left, bottom-right)
- 1 center crop
- 4 merged half-image regions (top, bottom, left, right)
- 1 full-image

All coordinates are normalized to [0, 1] x [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CropCandidate:
    """A single crop candidate defined by normalized bounding box coordinates.

    Coordinates are in [0, 1] range: (x1, y1) is top-left, (x2, y2) is bottom-right.
    """

    name: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_pixel_box(self, img_width: int, img_height: int) -> tuple[int, int, int, int]:
        """Convert normalized coordinates to pixel coordinates (left, upper, right, lower)."""
        return (
            int(self.x1 * img_width),
            int(self.y1 * img_height),
            int(self.x2 * img_width),
            int(self.y2 * img_height),
        )

    def iou(self, other: CropCandidate) -> float:
        """Compute IoU with another crop candidate."""
        return compute_iou(
            (self.x1, self.y1, self.x2, self.y2),
            (other.x1, other.y1, other.x2, other.y2),
        )

    def iou_with_box(self, box: tuple[float, float, float, float]) -> float:
        """Compute IoU with a bounding box (x1, y1, x2, y2)."""
        return compute_iou(
            (self.x1, self.y1, self.x2, self.y2),
            box,
        )


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Union between two bounding boxes.

    Args:
        box_a: (x1, y1, x2, y2) in normalized coordinates.
        box_b: (x1, y1, x2, y2) in normalized coordinates.

    Returns:
        IoU value in [0, 1].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


# Standard crop candidate set from the paper
STANDARD_CROPS = [
    # 4 quadrants
    CropCandidate("top_left", 0.0, 0.0, 0.5, 0.5),
    CropCandidate("top_right", 0.5, 0.0, 1.0, 0.5),
    CropCandidate("bottom_left", 0.0, 0.5, 0.5, 1.0),
    CropCandidate("bottom_right", 0.5, 0.5, 1.0, 1.0),
    # Center crop
    CropCandidate("center", 0.25, 0.25, 0.75, 0.75),
    # 4 half-image regions
    CropCandidate("top_half", 0.0, 0.0, 1.0, 0.5),
    CropCandidate("bottom_half", 0.0, 0.5, 1.0, 1.0),
    CropCandidate("left_half", 0.0, 0.0, 0.5, 1.0),
    CropCandidate("right_half", 0.5, 0.0, 1.0, 1.0),
    # Full image
    CropCandidate("full", 0.0, 0.0, 1.0, 1.0),
]


class CropCandidateSet:
    """Manages the set of available crop candidates."""

    def __init__(self, candidates: list[CropCandidate] | None = None):
        self.candidates = candidates or list(STANDARD_CROPS)
        self._name_map = {c.name: c for c in self.candidates}

    def get_by_name(self, name: str) -> CropCandidate | None:
        return self._name_map.get(name)

    def get_by_names(self, names: list[str]) -> list[CropCandidate]:
        result = []
        for name in names:
            c = self._name_map.get(name)
            if c is not None:
                result.append(c)
        return result

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.candidates]

    @property
    def size(self) -> int:
        return len(self.candidates)

    def total_area(self, crop_names: list[str]) -> float:
        """Compute total fraction of image area covered by selected crops.

        This is ||C|| in the paper's cost function.
        """
        crops = self.get_by_names(crop_names)
        if not crops:
            return 0.0
        return sum(c.area for c in crops)
