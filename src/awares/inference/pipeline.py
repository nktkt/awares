"""Multi-turn inference pipeline for AwaRes.

Implements the spatial-on-demand inference:
1. Process low-resolution global view
2. If model emits a tool call, extract crops from original image
3. Append crops and generate final answer
4. KV-cache is reused across turns
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from awares.config import InferenceConfig
from awares.crops.candidates import CropCandidateSet
from awares.crops.extraction import CropExtractor
from awares.data.trajectory import SYSTEM_PROMPT, TOOL_RESPONSE_TEMPLATE
from awares.inference.tool_parser import ToolCallParser

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Result from a single inference run."""

    question: str
    answer: str
    used_tool: bool
    crop_names: list[str] = field(default_factory=list)
    num_visual_tokens: int = 0
    num_turns: int = 1
    metadata: dict = field(default_factory=dict)

    @property
    def token_savings_ratio(self) -> float:
        """Ratio of tokens used vs full high-res tokens.

        Lower is better. 1.0 means same as full high-res.
        """
        full_tokens = self.metadata.get("full_res_tokens", 0)
        if full_tokens == 0:
            return 1.0
        return self.num_visual_tokens / full_tokens


class AwaResPipeline:
    """End-to-end inference pipeline for AwaRes.

    Handles the multi-turn interaction:
    Turn 1: Low-res image + question → model decides (answer or tool call)
    Turn 2 (optional): High-res crops → final answer
    """

    def __init__(
        self,
        config: InferenceConfig | None = None,
        crop_set: CropCandidateSet | None = None,
        low_res_size: tuple[int, int] = (384, 384),
        high_res_size: tuple[int, int] = (768, 768),
    ):
        self.config = config or InferenceConfig()
        self.crop_set = crop_set or CropCandidateSet()
        self.extractor = CropExtractor(
            low_res_size=low_res_size,
            high_res_size=high_res_size,
            crop_set=self.crop_set,
        )
        self.parser = ToolCallParser(self.crop_set)
        self._model = None
        self._tokenizer = None

    def load_model(self, model_path: str | None = None) -> None:
        """Load the trained model and tokenizer.

        Args:
            model_path: Path to the trained model. Uses config if None.
        """
        path = model_path or self.config.model_path
        logger.info("Loading model from: %s", path)
        # Model loading would go here with transformers
        # self._model = AutoModelForCausalLM.from_pretrained(path)
        # self._tokenizer = AutoTokenizer.from_pretrained(path)
        logger.info("Model loaded (placeholder)")

    def run(
        self,
        image: Image.Image,
        question: str,
        generate_fn=None,
    ) -> InferenceResult:
        """Run multi-turn inference on an image+question.

        Args:
            image: Original full-resolution image.
            question: The visual question.
            generate_fn: Optional function(messages, images) -> str for generation.
                         If None, returns a placeholder result.

        Returns:
            InferenceResult with answer and tool usage info.
        """
        # Create low-resolution view
        low_res = self.extractor.create_low_res(image)

        # Build system prompt
        system_msg = SYSTEM_PROMPT.format(crop_names=", ".join(self.crop_set.names))

        # Turn 1: Low-res + question
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": f"[Low-resolution image]\n\nQuestion: {question}"},
        ]

        if generate_fn is None:
            return InferenceResult(
                question=question,
                answer="[Model not loaded - placeholder]",
                used_tool=False,
                num_visual_tokens=self._estimate_tokens(low_res),
                num_turns=1,
            )

        # Generate first turn
        first_response = generate_fn(messages, [low_res])

        # Check for tool call
        crop_names = self.parser.parse(first_response)

        if not crop_names:
            # Direct answer - no tool call
            answer = self.parser.extract_answer(first_response)
            return InferenceResult(
                question=question,
                answer=answer,
                used_tool=False,
                num_visual_tokens=self._estimate_tokens(low_res),
                num_turns=1,
            )

        # Tool call detected - extract crops
        messages.append({"role": "assistant", "content": first_response})

        crop_images = self.extractor.extract_crops(image, crop_names)
        tool_response = TOOL_RESPONSE_TEMPLATE.format(
            crop_names=", ".join(crop_names)
        )
        messages.append({"role": "user", "content": tool_response})

        # Turn 2: Generate with crops
        all_images = [low_res] + list(crop_images.values())
        second_response = generate_fn(messages, all_images)
        answer = self.parser.extract_answer(second_response)

        # Estimate tokens
        total_tokens = self._estimate_tokens(low_res)
        for crop_img in crop_images.values():
            total_tokens += self._estimate_tokens(crop_img)

        return InferenceResult(
            question=question,
            answer=answer,
            used_tool=True,
            crop_names=crop_names,
            num_visual_tokens=total_tokens,
            num_turns=2,
            metadata={
                "first_response": first_response,
                "num_crops": len(crop_names),
                "crop_area": self.crop_set.total_area(crop_names),
            },
        )

    def run_batch(
        self,
        images: list[Image.Image],
        questions: list[str],
        generate_fn=None,
    ) -> list[InferenceResult]:
        """Run inference on a batch of image+question pairs."""
        return [
            self.run(img, q, generate_fn)
            for img, q in zip(images, questions)
        ]

    @staticmethod
    def _estimate_tokens(image: Image.Image) -> int:
        """Estimate the number of visual tokens for an image.

        Uses a simple heuristic: (H/14) * (W/14) based on
        typical VLM patch sizes.
        """
        h, w = image.size[1], image.size[0]
        return (h // 14) * (w // 14)
