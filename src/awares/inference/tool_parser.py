"""Parse tool calls from model output.

Extracts crop requests from the model's first-turn output.
The model emits structured tool calls like:
    <tool_call>get_crops({"crops": ["top_left", "center"]})</tool_call>
"""

from __future__ import annotations

import json
import logging
import re

from awares.crops.candidates import CropCandidateSet

logger = logging.getLogger(__name__)


class ToolCallParser:
    """Parse tool calls from model-generated text."""

    # Pattern to match tool calls
    TOOL_CALL_PATTERN = re.compile(
        r'<tool_call>\s*get_crops\s*\(\s*(\{.*?\})\s*\)\s*</tool_call>',
        re.DOTALL,
    )

    def __init__(self, crop_set: CropCandidateSet | None = None):
        self.crop_set = crop_set or CropCandidateSet()

    def parse(self, text: str) -> list[str]:
        """Parse crop names from model output text.

        Args:
            text: Model-generated text that may contain a tool call.

        Returns:
            List of valid crop names, empty if no tool call found.
        """
        match = self.TOOL_CALL_PATTERN.search(text)
        if not match:
            return []

        try:
            args = json.loads(match.group(1))
            crop_names = args.get("crops", [])
            if not isinstance(crop_names, list):
                return []

            # Validate crop names
            valid_names = []
            for name in crop_names:
                if not isinstance(name, str):
                    continue
                if self.crop_set.get_by_name(name) is not None:
                    valid_names.append(name)
                else:
                    logger.warning("Unknown crop name in tool call: %s", name)

            return valid_names
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("Failed to parse tool call arguments: %s", e)
            return []

    def has_tool_call(self, text: str) -> bool:
        """Check if text contains a tool call."""
        return bool(self.TOOL_CALL_PATTERN.search(text))

    def extract_answer(self, text: str) -> str:
        """Extract the answer from model output, removing tool call markup."""
        # Remove tool call if present
        cleaned = self.TOOL_CALL_PATTERN.sub("", text).strip()

        # Look for common answer patterns
        for prefix in ["the answer is:", "answer:", "based on"]:
            idx = cleaned.lower().find(prefix)
            if idx != -1:
                answer = cleaned[idx + len(prefix):].strip()
                if answer:
                    return answer

        return cleaned

    def format_tool_call(self, crop_names: list[str]) -> str:
        """Format a tool call string from crop names."""
        args = json.dumps({"crops": crop_names})
        return f"<tool_call>get_crops({args})</tool_call>"
