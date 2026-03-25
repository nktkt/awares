"""Reward functions for GRPO training.

Implements the paper's reward design (Equations 5-6):
    R(tau) = R_ans(a_hat, a*) - C_tool(C, y)

Answer reward: cosine similarity between sentence-transformer embeddings
Tool-use cost: asymmetric penalty for tool usage
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)


def compute_answer_reward(
    prediction: str,
    reference: str,
    model=None,
) -> float:
    """Compute answer reward using sentence-transformer cosine similarity.

    R_ans(a_hat, a*) = cosine_similarity(embed(a_hat), embed(a*))

    Args:
        prediction: Predicted answer.
        reference: Ground truth answer.
        model: Optional sentence-transformer model. If None, uses fallback.

    Returns:
        Reward value in [-1, 1].
    """
    if not prediction.strip() or not reference.strip():
        return 0.0

    if model is not None:
        embeddings = model.encode([prediction, reference], normalize_embeddings=True)
        similarity = float(np.dot(embeddings[0], embeddings[1]))
        return similarity

    # Fallback: simple token overlap (Jaccard similarity)
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    intersection = pred_tokens & ref_tokens
    union = pred_tokens | ref_tokens
    return len(intersection) / len(union)


def compute_tool_cost(
    crop_names: list[str],
    label: str,
    alpha_miss: float = 0.3,
    alpha_use: float = 0.05,
    lambda_cost: float = 0.1,
    crop_areas: dict[str, float] | None = None,
) -> float:
    """Compute the asymmetric tool-use cost.

    Implements Equation (6):
        C_tool(C, y) =
            alpha_miss           if y=HR and C=empty   (missed tool-call)
            alpha_use + lambda*||C||  if C != empty      (tool usage)
            0                    if y=LR and C=empty

    Where ||C|| is the total fraction of image area covered by selected crops.

    Args:
        crop_names: List of selected crop names (empty = no tool call).
        label: Ground truth label ("LR" or "HR").
        alpha_miss: Penalty for missing a needed crop request.
        alpha_use: Base penalty for using a tool call.
        lambda_cost: Per-crop area cost multiplier.
        crop_areas: Dict mapping crop name to its area fraction.

    Returns:
        Tool cost value >= 0.
    """
    used_tool = len(crop_names) > 0

    if not used_tool:
        if label == "HR":
            # Missed a needed crop request
            return alpha_miss
        else:
            # Correctly didn't use tool
            return 0.0
    else:
        # Tool was used: base cost + area-proportional cost
        if crop_areas:
            total_area = sum(crop_areas.get(name, 0.25) for name in crop_names)
        else:
            # Default: assume each crop covers 0.25 of the image
            total_area = len(crop_names) * 0.25
        return alpha_use + lambda_cost * total_area


class RewardFunction:
    """Complete reward function for GRPO trajectory evaluation.

    R(tau) = R_ans(a_hat, a*) - C_tool(C, y)
    """

    def __init__(
        self,
        alpha_miss: float = 0.3,
        alpha_use: float = 0.05,
        lambda_cost: float = 0.1,
        embedding_model=None,
    ):
        self.alpha_miss = alpha_miss
        self.alpha_use = alpha_use
        self.lambda_cost = lambda_cost
        self._embedding_model = None
        self._model_name = embedding_model

    @property
    def embedding_model(self):
        """Lazy-load the sentence-transformer model."""
        if self._embedding_model is None and self._model_name:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(self._model_name)
        return self._embedding_model

    def compute(
        self,
        prediction: str,
        reference: str,
        crop_names: list[str],
        label: str,
        crop_areas: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Compute the full trajectory reward.

        Args:
            prediction: Predicted answer.
            reference: Ground truth answer.
            crop_names: List of crops requested (empty = no tool call).
            label: Ground truth resolution label ("LR" or "HR").
            crop_areas: Optional dict of crop name to area.

        Returns:
            Dict with 'total', 'answer_reward', and 'tool_cost'.
        """
        r_ans = compute_answer_reward(prediction, reference, model=self.embedding_model)
        c_tool = compute_tool_cost(
            crop_names=crop_names,
            label=label,
            alpha_miss=self.alpha_miss,
            alpha_use=self.alpha_use,
            lambda_cost=self.lambda_cost,
            crop_areas=crop_areas,
        )
        return {
            "total": r_ans - c_tool,
            "answer_reward": r_ans,
            "tool_cost": c_tool,
        }

    def compute_advantage(
        self,
        rewards: list[float],
        epsilon: float = 1e-8,
    ) -> list[float]:
        """Compute group-relative advantages.

        Implements Equation (7):
            A_hat_i = (R(tau_i) - mu_G) / (sigma_G + epsilon)

        Args:
            rewards: List of trajectory rewards for one group.
            epsilon: Small constant for numerical stability.

        Returns:
            List of normalized advantages.
        """
        if len(rewards) < 2:
            return [0.0] * len(rewards)

        mu = sum(rewards) / len(rewards)
        variance = sum((r - mu) ** 2 for r in rewards) / len(rewards)
        sigma = math.sqrt(variance)

        return [(r - mu) / (sigma + epsilon) for r in rewards]
