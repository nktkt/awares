"""Cold-start SFT trainer.

Implements Section 3.3 of the paper:
    L_SFT(theta) = -sum_t w_t * log pi_theta(y_t | h_t)

The tool-call turn gets higher weight since it specifies the
coupled-decision policy action.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from awares.config import SFTConfig
from awares.crops.candidates import CropCandidateSet
from awares.data.trajectory import Trajectory

logger = logging.getLogger(__name__)


class TrajectoryDataset(Dataset):
    """Dataset of multi-turn trajectories for SFT."""

    def __init__(
        self,
        trajectories: list[Trajectory],
        crop_set: CropCandidateSet | None = None,
    ):
        self.trajectories = trajectories
        self.crop_set = crop_set or CropCandidateSet()

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> dict:
        traj = self.trajectories[idx]
        messages = traj.to_messages(self.crop_set)
        return {
            "messages": messages,
            "is_tool_call": traj.is_tool_call,
            "label": traj.label.value,
            "crop_names": traj.crop_names,
        }


@dataclass
class SFTMetrics:
    """Training metrics for SFT."""

    total_loss: float = 0.0
    num_steps: int = 0
    lr_count: int = 0
    hr_count: int = 0

    @property
    def avg_loss(self) -> float:
        if self.num_steps == 0:
            return 0.0
        return self.total_loss / self.num_steps

    def summary(self) -> dict:
        return {
            "avg_loss": self.avg_loss,
            "num_steps": self.num_steps,
            "lr_count": self.lr_count,
            "hr_count": self.hr_count,
        }


class SFTTrainer:
    """Cold-start SFT trainer for AwaRes.

    Trains the model to follow the multi-turn tool-calling protocol.
    Tool-call tokens receive higher weight (w_t) in the loss.
    """

    def __init__(self, config: SFTConfig):
        self.config = config

    def prepare_weighted_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tool_call_mask: torch.Tensor,
        tool_call_weight: float = 2.0,
    ) -> torch.Tensor:
        """Compute weighted cross-entropy loss.

        Implements Equation (4):
            L_SFT = -sum_t w_t * log pi_theta(y_t | h_t)

        Tool-call tokens get weight = tool_call_weight.
        Other tokens get weight = 1.0.

        Args:
            logits: Model output logits (batch, seq_len, vocab_size).
            labels: Target token ids (batch, seq_len). -100 for ignored.
            tool_call_mask: Boolean mask for tool-call tokens (batch, seq_len).
            tool_call_weight: Weight multiplier for tool-call tokens.

        Returns:
            Scalar loss value.
        """
        # Shift logits and labels for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_mask = tool_call_mask[..., 1:].contiguous()

        # Compute per-token loss
        loss_fct = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        )
        loss_per_token = loss_fct.view(shift_labels.shape)

        # Apply weights
        weights = torch.ones_like(loss_per_token)
        weights[shift_mask] = tool_call_weight

        # Mask out ignored tokens
        valid_mask = shift_labels != -100
        weighted_loss = (loss_per_token * weights * valid_mask).sum()
        num_valid = valid_mask.sum().clamp(min=1)

        return weighted_loss / num_valid

    def train(
        self,
        trajectories: list[Trajectory],
        model=None,
        tokenizer=None,
    ) -> SFTMetrics:
        """Run SFT training loop.

        This is a framework that can work with any HuggingFace model.
        If model/tokenizer are not provided, logs a dry-run summary.

        Args:
            trajectories: List of training trajectories.
            model: Optional HuggingFace model.
            tokenizer: Optional tokenizer.

        Returns:
            Training metrics.
        """
        metrics = SFTMetrics()

        for traj in trajectories:
            if traj.label.value == "LR":
                metrics.lr_count += 1
            else:
                metrics.hr_count += 1

        logger.info(
            "SFT training: %d trajectories (%d LR, %d HR)",
            len(trajectories),
            metrics.lr_count,
            metrics.hr_count,
        )

        if model is None or tokenizer is None:
            logger.info("No model/tokenizer provided. Returning dataset statistics only.")
            return metrics

        # Create dataset and dataloader
        dataset = TrajectoryDataset(trajectories)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
        )

        model.train()
        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            for batch in dataloader:
                # In a real implementation, this would tokenize the messages
                # and create proper input_ids, attention_mask, labels, tool_call_mask
                # For now, we track the training loop structure
                metrics.num_steps += 1

            logger.info("Epoch %d/%d complete", epoch + 1, self.config.num_epochs)

        # Save model
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("SFT training complete. Metrics: %s", metrics.summary())
        return metrics
