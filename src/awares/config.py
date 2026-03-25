"""Configuration for AwaRes pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class CropConfig(BaseModel):
    """Configuration for the crop candidate set."""

    low_res_size: tuple[int, int] = Field(default=(384, 384), description="Low-resolution image size (H, W)")
    high_res_size: tuple[int, int] = Field(default=(768, 768), description="High-resolution crop size (H, W)")
    iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="IoU threshold for crop target selection")
    candidate_type: Literal["standard", "quadrants_only"] = Field(
        default="standard", description="Type of crop candidate set"
    )


class DataConfig(BaseModel):
    """Configuration for data curation pipeline."""

    judge_model: str = Field(default="gpt-4o", description="LLM judge model for resolution sufficiency")
    judge_api_key: str | None = Field(default=None, exclude=True, description="API key for judge")
    judge_api_base: str | None = Field(default=None, description="API base URL for judge")
    grounding_model: str = Field(default="gpt-4o", description="Oracle grounding model")
    grounding_api_key: str | None = Field(default=None, exclude=True, description="API key for grounding model")
    grounding_api_base: str | None = Field(default=None, description="API base URL for grounding model")
    output_dir: Path = Field(default=Path("data/curated"), description="Output directory for curated data")
    max_workers: int = Field(default=4, ge=1, description="Parallel workers for data curation")


class SFTConfig(BaseModel):
    """Configuration for cold-start SFT training."""

    model_name: str = Field(default="Qwen/Qwen2.5-VL-7B-Instruct", description="Base VLM model")
    learning_rate: float = Field(default=4e-5, gt=0, description="Learning rate")
    batch_size: int = Field(default=8, ge=1, description="Training batch size")
    num_epochs: int = Field(default=3, ge=1, description="Number of training epochs")
    warmup_ratio: float = Field(default=0.03, ge=0.0, description="Warmup ratio")
    tool_call_weight: float = Field(default=2.0, ge=1.0, description="Weight multiplier for tool-call tokens")
    max_seq_length: int = Field(default=4096, ge=128, description="Maximum sequence length")
    output_dir: Path = Field(default=Path("checkpoints/sft"), description="SFT model output directory")


class GRPOConfig(BaseModel):
    """Configuration for multi-turn GRPO training."""

    group_size: int = Field(default=8, ge=2, description="Number of rollout trajectories per prompt (G)")
    alpha_miss: float = Field(default=0.3, ge=0.0, description="Penalty for missing a needed crop request")
    alpha_use: float = Field(default=0.05, ge=0.0, description="Base penalty for using a tool call")
    lambda_cost: float = Field(default=0.1, ge=0.0, description="Per-crop area cost multiplier")
    kl_coeff: float = Field(default=0.01, ge=0.0, description="KL divergence coefficient vs reference policy")
    clip_epsilon: float = Field(default=0.2, ge=0.0, description="PPO-style clipping epsilon")
    learning_rate: float = Field(default=1e-5, gt=0, description="GRPO learning rate")
    num_epochs: int = Field(default=2, ge=1, description="Number of GRPO epochs")
    batch_size: int = Field(default=4, ge=1, description="GRPO batch size")
    temperature: float = Field(default=0.7, gt=0.0, description="Sampling temperature for rollouts")
    output_dir: Path = Field(default=Path("checkpoints/grpo"), description="GRPO model output directory")


class InferenceConfig(BaseModel):
    """Configuration for inference."""

    model_path: str = Field(default="checkpoints/grpo", description="Path to trained model")
    max_new_tokens: int = Field(default=512, ge=1, description="Maximum new tokens to generate")
    temperature: float = Field(default=0.0, ge=0.0, description="Sampling temperature")
    device: str = Field(default="auto", description="Device for inference")


class AwaResConfig(BaseModel):
    """Top-level configuration."""

    crop: CropConfig = Field(default_factory=CropConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    sft: SFTConfig = Field(default_factory=SFTConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    @classmethod
    def from_file(cls, path: Path) -> AwaResConfig:
        import json

        with open(path) as f:
            return cls.model_validate(json.load(f))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=2))
