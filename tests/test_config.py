"""Tests for configuration."""

import tempfile
from pathlib import Path

import pytest
from awares.config import (
    AwaResConfig,
    CropConfig,
    DataConfig,
    GRPOConfig,
    InferenceConfig,
    SFTConfig,
)


class TestAwaResConfig:
    def test_defaults(self):
        config = AwaResConfig()
        assert config.crop.iou_threshold == 0.5
        assert config.grpo.group_size == 8
        assert config.sft.tool_call_weight == 2.0

    def test_save_and_load(self):
        config = AwaResConfig(
            grpo=GRPOConfig(group_size=16, alpha_miss=0.5),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.json"
            config.save(path)
            loaded = AwaResConfig.from_file(path)
            assert loaded.grpo.group_size == 16
            assert loaded.grpo.alpha_miss == 0.5

    def test_api_key_excluded(self):
        config = AwaResConfig(
            data=DataConfig(judge_api_key="secret"),
        )
        dumped = config.model_dump_json()
        assert "secret" not in dumped

    def test_validation(self):
        with pytest.raises(Exception):
            CropConfig(iou_threshold=-1.0)
        with pytest.raises(Exception):
            SFTConfig(learning_rate=-1.0)
        with pytest.raises(Exception):
            GRPOConfig(group_size=0)
