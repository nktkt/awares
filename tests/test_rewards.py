"""Tests for reward functions."""

import pytest
from awares.training.rewards import (
    RewardFunction,
    compute_answer_reward,
    compute_tool_cost,
)


class TestComputeAnswerReward:
    def test_identical(self):
        r = compute_answer_reward("hello world", "hello world")
        assert r == 1.0

    def test_no_overlap(self):
        r = compute_answer_reward("abc", "xyz")
        assert r == 0.0

    def test_partial_overlap(self):
        r = compute_answer_reward("hello world foo", "hello world bar")
        assert 0 < r < 1

    def test_empty_prediction(self):
        r = compute_answer_reward("", "answer")
        assert r == 0.0

    def test_empty_both(self):
        r = compute_answer_reward("", "")
        assert r == 0.0


class TestComputeToolCost:
    def test_no_tool_lr(self):
        cost = compute_tool_cost([], "LR")
        assert cost == 0.0

    def test_missed_tool_hr(self):
        cost = compute_tool_cost([], "HR", alpha_miss=0.3)
        assert cost == 0.3

    def test_tool_used(self):
        cost = compute_tool_cost(["top_left"], "HR", alpha_use=0.05, lambda_cost=0.1)
        assert cost > 0.05

    def test_more_crops_more_cost(self):
        cost1 = compute_tool_cost(["top_left"], "HR")
        cost2 = compute_tool_cost(["top_left", "center"], "HR")
        assert cost2 > cost1

    def test_with_crop_areas(self):
        areas = {"top_left": 0.25, "full": 1.0}
        cost1 = compute_tool_cost(["top_left"], "HR", crop_areas=areas)
        cost2 = compute_tool_cost(["full"], "HR", crop_areas=areas)
        assert cost2 > cost1


class TestRewardFunction:
    def test_complete_reward(self):
        rf = RewardFunction(alpha_miss=0.3, alpha_use=0.05, lambda_cost=0.1)
        result = rf.compute(
            prediction="42",
            reference="42",
            crop_names=[],
            label="LR",
        )
        assert result["answer_reward"] == 1.0
        assert result["tool_cost"] == 0.0
        assert result["total"] == 1.0

    def test_missed_crop_penalty(self):
        rf = RewardFunction(alpha_miss=0.3)
        result = rf.compute(
            prediction="wrong",
            reference="42",
            crop_names=[],
            label="HR",
        )
        assert result["tool_cost"] == 0.3
        assert result["total"] < result["answer_reward"]

    def test_compute_advantage(self):
        rf = RewardFunction()
        rewards = [0.5, 0.8, 0.2, 0.6]
        advantages = rf.compute_advantage(rewards)
        assert len(advantages) == 4
        assert abs(sum(advantages)) < 1e-6  # Should sum to ~0

    def test_compute_advantage_single(self):
        rf = RewardFunction()
        advantages = rf.compute_advantage([0.5])
        assert advantages == [0.0]

    def test_compute_advantage_identical(self):
        rf = RewardFunction()
        advantages = rf.compute_advantage([0.5, 0.5, 0.5])
        assert all(abs(a) < 1e-6 for a in advantages)
