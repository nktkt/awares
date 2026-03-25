"""Tests for trajectory generation."""

import json
import tempfile
from pathlib import Path

import pytest
from awares.data.labeling import ResolutionLabel
from awares.data.trajectory import Trajectory, TrajectoryBuilder


class TestTrajectory:
    def test_lr_trajectory(self):
        traj = Trajectory(
            question="What color is the car?",
            answer="Red",
            label=ResolutionLabel.LR,
        )
        assert not traj.is_tool_call
        messages = traj.to_messages()
        assert len(messages) == 3  # system, user, assistant
        assert messages[0]["role"] == "system"
        assert "Red" in messages[2]["content"]

    def test_hr_trajectory(self):
        traj = Trajectory(
            question="What text is shown?",
            answer="Hello World",
            label=ResolutionLabel.HR,
            crop_names=["top_left", "center"],
        )
        assert traj.is_tool_call
        messages = traj.to_messages()
        assert len(messages) == 5  # system, user, assistant(tool), user(crops), assistant(answer)
        assert "tool_call" in messages[2]["content"]
        assert "Hello World" in messages[4]["content"]

    def test_to_dict_roundtrip(self):
        traj = Trajectory(
            question="Q",
            answer="A",
            label=ResolutionLabel.HR,
            crop_names=["center"],
            image_path="/path/to/img.jpg",
            metadata={"key": "value"},
        )
        data = traj.to_dict()
        restored = Trajectory.from_dict(data)
        assert restored.question == traj.question
        assert restored.label == traj.label
        assert restored.crop_names == traj.crop_names
        assert restored.image_path == traj.image_path

    def test_save_and_load(self):
        traj = Trajectory(
            question="Q", answer="A", label=ResolutionLabel.LR,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "traj.json"
            traj.save(path)
            loaded = Trajectory.load(path)
            assert loaded.question == traj.question
            assert loaded.label == traj.label

    def test_from_dict_unknown_keys(self):
        data = {
            "question": "Q",
            "answer": "A",
            "label": "LR",
            "unknown_field": "ignored",
        }
        traj = Trajectory.from_dict(data)
        assert traj.question == "Q"


class TestTrajectoryBuilder:
    def test_build_lr(self):
        builder = TrajectoryBuilder()
        traj = builder.build_lr_trajectory("Q", "A")
        assert traj.label == ResolutionLabel.LR
        assert traj.crop_names == []

    def test_build_hr(self):
        builder = TrajectoryBuilder()
        traj = builder.build_hr_trajectory("Q", "A", ["top_left"])
        assert traj.label == ResolutionLabel.HR
        assert "top_left" in traj.crop_names

    def test_build_hr_invalid_crops(self):
        builder = TrajectoryBuilder()
        traj = builder.build_hr_trajectory("Q", "A", ["nonexistent"])
        assert traj.crop_names == ["full"]  # Fallback

    def test_save_and_load(self):
        builder = TrajectoryBuilder()
        trajs = [
            builder.build_lr_trajectory("Q1", "A1"),
            builder.build_hr_trajectory("Q2", "A2", ["center"]),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trajs.jsonl"
            count = builder.save_trajectories(trajs, path)
            assert count == 2
            loaded = builder.load_trajectories(path)
            assert len(loaded) == 2
            assert loaded[0].label == ResolutionLabel.LR
            assert loaded[1].label == ResolutionLabel.HR
