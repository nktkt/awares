"""Tests for inference pipeline."""

import pytest
from PIL import Image
from awares.inference.pipeline import AwaResPipeline, InferenceResult


@pytest.fixture
def sample_image():
    return Image.new("RGB", (800, 600), color=(128, 128, 128))


class TestInferenceResult:
    def test_token_savings(self):
        result = InferenceResult(
            question="Q",
            answer="A",
            used_tool=False,
            num_visual_tokens=100,
            metadata={"full_res_tokens": 400},
        )
        assert result.token_savings_ratio == 0.25

    def test_token_savings_no_baseline(self):
        result = InferenceResult(
            question="Q",
            answer="A",
            used_tool=False,
            num_visual_tokens=100,
        )
        assert result.token_savings_ratio == 1.0


class TestAwaResPipeline:
    def test_run_no_model(self, sample_image):
        pipeline = AwaResPipeline()
        result = pipeline.run(sample_image, "What is this?")
        assert result.question == "What is this?"
        assert not result.used_tool
        assert result.num_turns == 1

    def test_run_with_direct_answer(self, sample_image):
        pipeline = AwaResPipeline()

        def generate_fn(messages, images):
            return "The answer is: a gray image"

        result = pipeline.run(sample_image, "What color?", generate_fn=generate_fn)
        assert not result.used_tool
        assert "gray" in result.answer

    def test_run_with_tool_call(self, sample_image):
        pipeline = AwaResPipeline()
        call_count = [0]

        def generate_fn(messages, images):
            call_count[0] += 1
            if call_count[0] == 1:
                return 'I need more detail. <tool_call>get_crops({"crops": ["top_left"]})</tool_call>'
            return "Based on the crops, the answer is: detailed text"

        result = pipeline.run(sample_image, "Read the text", generate_fn=generate_fn)
        assert result.used_tool
        assert result.crop_names == ["top_left"]
        assert result.num_turns == 2
        assert "detailed text" in result.answer

    def test_run_batch(self, sample_image):
        pipeline = AwaResPipeline()
        results = pipeline.run_batch(
            [sample_image, sample_image],
            ["Q1", "Q2"],
        )
        assert len(results) == 2

    def test_estimate_tokens(self):
        img = Image.new("RGB", (224, 224))
        tokens = AwaResPipeline._estimate_tokens(img)
        assert tokens == (224 // 14) * (224 // 14)
