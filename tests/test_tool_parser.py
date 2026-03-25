"""Tests for tool call parsing."""

import pytest
from awares.inference.tool_parser import ToolCallParser


class TestToolCallParser:
    def test_parse_valid(self):
        parser = ToolCallParser()
        text = 'I need detail. <tool_call>get_crops({"crops": ["top_left", "center"]})</tool_call>'
        result = parser.parse(text)
        assert result == ["top_left", "center"]

    def test_parse_no_tool_call(self):
        parser = ToolCallParser()
        text = "The answer is 42."
        result = parser.parse(text)
        assert result == []

    def test_parse_invalid_json(self):
        parser = ToolCallParser()
        text = "<tool_call>get_crops(invalid json)</tool_call>"
        result = parser.parse(text)
        assert result == []

    def test_parse_unknown_crop(self):
        parser = ToolCallParser()
        text = '<tool_call>get_crops({"crops": ["unknown_crop"]})</tool_call>'
        result = parser.parse(text)
        assert result == []

    def test_parse_mixed_valid_invalid(self):
        parser = ToolCallParser()
        text = '<tool_call>get_crops({"crops": ["top_left", "unknown"]})</tool_call>'
        result = parser.parse(text)
        assert result == ["top_left"]

    def test_has_tool_call(self):
        parser = ToolCallParser()
        assert parser.has_tool_call('<tool_call>get_crops({"crops": []})</tool_call>')
        assert not parser.has_tool_call("No tool call here")

    def test_extract_answer(self):
        parser = ToolCallParser()
        text = "Based on the crops, the answer is: 42"
        assert parser.extract_answer(text) == "42"

    def test_extract_answer_with_tool_call(self):
        parser = ToolCallParser()
        text = '<tool_call>get_crops({"crops": ["top_left"]})</tool_call> The answer is: red'
        answer = parser.extract_answer(text)
        assert "red" in answer

    def test_format_tool_call(self):
        parser = ToolCallParser()
        result = parser.format_tool_call(["top_left", "center"])
        assert "<tool_call>" in result
        assert "top_left" in result
        assert "center" in result

    def test_roundtrip(self):
        parser = ToolCallParser()
        original = ["top_left", "bottom_right"]
        formatted = parser.format_tool_call(original)
        parsed = parser.parse(formatted)
        assert parsed == original
