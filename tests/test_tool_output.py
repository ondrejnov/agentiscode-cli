from __future__ import annotations

import base64
from typing import Any

from agentiscode.activity_mapper import ClaudeActivityMapper
from agentiscode.core import _ClaudeTranslator as ClaudeTranslator
from agentiscode.runners.claude import ClaudeEvent
from agentiscode.tool_output import (
    MAX_TELEMETRY_TOOL_OUTPUT,
    clip_tool_output,
    stringify_tool_output,
)

JPEG = base64.b64encode(b"\xff\xd8" + b"x" * 300_000).decode()
IMAGE_BLOCK = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": JPEG}}


def _event(event_type: str, data: dict[str, Any]) -> Any:
    return type("Event", (), {"type": event_type, "data": data})()


def test_image_block_becomes_placeholder() -> None:
    assert stringify_tool_output([IMAGE_BLOCK]) == "[image image/jpeg, 293 KB]"
    assert stringify_tool_output(IMAGE_BLOCK) == "[image image/jpeg, 293 KB]"


def test_text_and_image_blocks_are_joined_without_base64() -> None:
    out = stringify_tool_output([{"type": "text", "text": "crop 3"}, IMAGE_BLOCK])
    assert out == "crop 3\n[image image/jpeg, 293 KB]"
    assert JPEG[:50] not in out


def test_document_and_unknown_binary_blocks() -> None:
    pdf = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "QUJD"}}
    assert stringify_tool_output([pdf]) == "[document application/pdf, 3 B]"
    other = {"type": "blob", "source": {"type": "base64", "data": "QUJD"}}
    assert stringify_tool_output([other]) == "[blob 3 B]"
    assert stringify_tool_output([{"type": "image", "source": {"type": "url", "url": "https://x/y.png"}}]) == "[image https://x/y.png]"
    assert stringify_tool_output([{"type": "image"}]) == "[image]"


def test_plain_shapes_are_unchanged() -> None:
    assert stringify_tool_output(None) == ""
    assert stringify_tool_output("data") == "data"
    assert stringify_tool_output({"text": "t"}) == "t"
    assert stringify_tool_output([{"type": "tool_reference", "name": "x"}]) == "{'type': 'tool_reference', 'name': 'x'}"


def test_clip_keeps_head_and_tail_within_limit() -> None:
    assert clip_tool_output("abc", 10) == "abc"
    text = "H" * 50_000 + "T" * 50_000
    clipped = clip_tool_output(text)
    assert len(clipped) == MAX_TELEMETRY_TOOL_OUTPUT
    assert clipped.startswith("H") and clipped.endswith("T")
    assert "zkráceno agentiscode" in clipped and "100000 znaků" in clipped


def test_json_output_translator_drops_base64() -> None:
    events = ClaudeTranslator()(ClaudeEvent("tool_result", {"tool_use_id": "t1", "content": [IMAGE_BLOCK], "is_error": False}))
    assert events[0].data["output"] == "[image image/jpeg, 293 KB]"


def test_json_output_is_not_clipped() -> None:
    long = "x" * (MAX_TELEMETRY_TOOL_OUTPUT * 2)
    events = ClaudeTranslator()(ClaudeEvent("tool_result", {"tool_use_id": "t1", "content": long, "is_error": False}))
    assert events[0].data["output"] == long


def test_mapper_sends_placeholder_and_clips_output_and_error() -> None:
    mapper = ClaudeActivityMapper(prompt="x")
    mapper.consume(_event("tool_use", {"id": "img", "name": "Read", "input": {"file_path": "/tmp/a.jpg"}}))
    mapper.consume(_event("tool_result", {"tool_use_id": "img", "content": [IMAGE_BLOCK], "is_error": False}))
    mapper.consume(_event("tool_use", {"id": "big", "name": "Bash", "input": {"command": "cat log"}}))
    mapper.consume(_event("tool_result", {"tool_use_id": "big", "content": "y" * 200_000, "is_error": False}))
    mapper.consume(_event("tool_use", {"id": "err", "name": "Bash", "input": {"command": "make"}}))
    mapper.consume(_event("tool_result", {"tool_use_id": "err", "content": "e" * 200_000, "is_error": True}))

    states = {p["callID"]: p["state"] for m in mapper.snapshot() for p in m["parts"] if p.get("type") == "tool"}
    assert states["img"]["output"] == "[image image/jpeg, 293 KB]"
    assert len(states["big"]["output"]) == MAX_TELEMETRY_TOOL_OUTPUT
    assert len(states["err"]["error"]) == MAX_TELEMETRY_TOOL_OUTPUT
