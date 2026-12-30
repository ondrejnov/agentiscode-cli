from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tool_starts: test používá čtečku startů nástrojů OpenCode")


@pytest.fixture(autouse=True)
def _no_opencode_tool_starts(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Druhý proces (`opencode api GET /api/event`) by se pletl do falešných subprocessů."""
    if request.node.get_closest_marker("tool_starts") is None:
        monkeypatch.setattr("agentiscode.runners.opencode._ToolStartWatcher.ensure_running", lambda self: None)
