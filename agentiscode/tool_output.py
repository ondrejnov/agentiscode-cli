"""Převod výstupu nástrojů na text pro ``--json`` výstup a telemetrii do Agentisu.

Claude vrací výsledek nástroje jako řetězec, seznam bloků nebo jeden blok. Bloky
``image`` / ``document`` nesou data v base64 (screenshot přečtený přes ``Read`` má
stovky KB). Jako text jsou k ničemu a nafukují ``--json`` výstup i aktivitu
v Agentisu, proto je nahradíme krátkým zástupcem typu ``[image image/jpeg, 210 KB]``.

Do Agentisu se navíc posílá nejvýš :data:`MAX_TELEMETRY_TOOL_OUTPUT` znaků
výstupu (začátek a konec, uprostřed značka o zkrácení) — velký ``cat`` nebo log
by jinak udělal totéž co obrázek.
"""

from __future__ import annotations

from typing import Any, List

#: Kolik znaků výstupu jednoho nástroje nejvýš odejde do Agentisu.
MAX_TELEMETRY_TOOL_OUTPUT = 32_000

_BINARY_BLOCK_TYPES = ("image", "document")


def _format_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.1f} MB"
    if n_bytes >= 1024:
        return f"{round(n_bytes / 1024)} KB"
    return f"{n_bytes} B"


def _binary_placeholder(block: dict) -> str | None:
    """Zástupce za blok s binárními daty (``image``, ``document``, base64 ``source``); jinak ``None``."""
    source = block.get("source")
    block_type = block.get("type")
    is_base64 = isinstance(source, dict) and source.get("type") == "base64"
    if block_type not in _BINARY_BLOCK_TYPES and not is_base64:
        return None
    label = block_type if isinstance(block_type, str) and block_type else "binary"
    details: List[str] = []
    if isinstance(source, dict):
        media_type = source.get("media_type")
        if isinstance(media_type, str) and media_type:
            details.append(media_type)
        data = source.get("data")
        if isinstance(data, str) and source.get("type") == "base64":
            details.append(_format_size(len(data) * 3 // 4))
        elif isinstance(source.get("url"), str):
            details.append(source["url"])
    return f"[{label} {', '.join(details)}]" if details else f"[{label}]"


def _block_to_text(item: Any) -> str:
    if isinstance(item, dict):
        if isinstance(item.get("text"), str):
            return item["text"]
        placeholder = _binary_placeholder(item)
        if placeholder is not None:
            return placeholder
    return str(item)


def stringify_tool_output(content: Any) -> str:
    """Sjednotí tvary výstupu nástroje (str / seznam bloků / blok) na text; binární bloky nahradí zástupcem."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_block_to_text(item) for item in content)
    if isinstance(content, dict):
        return _block_to_text(content)
    return str(content)


def clip_tool_output(text: str, max_len: int = MAX_TELEMETRY_TOOL_OUTPUT) -> str:
    """Zkrátí text na nejvýš ``max_len`` znaků: ponechá začátek (2/3) a konec (1/3), kde bývají chyby."""
    if len(text) <= max_len:
        return text
    marker = f"\n… [zkráceno agentiscode: {len(text) - max_len} z {len(text)} znaků] …\n"
    keep = max(max_len - len(marker), 0)
    head = keep * 2 // 3
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")
