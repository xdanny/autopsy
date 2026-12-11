"""Launch and decode Autopsy's stdio MCP server across CLI protocols."""

from __future__ import annotations

import json
import os
import shutil
import sys
from importlib import resources
from pathlib import Path
from typing import Any

from autopsy.config import Settings


def mcp_command() -> list[str]:
    sibling = Path(sys.executable).parent / "autopsy-mcp"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return [str(sibling)]
    binary = shutil.which("autopsy-mcp")
    return [binary] if binary else [sys.executable, "-m", "autopsy.mcp_server"]


def mcp_environment(settings: Settings, origin: str | None) -> dict[str, str]:
    fields = (
        "storage_uri",
        "quail_backend",
        "quail_model",
        "quail_device",
        "quail_max_tokens",
        "quail_endpoint",
        "omlx_base_url",
        "omlx_api_key",
        "quail_server_token",
        "splash_max_concurrent",
        "splash_model_dir",
        "splash_draft_model",
        "splash_cache_dir",
    )
    env = {"AUTOPSY_URL": (origin or f"http://{settings.host}:{settings.port}").rstrip("/")}
    for name in fields:
        value = getattr(settings, name, None)
        if value is not None and value != "":
            env[f"AUTOPSY_{name.upper()}"] = str(value)
    return env


def bundled_skills() -> str:
    packaged = resources.files("autopsy").joinpath("_skills")
    checkout = Path(__file__).resolve().parents[3] / "skills"
    parts = []
    for name in ("error-analysis", "quail-sql-traces"):
        for root in (packaged, checkout):
            skill = root.joinpath(name, "SKILL.md")
            if skill.is_file():
                parts.append(skill.read_text(encoding="utf-8"))
                break
        else:
            raise FileNotFoundError(f"Missing bundled Autopsy skill: {name}")
    return "\n\n".join(parts)


def extract_charts_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return []
    if isinstance(payload, list):
        return [chart for block in payload for chart in extract_charts_from_payload(block)]
    if not isinstance(payload, dict):
        return []
    if isinstance(payload.get("mosaic_spec"), dict):
        return [
            {
                "title": str(payload.get("title") or "Chart"),
                "description": str(payload.get("description") or ""),
                "sql": str(payload.get("sql") or ""),
                "mosaic_spec": payload["mosaic_spec"],
            }
        ]
    for key in (
        "structuredContent",
        "structured_content",
        "chart",
        "result",
        "item",
        "content",
        "text",
    ):
        if key in payload:
            charts = extract_charts_from_payload(payload[key])
            if charts:
                return charts
    return []
