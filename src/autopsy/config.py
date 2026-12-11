"""Configuration for autopsy control plane, LanceDB storage, and Quail GPU execution."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_OMLX_DEFAULT_MODEL = "qwen4-35b-oq6e-mtp"
LOCAL_OMLX_DEFAULT_DEVICE = "apple-m5-pro-64gb"
LOCAL_OMLX_DEFAULT_URL = "http://127.0.0.1:8000"
LOCAL_OMLX_MODELS = ("qwen4-35b-oq6e-mtp", "inkling-2-mini-native")
LOCAL_APPLE_BACKENDS = ("splash", "omlx")
LOCAL_SPLASH_DEFAULT_CONCURRENCY = 4


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTOPSY_", env_file=".env", extra="ignore")

    # LanceDB storage root: local directory or s3://bucket/prefix
    storage_uri: str = str(Path.home() / ".autopsy")

    # Quail Server connection (Modal managed slot, remote GPU box, or local backend like splash/omlx)
    quail_endpoint: str | None = None
    quail_server_token: str | None = None
    quail_backend: str = "quail"
    quail_model: str = "qwen4-35b-a3b-fp8"
    quail_device: str = "h100-sxm"
    quail_max_tokens: int = 48
    omlx_base_url: str | None = None
    omlx_api_key: str | None = None
    splash_max_concurrent: int | None = None
    splash_model_dir: str | None = None
    splash_draft_model: str | None = None
    splash_cache_dir: str | None = None

    # Open-coding loop tuning
    rerun_debounce_s: float = 2.5
    auto_pilot_limit: int = 250
    large_dataset_threshold: int = 5000

    # Agent chat harness & optional model/thinking overrides
    # (ACP-first: auto, pi-acp, pi, opencode, gemini, codex-acp, claude-acp, custom AUTOPSY_ACP_HARNESSES, or plugins)
    agent_harness: str = "auto"
    agent_provider: str = "auto"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    agent_model: str | None = None
    agent_thinking: str | None = None
    pi_agent_dir: str | None = None
    acp_harnesses: str | None = None
    agent_entry_points: bool = False

    # Server
    host: str = "127.0.0.1"
    port: int = 8420
    api_token: str | None = None
    web_dist_dir: str | None = None


def connection_file(storage_uri: str) -> Path | None:
    if "://" in storage_uri:
        return None
    return Path(storage_uri).expanduser() / "quail_connection.json"


def load_saved_connection(cfg: Settings, *, force: bool = False) -> None:
    explicit = set(cfg.model_fields_set)
    if not force and (
        cfg.quail_endpoint
        or "quail_endpoint" in explicit
        or "quail_backend" in explicit
        or (cfg.quail_backend and cfg.quail_backend != "quail")
    ):
        return
    path = connection_file(cfg.storage_uri)
    if path is None or not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    if data.get("backend") and (force or "quail_backend" not in explicit):
        cfg.quail_backend = str(data["backend"]).strip()
    if data.get("endpoint") and (force or "quail_endpoint" not in explicit):
        cfg.quail_endpoint = str(data["endpoint"]).strip()
    if data.get("omlx_base_url") and (force or (not cfg.omlx_base_url and "omlx_base_url" not in explicit)):
        cfg.omlx_base_url = str(data["omlx_base_url"]).strip()
    if data.get("splash_max_concurrent") is not None and (
        force or (cfg.splash_max_concurrent is None and "splash_max_concurrent" not in explicit)
    ):
        try:
            cfg.splash_max_concurrent = int(data["splash_max_concurrent"])
        except (TypeError, ValueError):
            pass
    if data.get("token") and (force or (not cfg.quail_server_token and "quail_server_token" not in explicit)):
        cfg.quail_server_token = str(data["token"]).strip()
    if data.get("model") and (force or "quail_model" not in explicit):
        cfg.quail_model = str(data["model"]).strip()
    if data.get("device") and (force or "quail_device" not in explicit):
        cfg.quail_device = str(data["device"]).strip()


def save_connection(cfg: Settings) -> None:
    path = connection_file(cfg.storage_uri)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": cfg.quail_backend or "quail",
            "endpoint": cfg.quail_endpoint or "",
            "omlx_base_url": cfg.omlx_base_url or "",
            "splash_max_concurrent": cfg.splash_max_concurrent,
            "token": cfg.quail_server_token or "",
            "model": cfg.quail_model,
            "device": cfg.quail_device,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
    except Exception:
        pass


def clear_connection(cfg: Settings) -> None:
    path = connection_file(cfg.storage_uri)
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def get_settings() -> Settings:
    return Settings()
