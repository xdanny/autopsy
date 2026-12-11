"""Select harnesses and bind native sessions to their owning dataset."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import ExitStack, aclosing
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary, WeakValueDictionary, finalize

from autopsy.agents.base import AgentHarnessError, BaseAgentHarness, HarnessChatRequest
from autopsy.agents.context import storage_state_root
from autopsy.agents.mcp import mcp_command
from autopsy.agents.registry import AgentHarnessRegistry, default_registry
from autopsy.config import Settings
from autopsy.loop import ErrorAnalysisLoop
from autopsy.store import DatasetStore


@dataclass(frozen=True)
class PreparedChatTurn:
    harness: BaseAgentHarness
    harness_id: str
    request: HarnessChatRequest
    session_key: str | None
    is_new_session: bool
    lock: asyncio.Lock


_BUSY = "A chat turn is already running for this session."


class AgentManager:
    def __init__(
        self,
        settings: Settings,
        loop: ErrorAnalysisLoop | None = None,
        registry: AgentHarnessRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.loop = loop
        self.registry = (
            registry
            if registry is not None
            else default_registry(load_entry_points=getattr(settings, "agent_entry_points", False))
        )
        self._instances: dict[str, BaseAgentHarness] = {}
        self._revision = self.registry.revision
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._pending: WeakValueDictionary[str, PreparedChatTurn] = WeakValueDictionary()
        self._state_root = storage_state_root(settings)
        self._path = self._state_root / "_agent_sessions.json"
        self._leases: WeakKeyDictionary[asyncio.Lock, ExitStack] = WeakKeyDictionary()

    def _claim_session(self, sid: str, lock: asyncio.Lock) -> None:
        """Reserve a native session across server workers until the streaming turn exits."""
        directory = self._state_root / "_agent_state" / "locks"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        handle = (directory / hashlib.sha256(sid.encode()).hexdigest()).open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise AgentHarnessError(_BUSY, status_code=409) from exc
        except BaseException:
            handle.close()
            raise
        stack = self._leases.get(lock)
        if stack is None:
            stack = self._leases[lock] = ExitStack()
            # A prepared response may be discarded before its iterator is ever opened.
            finalize(lock, stack.close)
        stack.enter_context(handle)

    def _instance(self, hid: str) -> BaseAgentHarness:
        if self._revision != self.registry.revision:
            self._instances.clear()
            self._revision = self.registry.revision
        if hid not in self._instances:
            self._instances[hid] = self.registry.create(hid, self.settings, self.loop)
        return self._instances[hid]

    def resolve_harness_id(self, requested: str | None = None) -> str:
        hid = requested or getattr(self.settings, "agent_harness", "auto")
        if hid != "auto":
            status = self._instance(hid).status()
            if not status.available:
                raise AgentHarnessError(status.reason or f"{hid} is unavailable.", status_code=503)
            return hid
        ids = dict.fromkeys((*self.registry.DEFAULT_AUTO_ORDER, *self.registry.ids()))
        for candidate in ids:
            if self.registry.has(candidate) and self._instance(candidate).status().available:
                return candidate
        raise AgentHarnessError("No agent harness is available.", status_code=503)

    def get_harness(self, harness_id: str | None = None) -> BaseAgentHarness:
        return self._instance(self.resolve_harness_id(harness_id))

    def status(self) -> dict[str, Any]:
        statuses = [self._instance(hid).status() for hid in self.registry.ids()]
        try:
            active = self.resolve_harness_id()
        except AgentHarnessError:
            active = None
        claude = shutil.which("claude")
        launch = mcp_command()
        return {
            "claude_cli_available": bool(claude),
            "claude_path": claude,
            "mcp_available": bool(shutil.which("autopsy-mcp")),
            "mcp_launch_available": len(launch) == 1
            or bool(sys.executable and find_spec("autopsy.mcp_server")),
            "default_harness": getattr(self.settings, "agent_harness", "auto"),
            "active_harness": active,
            "agent_model": getattr(self.settings, "agent_model", None),
            "agent_thinking": getattr(self.settings, "agent_thinking", None),
            "any_available": any(s.available for s in statuses),
            "harnesses": [s.to_dict() for s in statuses],
        }

    async def list_models(self, harness_id: str | None = None) -> dict[str, Any]:
        hid = self.resolve_harness_id(harness_id)
        harness = self._instance(hid)
        models, error = await harness.list_models()
        return {
            "harness": hid,
            "display_name": harness.display_name,
            "models": [m.to_dict() for m in models],
            "error": error,
        }

    def _bindings(self) -> dict[str, dict[str, Any]]:
        try:
            bindings = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(bindings, dict) or not all(
                isinstance(v, dict) for v in bindings.values()
            ):
                raise ValueError("Invalid bindings")
            return bindings
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise AgentHarnessError("Cannot read agent session bindings.", status_code=500) from exc

    @staticmethod
    def _verify_legacy_claude_dataset(session_id: str, dataset: str) -> None:
        """Fail-closed check: legacy Claude adoption requires user-message markers proving single-dataset ownership."""
        claude_projects = Path.home() / ".claude" / "projects"
        if not claude_projects.is_dir():
            raise AgentHarnessError(
                "Unknown or unverified legacy session for this dataset.", status_code=409
            )
        needle = f"{session_id}.jsonl"
        marker = re.compile(r"\[autopsy context:\s*dataset='([^']+)'")
        transcripts = list(claude_projects.rglob(needle))
        if not transcripts:
            raise AgentHarnessError(
                "Unknown or unverified legacy session for this dataset.", status_code=409
            )
        found_datasets: set[str] = set()
        for transcript in transcripts:
            try:
                with transcript.open("r", encoding="utf-8", errors="replace") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except ValueError:
                            raise AgentHarnessError(
                                "Unknown or unverified legacy session for this dataset.",
                                status_code=409,
                            )
                        if not isinstance(entry, dict) or entry.get("type") != "user":
                            continue
                        msg = entry.get("message")
                        if not isinstance(msg, dict) or msg.get("role") != "user":
                            continue
                        content = msg.get("content")
                        texts: list[str] = []
                        if isinstance(content, str):
                            texts.append(content)
                        elif isinstance(content, list):
                            for blk in content:
                                if isinstance(blk, dict) and blk.get("type") == "text":
                                    txt = blk.get("text")
                                    if isinstance(txt, str):
                                        texts.append(txt)
                        for txt in texts:
                            for m in marker.finditer(txt):
                                found_datasets.add(m.group(1))
            except OSError as exc:
                raise AgentHarnessError(
                    "Unknown or unverified legacy session for this dataset.", status_code=409
                ) from exc
        if found_datasets != {dataset}:
            raise AgentHarnessError(
                "Unknown or unverified legacy session for this dataset.", status_code=409
            )

    @staticmethod
    def _check_owner(binding: dict[str, Any] | None, dataset: str, hid: str) -> None:
        if binding is not None and (binding.get("dataset"), binding.get("harness_id")) != (
            dataset,
            hid,
        ):
            raise AgentHarnessError(
                "Session belongs to a different dataset or harness.", status_code=409
            )

    def _save_binding(self, sid: str, dataset: str, turn: PreparedChatTurn) -> None:
        record = {
            "session_id": sid,
            "dataset": dataset,
            "harness_id": turn.harness_id,
            "model": turn.request.model,
            "provider": turn.request.provider,
        }
        path = self._path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lockfile:
            fcntl.flock(lockfile, fcntl.LOCK_EX)
            bindings = self._bindings()
            self._check_owner(bindings.get(sid), dataset, turn.harness_id)
            if bindings.get(sid) == record:
                return
            bindings[sid] = record
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    json.dump(bindings, out)
                    out.flush()
                    os.replace(temp, path)
                finally:
                    temp.unlink(missing_ok=True)

    async def prepare_chat(
        self,
        store: DatasetStore,
        *,
        message: str,
        harness: str | None = None,
        session_id: str | None = None,
        panel_path: str | None = None,
        server_origin: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        thinking: str | None = None,
    ) -> PreparedChatTurn:
        binding = self._bindings().get(session_id) if session_id is not None else None
        if harness is None and session_id is not None:
            if binding is not None and binding.get("harness_id"):
                hid = self.resolve_harness_id(str(binding["harness_id"]))
            elif self.registry.has("claude") and self._instance("claude").status().available:
                hid = "claude"
            else:
                hid = self.resolve_harness_id(None)
        else:
            hid = self.resolve_harness_id(harness)
        key = None
        lock = asyncio.Lock()
        if session_id is not None:
            if hid in {"pi", "claude", "codex"} and not re.fullmatch(
                r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,255}", session_id
            ):
                raise AgentHarnessError("Invalid session ID.", status_code=409)
            self._check_owner(binding, store.slug, hid)
            if binding is None:
                if hid != "claude":
                    raise AgentHarnessError("Unknown session for this harness.", status_code=409)
                self._verify_legacy_claude_dataset(session_id, store.slug)
            key = f"{hid}:{session_id}"
            existing = self._locks.get(key)
            if (existing and existing.locked()) or key in self._pending:
                raise AgentHarnessError(_BUSY, status_code=409)
            if binding:
                if not model or model == binding.get("model"):
                    provider = provider or binding.get("provider")
                model = model or binding.get("model")
        try:
            is_default = hid == self.resolve_harness_id()
        except AgentHarnessError:
            is_default = False
        if is_default:
            model = model or getattr(self.settings, "agent_model", None)
            thinking = thinking or getattr(self.settings, "agent_thinking", None)
        req = HarnessChatRequest(
            message,
            session_id,
            panel_path,
            server_origin,
            model,
            provider,
            thinking,
            session_id is None,
        )
        turn = PreparedChatTurn(self._instance(hid), hid, req, key, session_id is None, lock)
        if key:
            self._claim_session(session_id, lock)
            self._locks[key] = lock
            self._pending[key] = turn
        return turn

    async def stream_prepared(
        self, store: DatasetStore, prepared: PreparedChatTurn
    ) -> AsyncIterator[dict[str, Any]]:
        if prepared.lock.locked():
            raise AgentHarnessError(_BUSY, status_code=409)
        async with prepared.lock:
            try:
                # A legacy Claude resume may announce an ID before it rejects the resume.
                # Establish its first ownership record only after the CLI confirms success.
                sid = prepared.request.session_id
                binding = self._bindings().get(sid) if sid else None
                self._check_owner(binding, store.slug, prepared.harness_id)
                legacy = prepared.harness_id == "claude" and sid is not None and binding is None
                claimed = {sid} if sid else set()
                stream = prepared.harness.chat_stream(store, prepared.request)
                try:
                    async for event in stream:
                        update = {**event, "harness": prepared.harness_id}
                        if prepared.request.model:
                            update["model"] = prepared.request.model
                        sid = event.get("session_id")
                        if sid and event.get("type") in {"session", "done"}:
                            key = f"{prepared.harness_id}:{sid}"
                            existing = self._locks.get(key)
                            if (
                                existing is not None
                                and existing is not prepared.lock
                                and (existing.locked() or key in self._pending)
                            ):
                                raise AgentHarnessError(_BUSY, status_code=409)
                            if sid not in claimed:
                                self._claim_session(sid, prepared.lock)
                                claimed.add(sid)
                            if not legacy or event["type"] == "done":
                                self._save_binding(sid, store.slug, prepared)
                            self._locks[key] = prepared.lock
                        yield update
                finally:
                    if close := getattr(stream, "aclose", None):
                        await close()
            finally:
                if leases := self._leases.pop(prepared.lock, None):
                    leases.close()
                if prepared.session_key and self._pending.get(prepared.session_key) is prepared:
                    self._pending.pop(prepared.session_key, None)

    async def chat_stream(
        self, store: DatasetStore, **kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        turn = await self.prepare_chat(store, **kwargs)
        async with aclosing(self.stream_prepared(store, turn)) as stream:
            async for event in stream:
                yield event
