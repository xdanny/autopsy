"""Owned CLI subprocesses and shared JSON-lines stream lifecycle."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anyio import CancelScope

from autopsy.agents.base import (
    BaseAgentHarness,
    HarnessCapabilities,
    HarnessChatRequest,
    HarnessModel,
    HarnessStatus,
)
from autopsy.store import DatasetStore


async def _iter_stream_lines(stream: asyncio.StreamReader) -> AsyncIterator[bytes]:
    partial = bytearray()
    while chunk := await stream.read(65536):
        segments = chunk.split(b"\n")
        partial.extend(segments[0])
        if len(segments) > 1:
            yield bytes(partial)
            for segment in segments[1:-1]:
                yield segment
            partial = bytearray(segments[-1])
    if partial:
        yield bytes(partial)


async def _collect_stderr(stream: asyncio.StreamReader) -> str:
    tail = bytearray()
    while chunk := await stream.read(16384):
        tail.extend(chunk)
        del tail[:-16384]
    return tail.decode(errors="replace").strip()


async def _feed(pipe: asyncio.StreamWriter, prompt: str) -> None:
    try:
        pipe.write(prompt.encode())
        await pipe.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        pipe.close()


def _signal_group(pid: int, sig: int) -> bool:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


async def _stop_group(proc: asyncio.subprocess.Process) -> None:
    signalled = _signal_group(proc.pid, signal.SIGTERM)
    if not signalled and proc.returncode is None:
        with suppress(ProcessLookupError, PermissionError):
            proc.terminate()
            signalled = True
    if signalled:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and (
            proc.returncode is None or _signal_group(proc.pid, 0)
        ):
            await asyncio.sleep(0.025)
        if not _signal_group(proc.pid, signal.SIGKILL) and proc.returncode is None:
            with suppress(ProcessLookupError, PermissionError):
                proc.kill()


async def _reap_descendants(proc: asyncio.subprocess.Process) -> None:
    # wait() may be held open by children inheriting either output pipe after the CLI exits.
    while proc.returncode is None:
        await asyncio.sleep(0.1)
    await _stop_group(proc)


@asynccontextmanager
async def run_process(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    prompt: str | None = None,
) -> AsyncIterator[asyncio.StreamReader]:
    proc = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        env={**os.environ, **(env or {})},
        start_new_session=True,
        stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    stderr = asyncio.create_task(_collect_stderr(proc.stderr))
    reap = asyncio.create_task(_reap_descendants(proc))
    feed = (
        asyncio.create_task(_feed(proc.stdin, prompt))
        if proc.stdin and prompt is not None
        else None
    )
    try:
        yield proc.stdout
        rc = await proc.wait()
        if rc:
            raise RuntimeError(await stderr or f"{Path(command[0]).name} exited with code {rc}")
    finally:
        # Starlette's disconnect scope can cancel every subsequent await during cleanup.
        with CancelScope(shield=True):
            reap.cancel()
            with suppress(asyncio.CancelledError):
                await reap
            await _stop_group(proc)

            async def _drain_and_reap() -> None:
                # Discard unread buffered output so wait() can complete after an early consumer exit.
                while await proc.stdout.read(65536):
                    pass
                await proc.wait()
                await stderr
                if feed:
                    await feed

            try:
                await asyncio.wait_for(_drain_and_reap(), timeout=2.0)
            except TimeoutError:
                # A detached grandchild may still hold inherited output pipes; close our ends so we never hang.
                transport = getattr(proc, "_transport", None)
                if transport is not None:
                    for fd in (0, 1, 2):
                        pipe = transport.get_pipe_transport(fd)
                        if pipe is not None:
                            with suppress(Exception):
                                pipe.close()
                for task in (stderr, feed):
                    if task is not None and not task.done():
                        task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await task
                with suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)


@dataclass
class Invocation:
    command: list[str]
    cwd: Path | None = None
    env: dict[str, str] | None = None
    prompt: str | None = None


class EventParser:
    """Adapters record terminal state. The exit code decides the single final event."""

    def __init__(self, session_id: str | None):
        self.session_id = session_id
        self.error: str | None = None
        self.completed = False

    def events(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        raise NotImplementedError


def tool_events(name: str, call_id: str | None, arguments: Any) -> Iterator[dict[str, Any]]:
    name = name.removeprefix("mcp__autopsy__")
    identity = {"name": name, "call_id": call_id}
    yield {"type": "tool", **identity}
    sql = arguments.get("sql") if isinstance(arguments, dict) else None
    if isinstance(sql, str) and sql.strip():
        yield {"type": "tool_sql", **identity, "sql": sql.strip()}


class CLIHarness(BaseAgentHarness):
    capabilities = HarnessCapabilities()
    parser: type[EventParser]
    _model_cache: tuple[float, list[HarnessModel]] | None = None

    def status(self) -> HarnessStatus:
        path = shutil.which(self.binary_name)
        return HarnessStatus(
            self.harness_id,
            self.display_name,
            self.binary_name,
            path,
            bool(path),
            None if path else f"{self.binary_name} was not found on PATH.",
            self.capabilities,
        )

    @abstractmethod
    def invocation(
        self,
        store: DatasetStore,
        request: HarnessChatRequest,
        files: ExitStack,
    ) -> Invocation: ...

    async def chat_stream(
        self,
        store: DatasetStore,
        request: HarnessChatRequest,
    ) -> AsyncIterator[dict[str, Any]]:
        parser = self.parser(request.session_id)
        last_status = None
        yield {"type": "status", "status": f"starting {self.display_name}…"}
        try:
            with ExitStack() as files:
                invocation = self.invocation(store, request, files)
                async with run_process(
                    invocation.command,
                    cwd=invocation.cwd,
                    env=invocation.env,
                    prompt=invocation.prompt,
                ) as stdout:
                    async for line in _iter_stream_lines(stdout):
                        try:
                            event = json.loads(line)
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if isinstance(event, dict):
                            for update in parser.events(event):
                                if update["type"] == "status":
                                    status = (update["status"], update.get("call_id"))
                                    if status == last_status:
                                        continue
                                    last_status = status
                                elif update["type"] == "delta" and last_status != (
                                    "streaming…",
                                    None,
                                ):
                                    last_status = ("streaming…", None)
                                    yield {"type": "status", "status": "streaming…"}
                                yield update
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error = parser.error or str(exc)
        if parser.error or not parser.completed:
            yield {
                "type": "error",
                "error": parser.error or f"{self.display_name} exited before completing the turn.",
            }
        else:
            yield {"type": "done", "session_id": parser.session_id}

    async def discover_models(
        self, command: list[str], parse
    ) -> tuple[list[HarnessModel], str | None]:
        if self._model_cache and self._model_cache[0] > time.monotonic():
            return list(self._model_cache[1]), None
        try:
            async with asyncio.timeout(10), run_process(command) as stdout:
                output = bytearray()
                while chunk := await stdout.read(65536):
                    output.extend(chunk)
                    if len(output) > 32 * 1024 * 1024:
                        raise ValueError("Model catalog exceeded 32 MiB")
                models = parse(output.decode())
                if not models:
                    raise ValueError(f"{self.display_name} reported no available models.")
        except TimeoutError:
            return [], f"{self.display_name} model discovery timed out."
        except (OSError, ValueError, RuntimeError) as exc:
            return [], str(exc)
        self._model_cache = time.monotonic() + 60, models
        return list(models), None
