"""Sequential Codex App Server stdio client, one ephemeral thread per process."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

from .base import LLMError


def executable():
    name = "codex.exe" if os.name == "nt" else "codex"
    override = os.environ.get("VPE_CODEX_PATH")
    candidates = [Path(override)] if override else [
        *(Path(p) / name for p in os.get_exec_path() if os.path.isabs(p)),
        Path.home() / ".local" / "bin" / name,
    ]
    for path in candidates:
        if path.is_absolute() and path.name.lower() == name and path.is_file() and os.access(path, os.X_OK):
            return str(path)
    # The Windows desktop package puts its CLI on PATH only inside the app.
    if os.name == "nt" and not override:
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        with suppress(OSError, subprocess.SubprocessError):
            result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command",
                                     "(Get-AppxPackage -Name OpenAI.Codex).InstallLocation"],
                                    capture_output=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
            path = Path(os.fsdecode(result.stdout.strip())) / "app/resources/codex.exe"
            if path.is_absolute() and path.is_file():
                return str(path)
    raise LLMError("CODEX_MISSING", "Install Codex CLI on the Anima Trainer host or set VPE_CODEX_PATH to its absolute executable path.", 503, False)


def command():
    flags = ["mcp_servers={}", "plugins={}", "hooks={}", "notify=[]", 'web_search="disabled"',
             "project_doc_max_bytes=0", "features.skip_host_skill_discovery=true",
             "memories.use_memories=false", "memories.generate_memories=false"]
    flags.extend("features." + key + "=false" for key in (
        "shell_tool", "unified_exec", "apps", "plugins", "hooks", "multi_agent", "multi_agent_v2",
        "image_generation", "view_image", "code_mode", "shell_snapshot", "skill_mcp_dependency_install"))
    return [executable(), "app-server", "--stdio", *(arg for flag in flags for arg in ("-c", flag))]


class Server:
    def __init__(self):
        self.process = None
        self.directory = None
        self.serial = 0
        self.thread = None
        self.turn = None
        self.pending = []

    @property
    def alive(self):
        return self.process is not None and self.process.returncode is None

    async def start(self):
        args = await asyncio.to_thread(command)
        self.directory = tempfile.TemporaryDirectory(prefix="anima-codex-")
        self.process = await asyncio.create_subprocess_exec(
            *args, cwd=self.directory.name, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=32 * 1024 * 1024,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        info = await self.call("initialize", clientInfo={"name": "anima", "title": "Anima Trainer", "version": "1.0"})
        await self.send({"method": "initialized", "params": {}})
        account = (await self.call("account/read", refreshToken=False)).get("account")
        if not account:
            raise LLMError("CODEX_LOGIN", "Sign in with codex login on the Anima Trainer host.", 401, False)
        self.auth = account.get("type")
        version = re.search(r"\b\d+\.\d+\.\d+\b", info.get("userAgent", ""))
        self.version = version.group() if version else ""

    async def new_thread(self, model, instructions):
        config = (await self.call("config/read"))["config"]
        # An empty table is merged with the host configuration. Disable each entry.
        servers = {key: {"enabled": False} for key in config.get("mcp_servers") or {}}
        result = await self.call("thread/start", model=model, cwd=self.directory.name,
                                 config={"mcp_servers": servers}, ephemeral=True,
                                 sandbox="read-only", approvalPolicy="never",
                                 baseInstructions="Answer directly using only supplied text and images. "
                                 "Never use tools, commands, network, files or other agents.",
                                 developerInstructions=instructions)
        self.thread = result["thread"]["id"]
        status = await self.call("mcpServerStatus/list", threadId=self.thread)
        if (not result["thread"].get("ephemeral") or result["sandbox"]["type"] != "readOnly"
                or status.get("nextCursor") or any(row.get("runtimeStatus") != "disabled" or row.get("tools")
                                                   for row in status["data"])):
            raise LLMError("CODEX_POLICY", "Unable to verify a read-only temporary Codex thread with MCP disabled.", 403, False)

    async def send(self, data):
        self.process.stdin.write(json.dumps(data, ensure_ascii=False).encode() + b"\n")
        await self.process.stdin.drain()

    async def read(self):
        line = await self.process.stdout.readline()
        if not line:
            raise LLMError("CODEX_EXIT", "Codex App Server closed unexpectedly. Check CLI version and configuration.", 502)
        data = json.loads(line)
        if "method" in data and "id" in data:
            await self.send({"id": data["id"], "error": {"code": -32601, "message": "Tools disabled"}})
            raise LLMError("CODEX_TOOL", "Codex requested a tool or permission. Operation cancelled.", 403, False)
        return data

    async def call(self, method, **params):
        self.serial += 1
        await self.send({"id": self.serial, "method": method, "params": params})
        while True:
            data = await self.read()
            if data.get("id") == self.serial:
                if "error" in data:
                    raise LLMError("CODEX_RPC", f"Codex rejected {method}. Check the CLI version, model and settings.", 502)
                return data["result"]
            if method == "turn/start" and data.get("method"):
                self.pending.append(data)

    async def events(self, **params):
        result = await self.call("turn/start", threadId=self.thread, **params)
        self.turn = result["turn"]["id"]
        while True:
            data = self.pending.pop(0) if self.pending else await self.read()
            method = data.get("method")
            payload = data.get("params") or {}
            if payload.get("threadId") != self.thread or payload.get("turnId", self.turn) != self.turn:
                continue
            if method == "turn/completed":
                turn = payload["turn"]
                if turn["id"] != self.turn:
                    continue
                self.turn = None
                if turn["status"] != "completed":
                    raise LLMError("CODEX_FAILED", "Codex did not complete the turn. Check model access, quota and connectivity.", 502)
                return
            yield method, payload

    async def close(self):
        try:
            if self.alive:
                if self.turn:
                    with suppress(OSError, asyncio.TimeoutError):
                        await asyncio.wait_for(self.send({"id": self.serial + 1, "method": "turn/interrupt",
                            "params": {"threadId": self.thread, "turnId": self.turn}}), 0.5)
                self.process.stdin.close()
                try:
                    await asyncio.wait_for(self.process.wait(), 1.5)
                except asyncio.TimeoutError:
                    with suppress(ProcessLookupError):
                        self.process.kill()
                    await self.process.wait()
        finally:
            if self.directory:
                with suppress(OSError):
                    self.directory.cleanup()
