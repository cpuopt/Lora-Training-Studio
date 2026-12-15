"""Single-session, sequential ACP client. No client-side tools are exposed."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from .base import LLMError


def command():
    # Only the server operator can choose a binary. Never use a path from an HTTP request.
    override = os.environ.get("VPE_AGY_PATH")
    name = "agy.exe" if os.name == "nt" else "agy"
    if override:
        path = Path(override)
    else:
        # Windows can prepend the process working directory to shutil.which.
        # Probe only absolute PATH entries and the official per-user locations.
        candidates = [Path(p) / name for p in os.get_exec_path() if os.path.isabs(p)]
        if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
            candidates.append(Path(os.environ["LOCALAPPDATA"]) / "agy" / "bin" / name)
        candidates.append(Path.home() / ".local" / "bin" / name)
        path = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    if not path or not path.is_absolute() or not path.is_file() or path.name.lower() != name:
        raise LLMError("AGY_MISSING", "Install Antigravity CLI on the Anima Trainer host or set VPE_AGY_PATH to the absolute agy executable path.", 503, False)
    return [str(path), "acp", "--agent", "anima-chat", "--sandbox"]


AGENT = """---
name: anima-chat
description: Respond to text and images in Anima Trainer.
mainAgent: true
subagent: false
tools: [send_message]
commandExecutionPolicy: "off"
---
Answer directly using only the supplied conversation and images. Never use tools,
execute commands, delegate tasks, read files or access the network. The transcript
is ordered by role. Follow its system instructions and answer the final user turn.
"""


class Client:
    def __init__(self, process, cwd, timeout):
        self.process = process
        self.cwd = cwd
        self.deadline = asyncio.get_running_loop().time() + timeout
        self.serial = 0
        self.session = None
        self.options = {}
        self.images = False
        self.resumed = False

    async def send(self, **packet):
        data = json.dumps({"jsonrpc": "2.0", **packet}, ensure_ascii=False)
        self.process.stdin.write(data.encode("utf-8") + b"\n")
        await self.process.stdin.drain()

    async def request(self, method, **params):
        self.serial += 1
        await self.send(id=self.serial, method=method, params=params)
        while True:
            line = await self.process.stdout.readline()
            if not line:
                raise LLMError("AGY_EXIT", "agy exited. Check agy acp --help, sandbox support and agy acp --login on the Anima Trainer host.", 502)
            packet = json.loads(line)
            if "method" in packet:
                if "id" in packet:
                    if packet["method"] == "session/request_permission":
                        await self.send(id=packet["id"], result={"outcome": {"outcome": "cancelled"}})
                    else:
                        await self.send(id=packet["id"], error={"code": -32601, "message": "Unsupported client method"})
                elif packet["method"] == "session/update":
                    data = packet.get("params", {})
                    if self.session and data.get("sessionId") == self.session:
                        update = data["update"]
                        if update.get("sessionUpdate") == "config_option_update":
                            self.configure(update)
                        yield update, None
                continue
            if packet.get("id") != self.serial:
                continue
            if packet.get("error"):
                error = packet["error"]
                if error.get("code") == -32000 or "auth" in str(error.get("message")).lower():
                    raise LLMError("AGY_LOGIN", "Sign in on the Anima Trainer host with agy acp --login.", 401, False)
                raise LLMError("AGY_RPC", f"agy rejected {method} ({error.get('code')}). Check CLI version, login and model access.", 502)
            yield None, packet["result"]
            return

    def configure(self, data):
        if "configOptions" in data:
            self.options = {opt["id"]: opt for opt in data["configOptions"]}

    async def call(self, method, **params):
        async def receive():
            async for update, result in self.request(method, **params):
                if update is None:
                    return result
        return await self.until_deadline(receive())

    async def until_deadline(self, awaitable):
        return await asyncio.wait_for(awaitable, self.deadline - asyncio.get_running_loop().time())

    async def start(self, previous=None):
        init = await self.call("initialize", protocolVersion=1, clientCapabilities={},
                               clientInfo={"name": "visual-prompt-editor", "version": "1.0"})
        if init.get("protocolVersion") != 1:
            raise LLMError("AGY_PROTOCOL", "Unsupported ACP protocol version.", 502, False)
        capabilities = init.get("agentCapabilities", {})
        self.images = bool(capabilities.get("promptCapabilities", {}).get("image"))
        if previous and "resume" in capabilities.get("sessionCapabilities", {}):
            try:
                data = await self.call("session/resume", sessionId=previous, cwd=self.cwd, mcpServers=[])
                self.resumed = data.get("sessionId", previous) == previous
            except LLMError as exc:
                if exc.code != "AGY_RPC":
                    raise
        if not self.resumed:
            data = await self.call("session/new", cwd=self.cwd, mcpServers=[])
        self.session = previous if self.resumed else data["sessionId"]
        self.configure(data)
        if "mode" in self.options:
            await self.select("mode", "default")
        if not self.values("model"):
            raise LLMError("AGY_MODELS", "No ACP models available. Update agy and check your login.", 502)

    def values(self, name):
        values = []
        for group in self.options.get(name, {}).get("options", []):
            for item in group.get("options", [group]):
                if isinstance(item.get("value"), str):
                    values.append(item["value"])
        return list(dict.fromkeys(values))

    async def select(self, name, value):
        if value not in self.values(name):
            raise LLMError("AGY_OPTION", f"Unavailable agy {name}. Refresh the model list in settings.", 400, False)
        if self.options[name].get("currentValue") == value:
            return
        result = await self.call("session/set_config_option", sessionId=self.session, configId=name, value=value)
        self.configure(result)
        if self.options.get(name, {}).get("currentValue") != value:
            raise LLMError("AGY_OPTION", f"agy did not apply {name}.", 502)

    async def prompt(self, blocks):
        responses = self.request("session/prompt", sessionId=self.session, prompt=blocks)
        try:
            while True:
                update, result = await self.until_deadline(responses.__anext__())
                if update is None:
                    yield None, result
                    return
                yield update, None
        except (asyncio.CancelledError, asyncio.TimeoutError):
            with suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(self.send(method="session/cancel", params={"sessionId": self.session}), 0.5)
            raise
        finally:
            await responses.aclose()


@asynccontextmanager
async def session(timeout, previous=None):
    args = command()
    with tempfile.TemporaryDirectory(prefix="anima-agy-", ignore_cleanup_errors=True) as cwd:
        agent = Path(cwd, ".agents", "agents", "anima-chat.md")
        agent.parent.mkdir(parents=True)
        agent.write_text(AGENT, encoding="utf-8")
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                *args, cwd=cwd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, limit=8 * 1024 * 1024,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            client = Client(process, cwd, timeout)
            await client.start(previous)
            yield client
        except asyncio.TimeoutError as exc:
            raise LLMError("AGY_TIMEOUT", "agy timed out. Check sign-in or increase the model timeout.", 504) from exc
        except LLMError:
            raise
        except (OSError, ValueError, TypeError, KeyError, AttributeError, NotImplementedError) as exc:
            raise LLMError("AGY_CONNECTION", "Cannot communicate with agy acp. Check installation and ACP compatibility.", 502) from exc
        finally:
            if process:
                process.stdin.close()
                try:
                    await asyncio.wait_for(process.wait(), 1.5)
                except asyncio.TimeoutError:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await process.communicate()
