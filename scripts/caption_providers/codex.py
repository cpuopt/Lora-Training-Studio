"""Map Anima Trainer messages and events to Codex App Server v2."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

try:
    from asyncio import timeout as deadline
except ImportError:  # Python 3.10, installed with aiohttp
    from async_timeout import timeout as deadline

from .base import Event, LLMError, Provider
from .codex_app_server import Server

IDLE_SECONDS = 300


@asynccontextmanager
async def rpc_errors():
    try:
        yield
    except asyncio.TimeoutError as exc:
        raise LLMError("CODEX_TIMEOUT", "Codex timed out. Try a lower effort or a longer timeout.", 504) from exc
    except LLMError:
        raise
    except (KeyError, TypeError, OSError, NotImplementedError, ValueError) as exc:
        raise LLMError("CODEX_PROTOCOL", "Could not communicate with Codex. Check CLI version and configuration.", 502) from exc


def inputs(messages):
    blocks = []
    for message in messages:
        content = message["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if len(messages) > 1:
            blocks.append({"type": "text", "text": "\n[" + message["role"] + "]\n"})
        for part in parts:
            if part["type"] == "text":
                blocks.append({"type": "text", "text": part["text"]})
            else:
                uri = part["image_url"]["url"]
                if not uri.startswith("data:image/") or ";base64," not in uri:
                    raise LLMError("CODEX_IMAGE", "Expected an embedded image.", 400, False)
                blocks.append({"type": "image", "url": uri})
    return blocks


def usage_event(data):
    last = data.get("last") or {}
    counts = {key: last.get(field) for key, field in (
        ("input", "inputTokens"), ("output", "outputTokens"), ("cached", "cachedInputTokens"),
        ("reasoning", "reasoningOutputTokens"), ("total", "totalTokens"))}
    return Event(usage=counts, context_used=counts["total"], context_limit=data.get("modelContextWindow"))


class CodexProvider(Provider):
    supports_resume = True

    def __init__(self):
        self.server = None
        self.idle = None

    def discard(self):
        super().discard()
        if self.idle:
            self.idle.cancel()
            self.idle = None
        if self.server:
            asyncio.create_task(self.server.close())
            self.server = None

    async def list_models(self):
        server = Server()
        efforts, vision = {}, []
        try:
            async with rpc_errors(), deadline(60):
                await server.start()
                cursor = None
                while True:
                    page = await server.call("model/list", cursor=cursor)
                    for row in page["data"]:
                        if row.get("hidden"):
                            continue
                        name = row["model"]
                        efforts[name] = [x["reasoningEffort"] for x in row["supportedReasoningEfforts"]]
                        if "image" in row.get("inputModalities", []):
                            vision.append(name)
                    cursor = page.get("nextCursor")
                    if not cursor:
                        break
                return {"models": list(efforts), "efforts": efforts, "images": bool(vision),
                        "vision_models": vision, "auth": server.auth, "version": server.version}
        finally:
            await server.close()

    async def generate(self, request, timeout):
        # Editing, translation and reverse inference never retain a thread.
        return await super().generate({**request, "one_shot": True}, timeout)

    async def stream(self, request, timeout):
        if self.idle:
            self.idle.cancel()
            self.idle = None
        server, self.server = self.server, None
        self.session_id = None
        if server and not server.alive:
            await server.close()
            server = None
        server = server or Server()
        try:
            async with rpc_errors(), deadline(timeout):
                messages = request["messages"]
                if not server.thread:
                    await server.start()
                    instructions = "\n".join(m["content"] for m in messages if m["role"] == "system")
                    await server.new_thread(request["model"], instructions or "You are a helpful assistant.")
                    history = [m for m in messages if m["role"] != "system"]
                else:
                    history = messages[-1:]
                params = {"input": inputs(history), "summary": "auto"}
                if request.get("reasoning_effort"):
                    params["effort"] = request["reasoning_effort"]
                received = False
                streamed = set()
                commentary = set()
                async for method, data in server.events(**params):
                    item = data.get("item") or {}
                    if method == "item/started":
                        if item.get("type") == "reasoning":
                            yield Event(reasoning_started=True)
                        if item.get("type") in {"commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall",
                                               "webSearch", "imageGeneration", "collabAgentToolCall", "imageView"}:
                            raise LLMError("CODEX_TOOL", "Tools are disabled in Anima Trainer.", 403, False)
                        if item.get("phase") == "commentary":
                            commentary.add(item["id"])
                    elif method == "item/reasoning/summaryTextDelta":
                        yield Event(reasoning=data["delta"])
                    elif method == "item/agentMessage/delta" and data.get("delta"):
                        streamed.add(data["itemId"])
                        if data["itemId"] in commentary:
                            yield Event(reasoning=data["delta"])
                        else:
                            received = True
                            yield Event(text=data["delta"])
                    elif method == "item/completed" and item.get("type") == "agentMessage":
                        if item["id"] not in streamed and item.get("phase") != "commentary" and item.get("text"):
                            received = True
                            yield Event(text=item["text"])
                    elif method == "thread/tokenUsage/updated":
                        yield usage_event(data["tokenUsage"])
                if not received:
                    raise LLMError("EMPTY_RESPONSE", "Codex returned no text.", 502)
            if not request.get("one_shot"):
                self.session_id = server.thread
                self.server = server
                self.idle = asyncio.get_running_loop().call_later(IDLE_SECONDS, self.discard)
            yield Event(finish="stop")
        finally:
            if self.server is not server:
                await server.close()
