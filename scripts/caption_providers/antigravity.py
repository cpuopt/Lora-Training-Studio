"""Antigravity CLI provider using ACP session configuration and multimodal prompts."""
from __future__ import annotations

from .acp import session
from .base import Event, LLMError, Provider


def prompt_blocks(messages, images):
    blocks = []
    for message in messages:
        content = message["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        blocks.append({"type": "text", "text": f"\n[{message['role']}]\n"})
        for part in parts:
            if part["type"] == "text":
                blocks.append({"type": "text", "text": part["text"]})
                continue
            if not images:
                raise LLMError("AGY_NO_IMAGES", "This agy ACP server does not support image prompts.", 400, False)
            header, _, data = part["image_url"]["url"].partition(",")
            if not header.startswith("data:image/") or not header.endswith(";base64") or not data:
                raise LLMError("AGY_IMAGE", "Expected an embedded image.", 400, False)
            blocks.append({"type": "image", "mimeType": header[5:-7], "data": data})
    return blocks


def count(value):
    return value if type(value) is int and value >= 0 else None


def usage_counts(raw):
    if not isinstance(raw, dict):
        return None
    usage = {key: count(raw.get(field)) for key, field in (
        ("input", "inputTokens"), ("output", "outputTokens"), ("total", "totalTokens"),
        ("cached", "cachedReadTokens"), ("reasoning", "thoughtTokens"))}
    return usage if any(v is not None for v in usage.values()) else None


class AntigravityProvider(Provider):
    supports_resume = True

    async def list_models(self):
        async with session(90) as client:
            models = client.values("model")
            efforts = {}
            for model in models:
                await client.select("model", model)
                efforts[model] = client.values("thought_level")
            return {"models": models, "efforts": efforts, "images": client.images}

    async def stream(self, request, timeout):
        async with session(timeout, self.session_id) as client:
            await client.select("model", request["model"])
            if request.get("reasoning_effort"):
                await client.select("thought_level", request["reasoning_effort"])
            messages = request["messages"]
            blocks = prompt_blocks(messages[-1:] if client.resumed else messages, client.images)
            received = False
            async for update, result in client.prompt(blocks):
                if update is None:
                    reason = result.get("stopReason")
                    if reason not in ("end_turn", "max_tokens", "max_turn_requests") or not received:
                        raise LLMError("AGY_STOPPED", "agy stopped without completing the response.", 502)
                    self.session_id = client.session
                    yield Event(finish=reason, usage=usage_counts(result.get("usage")))
                    return
                kind = update.get("sessionUpdate")
                if kind == "usage_update":
                    yield Event(context_used=count(update.get("used")), context_limit=count(update.get("size")))
                elif kind in ("agent_message_chunk", "agent_thought_chunk"):
                    content = update.get("content", {})
                    if content.get("type") != "text" or not content.get("text"):
                        continue
                    if kind == "agent_thought_chunk":
                        yield Event(reasoning=content["text"])
                    else:
                        received = True
                        yield Event(text=content["text"])
                elif kind == "tool_call":
                    raise LLMError("AGY_TOOL", "Tool use is disabled for Anima Trainer.", 403, False)
