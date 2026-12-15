"""One isolated image or model discovery request via the VPE CLI adapters."""
import asyncio
import json
import sys

from caption_providers.antigravity import AntigravityProvider
from caption_providers.base import LLMError
from caption_providers.codex import CodexProvider


async def main(data):
    provider = {"agy": AntigravityProvider, "codex": CodexProvider}[data["kind"]]()
    if data["action"] == "models":
        result = await provider.list_models()
        models = result.get("vision_models", result["models"]) if result["images"] else []
        if not models:
            raise LLMError("NO_VISION", "未发现支持图片输入的模型，请检查 CLI 版本和账户权限")
        return {"models": models, "efforts": {m: result["efforts"].get(m, []) for m in models}}
    return {"text": await provider.generate(data["request"], data["timeout"])}


if __name__ == "__main__":
    try:
        result = asyncio.run(main(json.load(sys.stdin.buffer)))
    except LLMError as exc:
        result = {"error": f"{exc.code} · {exc.message}"}
    except Exception:
        result = {"error": "CLI 通信失败，请检查版本及登录状态"}
    print(json.dumps(result))
