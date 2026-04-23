import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib import error, request

_DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
_DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
_DEFAULT_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class DeepSeekChatResponse:
    model: str
    content: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    latency_ms: float
    raw_response: Dict[str, Any]


def resolve_deepseek_api_key(
    api_key: Optional[str] = None,
    env_var: str = "DEEPSEEK_API_KEY",
) -> str:
    value = api_key or os.environ.get(env_var)
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(
            f"DeepSeek API key is required. Pass --deepseek-api-key or set {env_var}."
        )
    return text


def resolve_deepseek_model(
    model: Optional[str] = None,
    env_var: str = "DEEPSEEK_MODEL",
    default: str = _DEFAULT_DEEPSEEK_MODEL,
) -> str:
    value = model or os.environ.get(env_var) or default
    return str(value).strip()


def resolve_deepseek_base_url(
    base_url: Optional[str] = None,
    env_var: str = "DEEPSEEK_BASE_URL",
    default: str = _DEFAULT_DEEPSEEK_BASE_URL,
) -> str:
    value = base_url or os.environ.get(env_var) or default
    text = str(value).strip().rstrip("/")
    if not text:
        raise ValueError("DeepSeek base URL must not be empty.")
    return text


def estimate_usage_cost_usd(
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
) -> float:
    prompt_count = max(int(prompt_tokens or 0), 0)
    completion_count = max(int(completion_tokens or 0), 0)
    input_price = float(input_price_per_1m or 0.0)
    output_price = float(output_price_per_1m or 0.0)
    return (prompt_count / 1_000_000.0) * input_price + (
        completion_count / 1_000_000.0
    ) * output_price


def _extract_message_text(message: Dict[str, Any]) -> str:
    if not isinstance(message, dict):
        return ""

    content = message.get("content")
    if isinstance(content, str):
        text = content.strip()
        if text:
            return text
    elif isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, str):
                item_text = item.strip()
                if item_text:
                    pieces.append(item_text)
                continue
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                item_text = item["text"].strip()
                if item_text:
                    pieces.append(item_text)
        if pieces:
            return "\n".join(pieces)

    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    return ""


def parse_chat_completion_payload(
    payload: Dict[str, Any],
    latency_ms: float,
) -> DeepSeekChatResponse:
    if not isinstance(payload, dict):
        raise ValueError("Chat completion payload must be a JSON object.")

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Chat completion payload is missing choices.")

    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("Chat completion choice must be a JSON object.")

    message = choice.get("message")
    content = _extract_message_text(message if isinstance(message, dict) else {})
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}

    return DeepSeekChatResponse(
        model=str(payload.get("model") or ""),
        content=content,
        prompt_tokens=int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None,
        completion_tokens=int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None,
        total_tokens=int(usage["total_tokens"]) if usage.get("total_tokens") is not None else None,
        latency_ms=float(latency_ms),
        raw_response=payload,
    )


def call_deepseek_chat(
    prompt: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    temperature: float = 0.0,
    max_tokens: Optional[int] = 512,
) -> DeepSeekChatResponse:
    resolved_model = resolve_deepseek_model(model=model)
    resolved_api_key = resolve_deepseek_api_key(api_key=api_key)
    resolved_base_url = resolve_deepseek_base_url(base_url=base_url)
    endpoint = f"{resolved_base_url}/chat/completions"

    payload: Dict[str, Any] = {
        "model": resolved_model,
        "messages": [{"role": "user", "content": str(prompt)}],
        "stream": False,
        "temperature": float(temperature),
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)

    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {resolved_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    started_at = time.perf_counter()
    try:
        with request.urlopen(req, timeout=float(timeout_seconds)) as response:
            raw = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"DeepSeek API request failed with HTTP {exc.code}: {detail or exc.reason}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(f"DeepSeek API request failed: {exc.reason}") from exc

    latency_ms = (time.perf_counter() - started_at) * 1000.0
    try:
        response_payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"DeepSeek API returned invalid JSON: {raw[:500]}") from exc

    return parse_chat_completion_payload(response_payload, latency_ms=latency_ms)
