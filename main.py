import json
import logging
import os
import asyncio
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

BANNER = (
    "\033[94m  Copilot LLM Proxy\033[0m"
    "  \033[90m─\033[0m"
    "  \033[92mhttp://127.0.0.1:8787/v1\033[0m\n"
)

app = FastAPI(on_startup=[lambda: print(BANNER, flush=True)])

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ai-proxy")

CONFIG_PATH = Path(__file__).parent / "config.json"

UNSUPPORTED_FIELDS = {
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
    "top_logprobs",
}

ANTHROPIC_DROP_FIELDS = UNSUPPORTED_FIELDS | {
    "frequency_penalty",
    "logit_bias",
    "max_completion_tokens",
    "metadata",
    "n",
    "parallel_tool_calls",
    "presence_penalty",
    "response_format",
    "seed",
    "stop",
    "stream_options",
    "user",
}

# HTTP statuses that indicate a transient upstream failure worth retrying.
# 408 is included because the Azure/Anthropic upstream (istio-envoy) returns
# 408 "Request timeout" with `x-should-retry: true` when the backend is slow
# to respond — it is a transient capacity/queueing timeout, not a client error.
TRANSIENT_UPSTREAM_STATUSES = {408, 429, 500, 502, 503, 504, 529}

# Connection-level failures worth retrying (e.g. transient DNS "getaddrinfo failed",
# connect resets, pool timeouts). These are raised by httpx before any HTTP status.
TRANSIENT_CONNECT_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.RemoteProtocolError,
)
CONNECT_RETRY_ATTEMPTS = 4


def load_config() -> Dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Missing config file: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_config() -> Dict[str, Any]:
    """
    Reload config on every request, so you can edit config.json without
    restarting the proxy.
    """
    return load_config()


def route_config(config: Dict[str, Any], model: Optional[str]) -> Dict[str, Any]:
    routes = config.get("routes", {}) or {}
    route = routes.get(model or "") or routes.get("default") or {}

    merged = dict(config)
    merged.update(route)
    return merged


def debug_enabled(config: Dict[str, Any]) -> bool:
    debug = config.get("debug", {}) or {}
    return bool(debug.get("enabled", config.get("debug", False)))


def log_debug(config: Dict[str, Any], message: str, **values: Any) -> None:
    if not debug_enabled(config):
        return

    if values:
        logger.info("%s %s", message, json.dumps(values, default=str, ensure_ascii=True))
    else:
        logger.info(message)


def build_headers(config: Dict[str, Any]) -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
    }

    headers.update(config.get("extra_headers", {}) or {})

    api_key = config.get("upstream_api_key")
    api_key_env = config.get("upstream_api_key_env")
    if not api_key and api_key_env:
        api_key = os.environ.get(api_key_env)

    auth_header = config.get("auth_header", "Authorization")
    auth_prefix = config.get("auth_prefix", "Bearer")

    if api_key:
        if auth_prefix:
            headers[auth_header] = f"{auth_prefix} {api_key}"
        else:
            headers[auth_header] = api_key

    return headers


def sanitize_body(body: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(body)

    if config.get("remove_unsupported_parameters", True):
        for field in UNSUPPORTED_FIELDS:
            cleaned.pop(field, None)

    force_temperature = config.get("force_temperature")
    if force_temperature is not None:
        cleaned["temperature"] = force_temperature

    model = config.get("upstream_model") or config.get("model")
    if model:
        cleaned["model"] = model

    if cleaned.get("tools"):
        # Some models (e.g. gpt-6-astra) reject reasoning_effort entirely when function tools
        # are present on /v1/chat/completions; omit it unless explicitly overridden in config.
        tools_reasoning_effort = config.get("tools_reasoning_effort")
        if tools_reasoning_effort is not None:
            cleaned["reasoning_effort"] = tools_reasoning_effort
        else:
            cleaned.pop("reasoning_effort", None)
    elif cleaned.get("reasoning_effort") == "none":
        # "none" is not a valid value for this model; fall back to a real effort level.
        cleaned["reasoning_effort"] = config.get("default_reasoning_effort", "medium")

    return cleaned


def openai_models(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    routes = config.get("routes", {}) or {}
    model_ids = [model_id for model_id in routes if model_id != "default"]

    if not model_ids:
        model_ids = [config.get("model", "custom-model")]

    return [
        {
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": "custom",
        }
        for model_id in model_ids
    ]


def upstream_url(config: Dict[str, Any], path: str) -> str:
    base_url = config["upstream_base_url"].rstrip("/")
    return f"{base_url}{path}"


def upstream_query_params(config: Dict[str, Any]) -> Dict[str, str]:
    return config.get("extra_query_params", {}) or {}


def retry_after_seconds(response: httpx.Response, fallback: float) -> float:
    retry_after = response.headers.get("retry-after")
    if retry_after:
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            return fallback
    return fallback


def should_retry_upstream(response: httpx.Response) -> bool:
    """Decide whether an upstream error response is worth retrying.

    Retries on known transient statuses (408/429/5xx) and also honors the
    upstream's explicit `x-should-retry: true` hint (sent by the Azure
    istio-envoy gateway on transient backend timeouts).
    """
    if response.status_code in TRANSIENT_UPSTREAM_STATUSES:
        return True
    return response.headers.get("x-should-retry", "").strip().lower() == "true"


async def send_with_connect_retry(
    client: httpx.AsyncClient,
    config: Dict[str, Any],
    *,
    stream: bool,
    **request_kwargs: Any,
) -> httpx.Response:
    """Send an upstream request, retrying transient connection errors (e.g. DNS failures)."""
    last_exc: Optional[Exception] = None
    for attempt in range(CONNECT_RETRY_ATTEMPTS):
        try:
            if stream:
                request = client.build_request("POST", **request_kwargs)
                return await client.send(request, stream=True)
            return await client.post(**request_kwargs)
        except TRANSIENT_CONNECT_ERRORS as exc:
            last_exc = exc
            if attempt == CONNECT_RETRY_ATTEMPTS - 1:
                break
            delay = 0.5 * (2 ** attempt)
            log_debug(
                config,
                "retry upstream connect error",
                error=type(exc).__name__,
                detail=str(exc),
                attempt=attempt + 1,
                delay=delay,
            )
            await asyncio.sleep(delay)
    logger.error("upstream connect failed after %d attempts: %s", CONNECT_RETRY_ATTEMPTS, last_exc)
    raise last_exc  # type: ignore[misc]


def coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True)


def _extract_block_text(block: Any) -> tuple[str, str]:
    """Return (visible_text, thinking_text) for one content block.

    Some Foundry models (e.g. Mistral Large 4) stream `content` as an array of
    structured blocks like {"type":"text",...} / {"type":"thinking",...} instead
    of a plain string. VS Code's client calls String.replace on content and fails
    with "e.replace is not a function" when it is not a string.
    """
    if isinstance(block, str):
        return block, ""
    if not isinstance(block, dict):
        return coerce_text(block), ""

    block_type = block.get("type")
    if block_type == "thinking":
        inner = block.get("thinking")
        if isinstance(inner, list):
            return "", "".join(_extract_block_text(b)[0] for b in inner)
        return "", coerce_text(inner)
    if block_type in ("text", "input_text", "output_text"):
        return coerce_text(block.get("text")), ""
    if "text" in block:
        return coerce_text(block.get("text")), ""
    return "", ""


def normalize_openai_content(content: Any) -> tuple[str, str]:
    """Flatten array-style `content` into (visible_text, thinking_text) strings."""
    if content is None or isinstance(content, str):
        return content if isinstance(content, str) else "", ""
    if not isinstance(content, list):
        return coerce_text(content), ""

    visible: List[str] = []
    thinking: List[str] = []
    for block in content:
        vis, think = _extract_block_text(block)
        if vis:
            visible.append(vis)
        if think:
            thinking.append(think)
    return "".join(visible), "".join(thinking)


def normalize_openai_delta(delta: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a streaming `delta` so `content` is always a string."""
    if not isinstance(delta, dict) or not isinstance(delta.get("content"), list):
        return delta

    visible, thinking = normalize_openai_content(delta["content"])
    delta["content"] = visible
    if thinking and not delta.get("reasoning_content"):
        delta["reasoning_content"] = thinking
    return delta


def image_url_to_anthropic_source(url: str) -> Dict[str, Any]:
    if url.startswith("data:") and ";base64," in url:
        header, data = url.split(",", 1)
        media_type = header.removeprefix("data:").split(";", 1)[0]
        return {"type": "base64", "media_type": media_type, "data": data}

    return {"type": "url", "url": url}


def openai_content_to_anthropic(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []

    if not isinstance(content, list):
        text = coerce_text(content)
        return [{"type": "text", "text": text}] if text else []

    blocks: List[Dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            if item:
                blocks.append({"type": "text", "text": item})
            continue

        if not isinstance(item, dict):
            text = coerce_text(item)
            if text:
                blocks.append({"type": "text", "text": text})
            continue

        item_type = item.get("type")
        if item_type == "text":
            text = coerce_text(item.get("text"))
            if text:
                blocks.append({"type": "text", "text": text})
        elif item_type == "image_url":
            image_url = item.get("image_url", {}) or {}
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            if url:
                blocks.append({"type": "image", "source": image_url_to_anthropic_source(url)})
        elif item_type == "input_text":
            text = coerce_text(item.get("text"))
            if text:
                blocks.append({"type": "text", "text": text})
        elif item_type == "input_image":
            url = item.get("image_url") or item.get("url")
            if url:
                blocks.append({"type": "image", "source": image_url_to_anthropic_source(url)})

    return blocks


def openai_tool_call_to_anthropic(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    function = tool_call.get("function", {}) or {}
    arguments = function.get("arguments") or "{}"
    try:
        parsed_arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError:
        parsed_arguments = {"arguments": arguments}

    return {
        "type": "tool_use",
        "id": tool_call.get("id") or f"toolu_{uuid4().hex}",
        "name": function.get("name", "tool"),
        "input": parsed_arguments or {},
    }


def openai_tools_to_anthropic(tools: Any) -> List[Dict[str, Any]]:
    anthropic_tools: List[Dict[str, Any]] = []
    if not isinstance(tools, list):
        return anthropic_tools

    for tool in tools:
        if not isinstance(tool, dict):
            continue

        function = tool.get("function", {}) if tool.get("type") == "function" else tool
        name = function.get("name")
        if not name:
            continue

        anthropic_tools.append(
            {
                "name": name,
                "description": function.get("description", ""),
                "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )

    return anthropic_tools


def openai_tool_choice_to_anthropic(tool_choice: Any) -> Optional[Dict[str, Any]]:
    if tool_choice in (None, "auto"):
        return None
    if tool_choice == "none":
        return {"type": "none"}
    if tool_choice == "required":
        return {"type": "any"}
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function", {}) or {}
        if function.get("name"):
            return {"type": "tool", "name": function["name"]}
    return None


def append_anthropic_message(messages: List[Dict[str, Any]], role: str, content: List[Dict[str, Any]]) -> None:
    if not content:
        return

    if messages and messages[-1].get("role") == role and isinstance(messages[-1].get("content"), list):
        messages[-1]["content"].extend(content)
        return

    messages.append({"role": role, "content": content})


def last_anthropic_message_has_tool_use(messages: List[Dict[str, Any]], tool_call_id: str) -> bool:
    if not messages or messages[-1].get("role") != "assistant":
        return False

    content = messages[-1].get("content")
    if not isinstance(content, list):
        return False

    return any(isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id") == tool_call_id for block in content)


def openai_messages_to_anthropic(messages: Any) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    system_parts: List[str] = []
    anthropic_messages: List[Dict[str, Any]] = []
    pending_tool_use_ids: set[str] = set()
    accepting_tool_results = False

    if not isinstance(messages, list):
        return None, []

    for message in messages:
        if not isinstance(message, dict):
            continue


        role = message.get("role")
        content = message.get("content")

        if role != "tool" and pending_tool_use_ids:
            pending_tool_use_ids.clear()
            accepting_tool_results = False

        if role == "system":
            system_text = "\n".join(block.get("text", "") for block in openai_content_to_anthropic(content) if block.get("text"))
            if system_text:
                system_parts.append(system_text)
            continue

        if role == "tool":
            tool_call_id = message.get("tool_call_id", "")
            content_text = coerce_text(content)
            if (
                tool_call_id in pending_tool_use_ids
                and (accepting_tool_results or last_anthropic_message_has_tool_use(anthropic_messages, tool_call_id))
            ):
                append_anthropic_message(
                    anthropic_messages,
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_call_id,
                            "content": content_text,
                        }
                    ],
                )
                pending_tool_use_ids.remove(tool_call_id)
                accepting_tool_results = True
            elif content_text:
                label = f"Tool result for {tool_call_id}:" if tool_call_id else "Tool result:"
                append_anthropic_message(anthropic_messages, "user", [{"type": "text", "text": f"{label}\n{content_text}"}])
            continue

        mapped_role = "assistant" if role == "assistant" else "user"
        blocks = openai_content_to_anthropic(content) if content is not None else []

        tool_calls = message.get("tool_calls") or []
        if isinstance(tool_calls, list):
            tool_use_blocks = [openai_tool_call_to_anthropic(tool_call) for tool_call in tool_calls if isinstance(tool_call, dict)]
            blocks.extend(tool_use_blocks)
            if mapped_role == "assistant":
                pending_tool_use_ids = {block["id"] for block in tool_use_blocks if block.get("id")}
                accepting_tool_results = bool(pending_tool_use_ids)

        if blocks:
            append_anthropic_message(anthropic_messages, mapped_role, blocks)

    return "\n\n".join(part for part in system_parts if part), anthropic_messages


def openai_chat_to_anthropic(body: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    system, messages = openai_messages_to_anthropic(body.get("messages", []))
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or config.get("default_max_tokens", 4096)
    min_max_tokens = config.get("min_max_tokens")
    if min_max_tokens is not None and max_tokens < min_max_tokens:
        max_tokens = min_max_tokens

    anthropic_body: Dict[str, Any] = {
        "model": config.get("upstream_model") or body.get("model") or config.get("model"),
        "messages": messages,
        "max_tokens": max_tokens,
    }

    if system:
        anthropic_body["system"] = system

    for field in ("temperature", "top_p", "top_k"):
        if field in body and field not in ANTHROPIC_DROP_FIELDS:
            anthropic_body[field] = body[field]

    stop_sequences = body.get("stop")
    if isinstance(stop_sequences, str):
        anthropic_body["stop_sequences"] = [stop_sequences]
    elif isinstance(stop_sequences, list):
        anthropic_body["stop_sequences"] = stop_sequences

    tools = openai_tools_to_anthropic(body.get("tools"))
    if tools:
        anthropic_body["tools"] = tools

    tool_choice = openai_tool_choice_to_anthropic(body.get("tool_choice"))
    if tool_choice:
        anthropic_body["tool_choice"] = tool_choice

    if body.get("stream"):
        anthropic_body["stream"] = True

    extra_body = config.get("extra_body") or {}
    if isinstance(extra_body, dict):
        for key, value in extra_body.items():
            anthropic_body[key] = value

    return anthropic_body


def anthropic_stop_to_openai(stop_reason: Optional[str]) -> Optional[str]:
    return {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
        "refusal": "content_filter",
        "pause_turn": "stop",
        "model_context_window_exceeded": "length",
    }.get(stop_reason or "", stop_reason)


def anthropic_message_to_openai_response(message: Dict[str, Any], model: str) -> Dict[str, Any]:
    content_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    for block in message.get("content", []) or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            content_parts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=True),
                    },
                }
            )

    response_message: Dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if tool_calls:
        response_message["tool_calls"] = tool_calls

    usage = message.get("usage", {}) or {}
    return {
        "id": message.get("id") or f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": response_message,
                "finish_reason": anthropic_stop_to_openai(message.get("stop_reason")),
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


def openai_stream_chunk(model: str, delta: Dict[str, Any], finish_reason: Optional[str] = None) -> bytes:
    chunk = {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=True)}\n\n".encode("utf-8")


async def anthropic_stream_to_openai(upstream_response: httpx.Response, client: httpx.AsyncClient, model: str) -> AsyncIterator[bytes]:
    event_name: Optional[str] = None
    tool_indexes: Dict[int, int] = {}
    next_tool_index = 0
    stop_reason: Optional[str] = None
    has_content = False

    yield openai_stream_chunk(model, {"role": "assistant"})

    try:
        async for line in upstream_response.aiter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
                continue
            if not line.startswith("data:"):
                continue

            data = line.split(":", 1)[1].strip()
            if not data or data == "[DONE]":
                continue

            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            effective_event = event.get("type") or event_name
            if effective_event == "content_block_start":
                index = int(event.get("index", 0))
                block = event.get("content_block", {}) or {}
                if block.get("type") == "tool_use":
                    tool_index = next_tool_index
                    next_tool_index += 1
                    tool_indexes[index] = tool_index
                    has_content = True
                    yield openai_stream_chunk(
                        model,
                        {
                            "tool_calls": [
                                {
                                    "index": tool_index,
                                    "id": block.get("id"),
                                    "type": "function",
                                    "function": {"name": block.get("name"), "arguments": ""},
                                }
                            ]
                        },
                    )
            elif effective_event == "content_block_delta":
                index = int(event.get("index", 0))
                delta = event.get("delta", {}) or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    has_content = True
                    yield openai_stream_chunk(model, {"content": delta["text"]})
                elif delta.get("type") == "input_json_delta" and delta.get("partial_json"):
                    tool_index = tool_indexes.get(index, index)
                    has_content = True
                    yield openai_stream_chunk(
                        model,
                        {"tool_calls": [{"index": tool_index, "function": {"arguments": delta["partial_json"]}}]},
                    )
            elif effective_event == "message_delta":
                delta = event.get("delta", {}) or {}
                stop_reason = delta.get("stop_reason") or stop_reason
            elif effective_event == "message_stop":
                break

        # If the model only produced thinking blocks (e.g. extended thinking with no text output),
        # emit an empty content chunk so VS Code doesn't reject the response as having no choices.
        if not has_content:
            yield openai_stream_chunk(model, {"content": ""})

        logger.info("anthropic stream finished: stop_reason=%s has_content=%s", stop_reason, has_content)

        yield openai_stream_chunk(model, {}, anthropic_stop_to_openai(stop_reason) or "stop")
        yield b"data: [DONE]\n\n"
    finally:
        await upstream_response.aclose()
        await client.aclose()


def openai_content_to_responses(content: Any, role: str) -> Any:
    input_text_type = "output_text" if role == "assistant" else "input_text"

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return coerce_text(content)

    parts: List[Dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append({"type": input_text_type, "text": item})
            continue
        if not isinstance(item, dict):
            text = coerce_text(item)
            if text:
                parts.append({"type": input_text_type, "text": text})
            continue

        item_type = item.get("type")
        if item_type in ("text", "input_text", "output_text"):
            text = coerce_text(item.get("text"))
            if text:
                parts.append({"type": input_text_type, "text": text})
        elif item_type == "image_url":
            image_url = item.get("image_url", {}) or {}
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            if url:
                parts.append({"type": "input_image", "image_url": url})
        elif item_type == "input_image":
            url = item.get("image_url") or item.get("url")
            if url:
                parts.append({"type": "input_image", "image_url": url})

    return parts


def openai_messages_to_responses_input(messages: Any) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    instructions_parts: List[str] = []
    items: List[Dict[str, Any]] = []

    if not isinstance(messages, list):
        return None, []

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role == "system" or role == "developer":
            text = coerce_text(content) if not isinstance(content, list) else "\n".join(
                p.get("text", "") for p in openai_content_to_responses(content, "user") if isinstance(p, dict) and p.get("text")
            )
            if text:
                instructions_parts.append(text)
            continue

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id", ""),
                    "output": coerce_text(content),
                }
            )
            continue

        if role == "assistant":
            converted = openai_content_to_responses(content, "assistant")
            if converted:
                items.append({"role": "assistant", "content": converted})
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function", {}) or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tool_call.get("id") or f"call_{uuid4().hex}",
                        "name": function.get("name", "tool"),
                        "arguments": function.get("arguments") or "{}",
                    }
                )
            continue

        converted = openai_content_to_responses(content, "user")
        if converted:
            items.append({"role": "user", "content": converted})

    return "\n\n".join(p for p in instructions_parts if p) or None, items


def openai_tools_to_responses(tools: Any) -> List[Dict[str, Any]]:
    responses_tools: List[Dict[str, Any]] = []
    if not isinstance(tools, list):
        return responses_tools

    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function", {}) if tool.get("type") == "function" else tool
        name = function.get("name")
        if not name:
            continue
        responses_tools.append(
            {
                "type": "function",
                "name": name,
                "description": function.get("description", ""),
                "parameters": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return responses_tools


def openai_tool_choice_to_responses(tool_choice: Any) -> Any:
    if tool_choice in (None, "auto", "none", "required"):
        return tool_choice
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function", {}) or {}
        if function.get("name"):
            return {"type": "function", "name": function["name"]}
    return None


def openai_chat_to_responses(body: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    instructions, input_items = openai_messages_to_responses_input(body.get("messages", []))

    responses_body: Dict[str, Any] = {
        "model": config.get("upstream_model") or body.get("model") or config.get("model"),
        "input": input_items,
    }

    if instructions:
        responses_body["instructions"] = instructions

    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    if max_tokens is not None:
        responses_body["max_output_tokens"] = max_tokens

    tools = openai_tools_to_responses(body.get("tools"))
    if tools:
        responses_body["tools"] = tools

    tool_choice = openai_tool_choice_to_responses(body.get("tool_choice"))
    if tool_choice is not None:
        responses_body["tool_choice"] = tool_choice

    reasoning_effort = body.get("reasoning_effort")
    if reasoning_effort and reasoning_effort != "none":
        responses_body["reasoning"] = {"effort": reasoning_effort}

    if body.get("stream"):
        responses_body["stream"] = True

    extra_body = config.get("extra_body") or {}
    if isinstance(extra_body, dict):
        for key, value in extra_body.items():
            responses_body[key] = value

    return responses_body


def responses_status_to_openai_finish(status: Optional[str], has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_calls"
    if status == "incomplete":
        return "length"
    return "stop"


def responses_output_to_openai_message(output: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    for item in output or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "message":
            for block in item.get("content", []) or []:
                if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                    text_parts.append(block.get("text", ""))
        elif item_type == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id") or f"call_{uuid4().hex}",
                    "type": "function",
                    "function": {
                        "name": item.get("name", "tool"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )

    message: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message, bool(tool_calls)


def responses_to_openai_response(payload: Dict[str, Any], model: str) -> Dict[str, Any]:
    message, has_tool_calls = responses_output_to_openai_message(payload.get("output", []))
    usage = payload.get("usage", {}) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    return {
        "id": payload.get("id") or f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": responses_status_to_openai_finish(payload.get("status"), has_tool_calls),
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


async def responses_stream_to_openai(upstream_response: httpx.Response, client: httpx.AsyncClient, model: str) -> AsyncIterator[bytes]:
    tool_call_indexes: Dict[str, int] = {}
    next_tool_index = 0
    finish_reason = "stop"
    has_content = False

    yield openai_stream_chunk(model, {"role": "assistant"})

    try:
        async for line in upstream_response.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line.split(":", 1)[1].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            if event_type == "response.output_text.delta":
                delta = event.get("delta")
                if delta:
                    has_content = True
                    yield openai_stream_chunk(model, {"content": delta})
            elif event_type == "response.output_item.added":
                item = event.get("item", {}) or {}
                if item.get("type") == "function_call":
                    call_id = item.get("call_id") or item.get("id") or f"call_{uuid4().hex}"
                    tool_index = next_tool_index
                    next_tool_index += 1
                    tool_call_indexes[item.get("id") or call_id] = tool_index
                    finish_reason = "tool_calls"
                    has_content = True
                    yield openai_stream_chunk(
                        model,
                        {
                            "tool_calls": [
                                {
                                    "index": tool_index,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": item.get("name", "tool"), "arguments": ""},
                                }
                            ]
                        },
                    )
            elif event_type == "response.function_call_arguments.delta":
                item_id = event.get("item_id", "")
                tool_index = tool_call_indexes.get(item_id, 0)
                delta = event.get("delta")
                if delta:
                    has_content = True
                    yield openai_stream_chunk(
                        model,
                        {"tool_calls": [{"index": tool_index, "function": {"arguments": delta}}]},
                    )
            elif event_type == "response.completed":
                response_obj = event.get("response", {}) or {}
                if response_obj.get("status") == "incomplete" and finish_reason != "tool_calls":
                    finish_reason = "length"
            elif event_type == "response.incomplete":
                if finish_reason != "tool_calls":
                    finish_reason = "length"
            elif event_type == "error" or event_type == "response.failed":
                logger.info("responses stream error: %s", data)

        if not has_content:
            yield openai_stream_chunk(model, {"content": ""})

        yield openai_stream_chunk(model, {}, finish_reason)
        yield b"data: [DONE]\n\n"
    finally:
        await upstream_response.aclose()
        await client.aclose()


async def forward_openai_responses(body: Dict[str, Any], config: Dict[str, Any]) -> Response:
    model = body.get("model") or config.get("model") or "gpt"
    responses_body = openai_chat_to_responses(body, config)
    url = upstream_url(config, "/responses")
    headers = build_headers(config)
    params = upstream_query_params(config)
    is_stream = bool(responses_body.get("stream"))

    log_debug(config, "forward openai responses", model=responses_body.get("model"), url=url, stream=is_stream)

    if is_stream:
        client = httpx.AsyncClient(timeout=None)
        upstream_response = await send_with_connect_retry(
            client, config, stream=True, url=url, headers=headers, params=params, json=responses_body
        )
        log_debug(config, "upstream responses", status=upstream_response.status_code, content_type=upstream_response.headers.get("content-type"))

        if upstream_response.status_code >= 400:
            error_body = await upstream_response.aread()
            await upstream_response.aclose()
            await client.aclose()
            return Response(
                content=error_body,
                status_code=upstream_response.status_code,
                media_type=upstream_response.headers.get("content-type", "application/json"),
            )

        return StreamingResponse(
            responses_stream_to_openai(upstream_response, client, model),
            status_code=upstream_response.status_code,
            media_type="text/event-stream",
        )

    async with httpx.AsyncClient(timeout=None) as client:
        upstream_response = await send_with_connect_retry(
            client, config, stream=False, url=url, headers=headers, params=params, json=responses_body
        )

    log_debug(config, "upstream responses", status=upstream_response.status_code, content_type=upstream_response.headers.get("content-type"))

    if upstream_response.status_code >= 400:
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get("content-type", "application/json"),
        )

    payload = upstream_response.json()
    openai_payload = responses_to_openai_response(payload, model)
    return JSONResponse(content=openai_payload, status_code=200)


async def forward_openai_chat(body: Dict[str, Any], config: Dict[str, Any]) -> Response:
    body = sanitize_body(body, config)
    url = upstream_url(config, "/chat/completions")
    headers = build_headers(config)
    params = upstream_query_params(config)
    is_stream = bool(body.get("stream"))

    log_debug(config, "forward openai chat", model=body.get("model"), url=url, stream=is_stream)

    if is_stream:
        client = httpx.AsyncClient(timeout=None)

        upstream_response = await send_with_connect_retry(
            client, config, stream=True, url=url, headers=headers, params=params, json=body
        )
        log_debug(config, "upstream openai response", status=upstream_response.status_code, content_type=upstream_response.headers.get("content-type"))

        if upstream_response.status_code >= 400:
            error_body = await upstream_response.aread()
            await upstream_response.aclose()
            await client.aclose()

            return Response(
                content=error_body,
                status_code=upstream_response.status_code,
                media_type=upstream_response.headers.get(
                    "content-type",
                    "application/json",
                ),
            )

        async def stream_generator():
            try:
                async for line in upstream_response.aiter_lines():
                    if not line.startswith("data:"):
                        yield f"{line}\n".encode("utf-8")
                        continue

                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        yield b"data: [DONE]\n\n"
                        continue

                    try:
                        chunk = json.loads(data)
                    except (json.JSONDecodeError, ValueError):
                        yield f"{line}\n\n".encode("utf-8")
                        continue

                    for choice in chunk.get("choices", []) or []:
                        if isinstance(choice, dict) and isinstance(choice.get("delta"), dict):
                            choice["delta"] = normalize_openai_delta(choice["delta"])

                    yield f"data: {json.dumps(chunk, ensure_ascii=True)}\n\n".encode("utf-8")
            finally:
                await upstream_response.aclose()
                await client.aclose()

        return StreamingResponse(
            stream_generator(),
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get(
                "content-type",
                "text/event-stream",
            ),
        )

    async with httpx.AsyncClient(timeout=None) as client:
        upstream_response = await send_with_connect_retry(
            client, config, stream=False, url=url, headers=headers, params=params, json=body
        )

    log_debug(config, "upstream openai response", status=upstream_response.status_code, content_type=upstream_response.headers.get("content-type"))

    if upstream_response.status_code < 400:
        try:
            payload = upstream_response.json()
        except (json.JSONDecodeError, ValueError):
            payload = None

        if isinstance(payload, dict) and payload.get("choices"):
            changed = False
            for choice in payload.get("choices", []) or []:
                message = choice.get("message") if isinstance(choice, dict) else None
                if isinstance(message, dict) and isinstance(message.get("content"), list):
                    visible, thinking = normalize_openai_content(message["content"])
                    message["content"] = visible
                    if thinking and not message.get("reasoning_content"):
                        message["reasoning_content"] = thinking
                    changed = True
            if changed:
                return JSONResponse(content=payload, status_code=upstream_response.status_code)

    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get(
            "content-type",
            "application/json",
        ),
    )


async def forward_anthropic_chat(body: Dict[str, Any], config: Dict[str, Any]) -> Response:
    anthropic_body = openai_chat_to_anthropic(body, config)
    url = upstream_url(config, config.get("messages_path", "/messages"))
    headers = build_headers(config)
    params = upstream_query_params(config)
    is_stream = bool(anthropic_body.get("stream"))
    model = body.get("model") or config.get("model", "anthropic")

    log_debug(config, "forward anthropic chat", model=model, upstream_model=anthropic_body.get("model"), url=url, stream=is_stream)

    if is_stream:
        client = httpx.AsyncClient(timeout=None)
        upstream_response: Optional[httpx.Response] = None
        for attempt in range(3):
            upstream_response = await send_with_connect_retry(
                client, config, stream=True, url=url, headers=headers, params=params, json=anthropic_body
            )
            log_debug(
                config,
                "upstream anthropic response",
                status=upstream_response.status_code,
                content_type=upstream_response.headers.get("content-type"),
                attempt=attempt + 1,
            )

            if not should_retry_upstream(upstream_response) or attempt == 2:
                break

            delay = retry_after_seconds(upstream_response, 0.75 * (2 ** attempt))
            await upstream_response.aclose()
            log_debug(config, "retry anthropic stream", status=upstream_response.status_code, delay=delay)
            await asyncio.sleep(delay)

        if upstream_response is None:
            await client.aclose()
            return Response(content=b"", status_code=502, media_type="application/json")

        if upstream_response.status_code >= 400:
            error_body = await upstream_response.aread()
            await upstream_response.aclose()
            await client.aclose()
            return Response(
                content=error_body,
                status_code=upstream_response.status_code,
                media_type=upstream_response.headers.get("content-type", "application/json"),
            )

        return StreamingResponse(
            anthropic_stream_to_openai(upstream_response, client, model),
            status_code=upstream_response.status_code,
            media_type="text/event-stream",
        )

    async with httpx.AsyncClient(timeout=None) as client:
        upstream_response: Optional[httpx.Response] = None
        for attempt in range(3):
            upstream_response = await send_with_connect_retry(
                client, config, stream=False, url=url, headers=headers, params=params, json=anthropic_body
            )
            log_debug(
                config,
                "upstream anthropic response",
                status=upstream_response.status_code,
                content_type=upstream_response.headers.get("content-type"),
                attempt=attempt + 1,
            )

            if not should_retry_upstream(upstream_response) or attempt == 2:
                break

            delay = retry_after_seconds(upstream_response, 0.75 * (2 ** attempt))
            log_debug(config, "retry anthropic chat", status=upstream_response.status_code, delay=delay)
            await asyncio.sleep(delay)

    if upstream_response is None:
        return Response(content=b"", status_code=502, media_type="application/json")

    if upstream_response.status_code >= 400:
        log_debug(config, "upstream anthropic error body", status=upstream_response.status_code, body=upstream_response.text[:500])
        logger.error("upstream anthropic error %s: %s", upstream_response.status_code, upstream_response.text[:500])
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get("content-type", "application/json"),
        )

    return JSONResponse(anthropic_message_to_openai_response(upstream_response.json(), model))


# ---------------------------------------------------------------------------
# Anthropic-inbound direction: accept native Anthropic /v1/messages requests
# (e.g. from Claude Code) and forward them to an OpenAI-compatible upstream
# such as LM Studio, translating tools and tool calls in both directions.
# ---------------------------------------------------------------------------


def anthropic_content_to_openai(content: Any) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (text, tool_calls, tool_results) extracted from an Anthropic content value."""
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    tool_results: List[Dict[str, Any]] = []

    if isinstance(content, str):
        return content, tool_calls, tool_results
    if not isinstance(content, list):
        return coerce_text(content), tool_calls, tool_results

    for block in content:
        if not isinstance(block, dict):
            text = coerce_text(block)
            if text:
                text_parts.append(text)
            continue

        block_type = block.get("type")
        if block_type == "text":
            text = coerce_text(block.get("text"))
            if text:
                text_parts.append(text)
        elif block_type == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id") or f"call_{uuid4().hex}",
                    "type": "function",
                    "function": {
                        "name": block.get("name", "tool"),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=True),
                    },
                }
            )
        elif block_type == "tool_result":
            result_content = block.get("content")
            if isinstance(result_content, list):
                result_text = "\n".join(
                    coerce_text(part.get("text")) if isinstance(part, dict) and part.get("type") == "text" else coerce_text(part)
                    for part in result_content
                )
            else:
                result_text = coerce_text(result_content)
            tool_results.append(
                {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": result_text,
                }
            )

    return "\n".join(text_parts), tool_calls, tool_results


def anthropic_system_to_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = [
            coerce_text(block.get("text")) if isinstance(block, dict) else coerce_text(block)
            for block in system
        ]
        return "\n".join(part for part in parts if part)
    return coerce_text(system) if system else ""


def anthropic_tools_to_openai(tools: Any) -> List[Dict[str, Any]]:
    openai_tools: List[Dict[str, Any]] = []
    if not isinstance(tools, list):
        return openai_tools
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return openai_tools


def anthropic_tool_choice_to_openai(tool_choice: Any) -> Any:
    if not isinstance(tool_choice, dict):
        return None
    choice_type = tool_choice.get("type")
    if choice_type == "auto":
        return "auto"
    if choice_type == "any":
        return "required"
    if choice_type == "none":
        return "none"
    if choice_type == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    return None


def anthropic_request_to_openai(body: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    openai_messages: List[Dict[str, Any]] = []

    system_text = anthropic_system_to_text(body.get("system"))
    if system_text:
        openai_messages.append({"role": "system", "content": system_text})

    for message in body.get("messages", []) or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        text, tool_calls, tool_results = anthropic_content_to_openai(message.get("content"))

        if role == "assistant":
            assistant_message: Dict[str, Any] = {"role": "assistant"}
            assistant_message["content"] = text or None
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            openai_messages.append(assistant_message)
        else:
            # user turn: tool_result blocks become standalone tool messages
            if text:
                openai_messages.append({"role": "user", "content": text})
            for result in tool_results:
                openai_messages.append(result)

    openai_body: Dict[str, Any] = {
        "model": config.get("upstream_model") or body.get("model") or config.get("model"),
        "messages": openai_messages,
        "stream": bool(body.get("stream")),
    }

    max_tokens = body.get("max_tokens") or config.get("default_max_tokens")
    if max_tokens:
        openai_body["max_tokens"] = max_tokens

    for field in ("temperature", "top_p"):
        if field in body:
            openai_body[field] = body[field]

    stop_sequences = body.get("stop_sequences")
    if stop_sequences:
        openai_body["stop"] = stop_sequences

    tools = anthropic_tools_to_openai(body.get("tools"))
    if tools:
        openai_body["tools"] = tools
        tool_choice = anthropic_tool_choice_to_openai(body.get("tool_choice"))
        if tool_choice is not None:
            openai_body["tool_choice"] = tool_choice

    return openai_body


def openai_finish_to_anthropic_stop(finish_reason: Optional[str]) -> Optional[str]:
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "content_filter": "refusal",
    }.get(finish_reason or "", "end_turn")


def openai_response_to_anthropic_message(payload: Dict[str, Any], model: str) -> Dict[str, Any]:
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message", {}) or {}
    blocks: List[Dict[str, Any]] = []

    text = message.get("content")
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})

    for tool_call in message.get("tool_calls") or []:
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function", {}) or {}
        arguments = function.get("arguments") or "{}"
        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            parsed = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_call.get("id") or f"toolu_{uuid4().hex}",
                "name": function.get("name", "tool"),
                "input": parsed or {},
            }
        )

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    usage = payload.get("usage", {}) or {}
    return {
        "id": payload.get("id") or f"msg_{uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": openai_finish_to_anthropic_stop(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _sse(event: str, data: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n".encode("utf-8")


async def openai_stream_to_anthropic(
    upstream_response: httpx.Response, client: httpx.AsyncClient, model: str
) -> AsyncIterator[bytes]:
    message_id = f"msg_{uuid4().hex}"
    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    text_block_open = False
    text_block_index = 0
    # Map OpenAI tool_call index -> anthropic content block index
    tool_block_indexes: Dict[int, int] = {}
    next_block_index = 1
    finish_reason: Optional[str] = None
    output_tokens = 0

    def open_text_block() -> List[bytes]:
        nonlocal text_block_open
        events: List[bytes] = []
        if not text_block_open:
            events.append(
                _sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": text_block_index, "content_block": {"type": "text", "text": ""}},
                )
            )
            text_block_open = True
        return events

    try:
        async for line in upstream_response.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line.split(":", 1)[1].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            choice = (event.get("choices") or [{}])[0]
            delta = choice.get("delta", {}) or {}
            if choice.get("finish_reason"):
                finish_reason = choice.get("finish_reason")

            content_piece = delta.get("content")
            if isinstance(content_piece, str) and content_piece:
                for ev in open_text_block():
                    yield ev
                output_tokens += 1
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": text_block_index,
                        "delta": {"type": "text_delta", "text": content_piece},
                    },
                )

            for tool_call in delta.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                oi = tool_call.get("index", 0)
                function = tool_call.get("function", {}) or {}
                if oi not in tool_block_indexes:
                    block_index = next_block_index
                    next_block_index += 1
                    tool_block_indexes[oi] = block_index
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tool_call.get("id") or f"toolu_{uuid4().hex}",
                                "name": function.get("name", "tool"),
                                "input": {},
                            },
                        },
                    )
                block_index = tool_block_indexes[oi]
                arguments = function.get("arguments")
                if arguments:
                    yield _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "input_json_delta", "partial_json": arguments},
                        },
                    )

        if text_block_open:
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": text_block_index})
        for block_index in tool_block_indexes.values():
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": block_index})

        yield _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": openai_finish_to_anthropic_stop(finish_reason), "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
        yield _sse("message_stop", {"type": "message_stop"})
    finally:
        await upstream_response.aclose()
        await client.aclose()


async def forward_openai_from_anthropic(body: Dict[str, Any], config: Dict[str, Any]) -> Response:
    openai_body = anthropic_request_to_openai(body, config)
    url = upstream_url(config, "/chat/completions")
    headers = build_headers(config)
    params = upstream_query_params(config)
    is_stream = bool(openai_body.get("stream"))
    model = body.get("model") or config.get("model", "lmstudio")

    log_debug(config, "forward anthropic->openai", model=model, upstream_model=openai_body.get("model"), url=url, stream=is_stream)

    if is_stream:
        client = httpx.AsyncClient(timeout=None)
        upstream_response = await send_with_connect_retry(
            client, config, stream=True, url=url, headers=headers, params=params, json=openai_body
        )
        log_debug(config, "upstream openai (anthropic-in) response", status=upstream_response.status_code)

        if upstream_response.status_code >= 400:
            error_body = await upstream_response.aread()
            await upstream_response.aclose()
            await client.aclose()
            return Response(
                content=error_body,
                status_code=upstream_response.status_code,
                media_type=upstream_response.headers.get("content-type", "application/json"),
            )

        return StreamingResponse(
            openai_stream_to_anthropic(upstream_response, client, model),
            status_code=upstream_response.status_code,
            media_type="text/event-stream",
        )

    async with httpx.AsyncClient(timeout=None) as client:
        upstream_response = await send_with_connect_retry(
            client, config, stream=False, url=url, headers=headers, params=params, json=openai_body
        )

    log_debug(config, "upstream openai (anthropic-in) response", status=upstream_response.status_code)

    if upstream_response.status_code >= 400:
        logger.error("upstream openai error %s: %s", upstream_response.status_code, upstream_response.text[:500])
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get("content-type", "application/json"),
        )

    return JSONResponse(openai_response_to_anthropic_message(upstream_response.json(), model))


@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "Copilot Python proxy is running",
        "openai_compatible_base_url": "http://127.0.0.1:8787/v1"
    }


@app.get("/v1/models")
async def models():
    config = get_config()

    return JSONResponse(
        {
            "object": "list",
            "data": openai_models(config),
        }
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    config = get_config()

    body = await request.json()
    route = route_config(config, body.get("model"))
    provider = route.get("provider", "openai")

    if provider == "anthropic":
        return await forward_anthropic_chat(body, route)

    # Some models (e.g. gpt-6-astra) can't use function tools on /chat/completions and
    # must go through the Responses API. Route them there, translating request/response.
    use_responses_api = route.get("use_responses_api", False)
    responses_only_with_tools = route.get("responses_api_only_with_tools", True)
    if use_responses_api and (not responses_only_with_tools or body.get("tools")):
        return await forward_openai_responses(body, route)

    return await forward_openai_chat(body, route)


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    """
    Accept native Anthropic Messages API requests (e.g. from Claude Code) and
    forward them to an OpenAI-compatible upstream (e.g. LM Studio), translating
    tools and tool calls in both directions.
    """
    config = get_config()

    body = await request.json()
    route = route_config(config, body.get("model"))
    return await forward_openai_from_anthropic(body, route)


@app.post("/v1/responses")
async def responses(request: Request):
    """
    Optional support in case the client uses OpenAI's newer Responses API.
    """
    config = get_config()

    body = await request.json()
    body = sanitize_body(body, config)

    url = upstream_url(config, "/responses")
    headers = build_headers(config)
    params = upstream_query_params(config)

    async with httpx.AsyncClient(timeout=None) as client:
        upstream_response = await client.post(
            url,
            headers=headers,
            params=params,
            json=body,
        )

    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get(
            "content-type",
            "application/json",
        ),
    )
