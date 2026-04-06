#!/usr/bin/env python3
"""
OpenAI-compatible API server using TurboQuant KV cache on MLX.

Usage:
    ./.venv/bin/pip install fastapi uvicorn
    ./.venv/bin/python server.py

Then point your coding CLI at http://localhost:8080/v1
"""
from __future__ import annotations

import time
import uuid
import threading
import json
import re
from typing import Optional

import mlx.core as mx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from mlx_lm.models.cache import make_prompt_cache

from turboquant_mlx.cache import TurboQuantConfig
from turboquant_mlx.generation import _step, maybe_convert_cache
from turboquant_mlx.loaders import load_model
from turboquant_mlx.runtime import patch_attention_dispatch

# ── Config ───────────────────────────────────────────────────────────────
MODEL_ID = "mlx-community/Qwen3.5-35B-A3B-4bit"
BACKEND = "turboquant"  # "baseline", "mlx_quant", or "turboquant"
KV_BITS = 4
KV_GROUP_SIZE = 64
MAX_TOKENS_DEFAULT = 1024
PREFILL_STEP = 2048
HOST = "0.0.0.0"
PORT = 8080

# ── Globals (loaded once) ────────────────────────────────────────────────
model = None
tokenizer = None
turbo_config = None
generate_lock = threading.Lock()

app = FastAPI(title="TurboQuant MLX Server")


# ── Request / Response schemas ───────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[dict]] = None


class ToolFunction(BaseModel):
    name: str
    description: Optional[str] = ""
    parameters: Optional[dict] = None


class Tool(BaseModel):
    type: str = "function"
    function: ToolFunction


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[Message]
    max_tokens: Optional[int] = Field(default=MAX_TOKENS_DEFAULT)
    temperature: Optional[float] = Field(default=0.7)
    top_p: Optional[float] = Field(default=1.0)
    stream: Optional[bool] = Field(default=False)
    stop: Optional[list[str] | str] = None
    tools: Optional[list[Tool]] = None
    tool_choice: Optional[str | dict] = "auto"


# ── Helpers ──────────────────────────────────────────────────────────────
def build_prompt(messages: list[Message], tools: list[Tool] | None = None) -> str:
    msg_dicts = []
    for m in messages:
        d: dict = {"role": m.role}
        if m.role == "assistant" and m.tool_calls:
            # Reconstruct assistant message with tool calls as Qwen expects
            parts = []
            for tc in m.tool_calls:
                fn = tc["function"]
                args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                param_strs = [f"<parameter={k}>\n{v}\n</parameter>" for k, v in args.items()]
                parts.append(
                    "<tool_call >\n"
                    f"<function={fn['name']}>\n"
                    + "\n".join(param_strs) + "\n"
                    f"</function>\n"
                    "</tool_call >"
                )
            d["content"] = (m.content or "") + "\n".join(parts)
        elif m.role == "tool":
            d["role"] = "user"
            d["content"] = f"\n{m.content}\n"
        else:
            d["content"] = m.content or ""
        msg_dicts.append(d)

    tools_param = None
    if tools:
        tools_param = [t.model_dump(exclude_none=True) for t in tools]

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            msg_dicts, tools=tools_param, tokenize=False, add_generation_prompt=True
        )
    # Fallback
    parts = []
    for m in msg_dicts:
        if m["role"] == "user":
            parts.append(f"User: {m['content']}")
        elif m["role"] == "assistant":
            parts.append(f"Assistant: {m['content']}")
        else:
            parts.append(f"{m['role']}: {m['content']}")
    parts.append("Assistant:")
    return "\n".join(parts)


def sample_token(logits, temperature: float = 0.7, top_p: float = 1.0):
    if temperature <= 0:
        return mx.argmax(logits, axis=-1)

    logits = logits / temperature

    if top_p < 1.0:
        sorted_indices = mx.argsort(-logits, axis=-1)
        sorted_logits = mx.take_along_axis(logits, sorted_indices, axis=-1)
        probs = mx.softmax(sorted_logits, axis=-1)
        cumulative = mx.cumsum(probs, axis=-1)
        mask = cumulative - probs > top_p
        sorted_logits = mx.where(mask, float("-inf"), sorted_logits)
        logits = mx.zeros_like(logits)
        logits = logits.at[sorted_indices].add(sorted_logits)

    probs = mx.softmax(logits, axis=-1)
    return mx.random.categorical(logits)


def generate_stream(messages: list[Message], max_tokens: int, temperature: float, top_p: float, stop: list[str] | None, tools: list[Tool] | None = None):
    """Yield generated tokens one at a time."""
    prompt_text = build_prompt(messages, tools=tools)
    tokens = tokenizer.encode(prompt_text, return_tensors="mlx")[0]

    prompt_cache = make_prompt_cache(model)

    # Prefill
    processed = 0
    while tokens.size - processed > 1:
        remaining = (tokens.size - processed) - 1
        n = min(PREFILL_STEP, remaining)
        model(tokens[processed : processed + n][None], cache=prompt_cache)
        maybe_convert_cache(prompt_cache, BACKEND, 0, KV_BITS, KV_GROUP_SIZE, turbo_config)
        mx.eval([c.state for c in prompt_cache])
        processed += n

    # First token
    logits = model(tokens[processed:][None], cache=prompt_cache)
    logits = logits[:, -1, :]
    maybe_convert_cache(prompt_cache, BACKEND, 0, KV_BITS, KV_GROUP_SIZE, turbo_config)
    next_token = sample_token(logits.squeeze(0), temperature, top_p)

    stop_sequences = stop or []
    # Add implicit stop for tool call close tag so generation stops cleanly
    if tools:
        stop_sequences = stop_sequences + ["</tool_call >"]
    generated_text = ""
    eos_id = tokenizer.eos_token_id

    for _ in range(max_tokens):
        tok_id = int(next_token.item())
        if tok_id == eos_id:
            break

        piece = tokenizer.decode([tok_id])
        generated_text += piece

        # Check stop sequences
        should_stop = False
        for s in stop_sequences:
            if s in generated_text:
                # Trim to before the stop sequence
                piece = piece[: piece.find(s)] if s in piece else ""
                should_stop = True
                break

        if piece:
            yield piece

        if should_stop:
            break

        logits = model(next_token[None, None] if next_token.ndim == 0 else next_token[None], cache=prompt_cache)
        logits = logits[:, -1, :]
        maybe_convert_cache(prompt_cache, BACKEND, 0, KV_BITS, KV_GROUP_SIZE, turbo_config)
        next_token = sample_token(logits.squeeze(0), temperature, top_p)


# ── Tool-call parsing (Qwen3.5 format) ────────────────────────────────────
TOOL_CALL_OPEN = re.compile(r"<tool_call\s*>")
TOOL_CALL_CLOSE = re.compile(r"</tool_call\s*>")
FUNC_TAG = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
PARAM_TAG = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)


def parse_tool_calls(text: str) -> tuple[list[dict], str | None]:
    """Parse Qwen3.5 tool-call blocks from model output.

    Returns (tool_calls, content) where:
      - tool_calls: list of OpenAI-format tool call dicts (or empty)
      - content: any text before the first tool call (or None)
    """
    # Find the first <tool_call > marker
    open_match = TOOL_CALL_OPEN.search(text)
    if not open_match:
        return [], None

    content = text[:open_match.start()].strip() or None

    tool_calls = []
    remaining = text[open_match.start():]

    while remaining:
        # Find next <tool_call >...</tool_call > block
        open_m = TOOL_CALL_OPEN.search(remaining)
        if not open_m:
            break
        close_m = TOOL_CALL_CLOSE.search(remaining, open_m.end())
        if not close_m:
            # Incomplete tool call — treat rest as text
            break

        block = remaining[open_m.end():close_m.start()]

        func_m = FUNC_TAG.search(block)
        if not func_m:
            remaining = remaining[close_m.end():]
            continue

        func_name = func_m.group(1).strip()
        func_body = func_m.group(2)

        # Parse parameters
        args = {}
        for pm in PARAM_TAG.finditer(func_body):
            args[pm.group(1).strip()] = pm.group(2).strip()

        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": func_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })

        remaining = remaining[close_m.end():]

    if not tool_calls:
        return [], None

    return tool_calls, content


# ── Endpoints ────────────────────────────────────────────────────────────
@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


def _normalize_stop(stop):
    if isinstance(stop, list):
        return stop
    if stop:
        return [stop]
    return None


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    stop_seqs = _normalize_stop(req.stop)

    if req.stream:
        def event_stream():
            with generate_lock:
                collected = ""
                has_tools = req.tools is not None and len(req.tools) > 0

                for piece in generate_stream(
                    req.messages,
                    req.max_tokens or MAX_TOKENS_DEFAULT,
                    req.temperature or 0.7,
                    req.top_p or 1.0,
                    stop_seqs,
                    tools=req.tools,
                ):
                    collected += piece

                    if has_tools and TOOL_CALL_OPEN.search(collected):
                        continue  # buffer until full tool call arrives

                    if has_tools:
                        # Hold if buffer might be start of a tool call tag
                        partial = collected.rstrip()
                        if "<" in partial.split("\n")[-1]:
                            continue
                        # Safe to emit text
                        if piece:
                            chunk = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                            }
                            yield f"data: {_json_dumps(chunk)}\n\n"
                            collected = ""
                    else:
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        yield f"data: {_json_dumps(chunk)}\n\n"

                # After generation: check for tool calls in any remaining buffered text
                if has_tools and collected.strip():
                    tool_calls, pre_content = parse_tool_calls(collected)
                    if tool_calls:
                        if pre_content:
                            chunk = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"content": pre_content}, "finish_reason": None}],
                            }
                            yield f"data: {_json_dumps(chunk)}\n\n"

                        tc_chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": i,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["function"]["name"],
                                                "arguments": tc["function"]["arguments"],
                                            },
                                        }
                                        for i, tc in enumerate(tool_calls)
                                    ],
                                },
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {_json_dumps(tc_chunk)}\n\n"

                        final = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        }
                        yield f"data: {_json_dumps(final)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                # Final chunk (no tool calls)
                final = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {_json_dumps(final)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Non-streaming
    with generate_lock:
        pieces = list(generate_stream(
            req.messages,
            req.max_tokens or MAX_TOKENS_DEFAULT,
            req.temperature or 0.7,
            req.top_p or 1.0,
            stop_seqs,
            tools=req.tools,
        ))
    full_text = "".join(pieces)

    # Check for tool calls
    has_tools = req.tools is not None and len(req.tools) > 0
    if has_tools and full_text.strip():
        tool_calls, pre_content = parse_tool_calls(full_text)
        if tool_calls:
            return {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": pre_content,
                        "tool_calls": tool_calls,
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": len(pieces),
                    "total_tokens": len(pieces),
                },
            }

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(pieces),
            "total_tokens": len(pieces),
        },
    }


def _json_dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


# ── Startup ──────────────────────────────────────────────────────────────
@app.on_event("startup")
def startup():
    global model, tokenizer, turbo_config
    print(f"Loading {MODEL_ID} ...")
    t0 = time.time()
    model, tokenizer, _ = load_model(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    patch_attention_dispatch()
    turbo_config = TurboQuantConfig(bits=KV_BITS, group_size=KV_GROUP_SIZE)
    print(f"Backend: {BACKEND} | KV bits: {KV_BITS} | Group size: {KV_GROUP_SIZE}")
    print(f"Server ready at http://localhost:{PORT}/v1")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
