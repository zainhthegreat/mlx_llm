#!/usr/bin/env python3
"""
Interactive chat with mlx-community/Qwen3.5-35B-A3B-4bit using TurboQuant KV cache.
Keeps the model loaded and reuses the KV cache across turns.
"""
from __future__ import annotations

import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from turboquant_mlx.cache import TurboQuantConfig
from turboquant_mlx.generation import maybe_convert_cache
from turboquant_mlx.loaders import load_model
from turboquant_mlx.runtime import patch_attention_dispatch

MODEL = "mlx-community/Qwen3.5-35B-A3B-4bit"
BACKEND = "turboquant"  # "baseline", "mlx_quant", or "turboquant"
KV_BITS = 4
KV_GROUP_SIZE = 64
MAX_TOKENS = 4096
PREFILL_STEP = 4096
TEMPERATURE = 0.6
TOP_P = 0.9

SYSTEM_PROMPT = (
    "You are an expert coding assistant. You write clean, efficient, well-structured code. "
    "When given a coding task, you produce complete, working implementations. "
    "You explain your reasoning briefly when asked, but default to writing code. "
    "You are thorough — you handle edge cases, use proper error handling, and follow best practices."
)


def sample_token(logits, temperature: float = TEMPERATURE, top_p: float = TOP_P):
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

    return mx.random.categorical(logits)


def build_prompt(tokenizer, messages: list[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    # Fallback for older tokenizers
    parts = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"{role}: {content}")
    parts.append("Assistant:")
    return "\n".join(parts)


def main():
    print(f"Loading {MODEL} ...")
    t0 = time.time()
    model, tokenizer, _ = load_model(MODEL)
    print(f"Loaded in {time.time() - t0:.2f}s")
    print(f"Backend: {BACKEND} | KV bits: {KV_BITS} | Group size: {KV_GROUP_SIZE}")
    print(f"Temperature: {TEMPERATURE} | Top-P: {TOP_P} | Max tokens: {MAX_TOKENS}")
    print("Type your message and press Enter. Press Ctrl+C to exit.\n")

    patch_attention_dispatch()
    turbo_config = TurboQuantConfig(bits=KV_BITS, group_size=KV_GROUP_SIZE)

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    prompt_cache = None
    prev_token_count = 0

    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_text:
            continue

        messages.append({"role": "user", "content": user_text})
        prompt_text = build_prompt(tokenizer, messages)
        tokens = tokenizer.encode(prompt_text, return_tensors="mlx")[0]

        if prompt_cache is None:
            prompt_cache = make_prompt_cache(model)
            tokens_to_process = tokens
        else:
            # Only feed the new tokens since the last turn
            tokens_to_process = tokens[prev_token_count:]

        if tokens_to_process.size == 0:
            tokens_to_process = tokens[-1:]

        # Prefill (process all but the last new token in chunks)
        processed = 0
        while tokens_to_process.size - processed > 1:
            remaining = (tokens_to_process.size - processed) - 1
            n_to_process = min(PREFILL_STEP, remaining)
            model(tokens_to_process[processed : processed + n_to_process][None], cache=prompt_cache)
            maybe_convert_cache(prompt_cache, BACKEND, 0, KV_BITS, KV_GROUP_SIZE, turbo_config)
            mx.eval([c.state for c in prompt_cache])
            processed += n_to_process

        # Generate first token
        logits = model(tokens_to_process[processed:][None], cache=prompt_cache)
        logits = logits[:, -1, :]
        maybe_convert_cache(prompt_cache, BACKEND, 0, KV_BITS, KV_GROUP_SIZE, turbo_config)
        next_token = sample_token(logits.squeeze(0))
        generated = [int(next_token.item())]

        # Stream first token
        print("\nAssistant: ", end="", flush=True)
        piece = tokenizer.decode(generated)
        print(piece, end="", flush=True)

        # Generate and stream remaining tokens
        for _ in range(MAX_TOKENS - 1):
            logits = model(next_token[None, None], cache=prompt_cache)
            logits = logits[:, -1, :]
            maybe_convert_cache(prompt_cache, BACKEND, 0, KV_BITS, KV_GROUP_SIZE, turbo_config)
            next_token = sample_token(logits.squeeze(0))
            tok = int(next_token.item())
            if tok == tokenizer.eos_token_id:
                break
            generated.append(tok)
            piece = tokenizer.decode([tok])
            print(piece, end="", flush=True)

        print()  # newline after response

        response = tokenizer.decode(generated)
        messages.append({"role": "assistant", "content": response})
        prev_token_count = int(tokens.size) + len(generated)


if __name__ == "__main__":
    main()
