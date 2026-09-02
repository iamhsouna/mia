#!/usr/bin/env python3
"""Measure decode speed (tokens/s) of an OpenAI-compatible server.

Uses the non-streaming endpoint's usage.completion_tokens for an exact token
count, timed over the whole request. Prompt is kept small so prefill time is
negligible and wall time ≈ pure decode time.
"""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "qwen3.8-27b-exl3-3.5bpw-wm"

PROMPT = ("Write a detailed essay about the history of computing. "
          "Include specific facts, names, pioneers, and dates.")
MAX_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 512

req = urllib.request.Request(
    BASE,
    data=json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.8,
    }).encode(),
    headers={"Content-Type": "application/json"},
)

t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=900) as resp:
    data = json.load(resp)
t_elapsed = time.perf_counter() - t0

prompt_toks = data["usage"]["prompt_tokens"]
completion_toks = data["usage"]["completion_tokens"]
content = data["choices"][0]["message"]["content"]
reasoning = data["choices"][0]["message"].get("reasoning_content", "")

print(f"prompt tokens        : {prompt_toks}")
print(f"completion tokens    : {completion_toks}  (reasoning={len(reasoning.split()):,} words -> ~{len(reasoning)//4} tok)")
print(f"total tokens         : {prompt_toks + completion_toks}")
print(f"elapsed (prefill+decode): {t_elapsed:.2f}s")
print(f"decoded text words   : {len(content.split()):,}")
if t_elapsed > 0:
    print(f"overall t/s          : {(prompt_toks + completion_toks) / t_elapsed:.1f}")
    print(f"decode t/s (completion_tokens / elapsed): {completion_toks / t_elapsed:.1f}")