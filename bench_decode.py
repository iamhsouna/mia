#!/usr/bin/env python3
"""Measure decode speed (tokens/s) of an OpenAI-compatible server.

Uses the non-streaming endpoint's usage.completion_tokens for an exact token
count, timed over the whole request. Prompt is kept small so prefill time is
negligible and wall time ≈ pure decode time.
"""
import argparse
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "qwen3.8-27b-exl3-3.5bpw-wm"

PROMPT = (
    "Write a detailed essay about the history of computing. "
    "Include specific facts, names, pioneers, and dates."
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Measure decode speed (tokens/s) of an OpenAI-compatible server."
    )
    ap.add_argument(
        "max_tokens",
        nargs="?",
        type=int,
        default=512,
        help="Maximum completion tokens to generate (default: 512)",
    )
    ap.add_argument("--url", default=BASE, help=f"Chat completions endpoint (default: {BASE})")
    ap.add_argument("--model", default=MODEL, help=f"Model ID to request (default: {MODEL})")
    ap.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (default: 0.8)")
    ap.add_argument("--timeout", type=int, default=900, help="HTTP timeout in seconds (default: 900)")
    return ap.parse_args(argv)


def build_payload(model, max_tokens, prompt=PROMPT, temperature=0.8):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }


def format_report(data, t_elapsed):
    usage = data["usage"]
    prompt_toks = usage["prompt_tokens"]
    completion_toks = usage["completion_tokens"]
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""

    lines = [
        f"prompt tokens        : {prompt_toks}",
        f"completion tokens    : {completion_toks}  (reasoning={len(reasoning.split()):,} words -> ~{len(reasoning) // 4} tok)",
        f"total tokens         : {prompt_toks + completion_toks}",
        f"elapsed (prefill+decode): {t_elapsed:.2f}s",
        f"decoded text words   : {len(content.split()):,}",
    ]
    if t_elapsed > 0:
        lines.append(f"overall t/s          : {(prompt_toks + completion_toks) / t_elapsed:.1f}")
        lines.append(f"decode t/s (completion_tokens / elapsed): {completion_toks / t_elapsed:.1f}")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    payload = build_payload(args.model, args.max_tokens, temperature=args.temperature)
    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        data = json.load(resp)
    t_elapsed = time.perf_counter() - t0
    print(format_report(data, t_elapsed))


if __name__ == "__main__":
    main()
