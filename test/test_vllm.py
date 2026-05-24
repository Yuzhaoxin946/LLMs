#!/usr/bin/env python3
"""Interactive multi-turn chat test for the local vLLM service."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from LLMs.vllm_api import VLLM_API  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start an interactive multi-turn chat with a served vLLM model."
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="Qwen3-32B",
        help="Served model name.",
    )
    parser.add_argument(
        "port",
        nargs="?",
        type=int,
        default=8331,
        help="vLLM server port.",
    )
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    api = VLLM_API(
        base_url=f"http://127.0.0.1:{args.port}/v1",
        model=args.model,
        max_tokens=1024,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        presence_penalty=0.0,
        timeout=180.0,
        max_retries=0,
        enable_thinking=False,
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "你是一个简洁、准确的中文助手。默认不要展示思考过程。",
        }
    ]

    print(f"base_url: {api.base_url}")
    print(f"model: {args.model}")
    print("thinking: disabled by prompt; chat_template flag is not forced")
    print("commands: /exit to quit, /clear to reset context")

    turn = 0
    while True:
        try:
            prompt = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            return 0
        if prompt == "/clear":
            messages = messages[:1]
            print("context cleared")
            continue

        turn += 1
        messages.append({"role": "user", "content": prompt})
        result = await api.chat(
            messages,
            request_id=f"turn-{turn}",
            enable_thinking=None,
        )
        if result["error"]:
            messages.pop()
            print(
                f"ERROR: {result['error']['type']}: {result['error']['message']}",
                file=sys.stderr,
            )
            continue

        answer = (result.get("content") or "").strip()
        messages.append({"role": "assistant", "content": answer})

        print("\nAssistant>")
        print(answer)
        print(f"\nlatency_s={result['latency_s']:.3f} usage={result['usage']}")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
