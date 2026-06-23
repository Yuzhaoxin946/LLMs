#!/usr/bin/env python3
"""Measure vLLM chat output-token throughput with concurrent threads."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:
    from LLMs.vllm_api import VLLM_API


DEFAULT_SYSTEM_PROMPT = (
    "You are a concise and accurate assistant. Do not reveal hidden reasoning."
)
DEFAULT_PROMPT = (
    "Write a detailed, structured explanation of how to benchmark the output "
    "token throughput of a local large language model inference service. "
    "Include practical metrics, concurrency considerations, and common pitfalls."
)


@dataclass(frozen=True)
class BenchmarkConfig:
    base_url: str
    api_key: str
    model: str
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    presence_penalty: float
    timeout: float
    max_retries: int
    enable_thinking: bool
    system_prompt: str
    prompt: str


@dataclass(frozen=True)
class ChatRun:
    request_id: str
    latency_s: float
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    finish_reason: str | None
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True)
class WorkerFailure:
    worker_index: int
    error_type: str
    error_message: str


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run many threaded VLLM_API.chat calls and report output-token "
            "throughput."
        )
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
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL. Defaults to http://127.0.0.1:PORT/v1.",
    )
    parser.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key for the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--requests",
        type=positive_int,
        default=100,
        help="Total number of chat requests to run.",
    )
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=8,
        help="Number of client threads. Each thread owns one VLLM_API instance.",
    )
    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=512,
        help="max_tokens for each chat request.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling top_p.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Sampling top_k passed through extra_body.",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="Presence penalty for each chat request.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-request client timeout in seconds.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="OpenAI client max_retries.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable chat_template thinking mode when the served model supports it.",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt used for every request.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="User prompt used for every request.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> BenchmarkConfig:
    base_url = args.base_url or f"http://127.0.0.1:{args.port}/v1"
    return BenchmarkConfig(
        base_url=base_url,
        api_key=args.api_key,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
        timeout=args.timeout,
        max_retries=args.max_retries,
        enable_thinking=args.enable_thinking,
        system_prompt=args.system_prompt,
        prompt=args.prompt,
    )


def partition_request_ids(total_requests: int, worker_count: int) -> list[list[int]]:
    partitions: list[list[int]] = [[] for _ in range(worker_count)]
    for request_id in range(1, total_requests + 1):
        partitions[(request_id - 1) % worker_count].append(request_id)
    return partitions


def build_messages(config: BenchmarkConfig) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": config.prompt},
    ]


def usage_int(usage: Any, key: str) -> int:
    if not isinstance(usage, Mapping):
        return 0
    value = usage.get(key)
    if value is None:
        return 0
    return int(value)


def chat_run_from_result(result: Mapping[str, Any]) -> ChatRun:
    request_id = str(result.get("request_id") or "")
    latency_s = float(result.get("latency_s") or 0.0)
    usage = result.get("usage")
    error = result.get("error")

    if isinstance(error, Mapping):
        error_type = str(error.get("type") or "UnknownError")
        error_message = str(error.get("message") or "")
    else:
        error_type = None
        error_message = None

    finish_reason = result.get("finish_reason")
    return ChatRun(
        request_id=request_id,
        latency_s=latency_s,
        completion_tokens=usage_int(usage, "completion_tokens"),
        prompt_tokens=usage_int(usage, "prompt_tokens"),
        total_tokens=usage_int(usage, "total_tokens"),
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        error_type=error_type,
        error_message=error_message,
    )


async def close_api(api: VLLM_API) -> None:
    close = getattr(api.client, "close", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


async def run_worker_async(
    worker_index: int,
    request_ids: Sequence[int],
    config: BenchmarkConfig,
) -> list[ChatRun]:
    from LLMs.vllm_api import VLLM_API

    api = VLLM_API(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        presence_penalty=config.presence_penalty,
        timeout=config.timeout,
        max_retries=config.max_retries,
        enable_thinking=config.enable_thinking,
    )

    try:
        rows: list[ChatRun] = []
        messages = build_messages(config)
        for request_id in request_ids:
            result = await api.chat(
                messages,
                request_id=f"worker-{worker_index}-request-{request_id}",
            )
            rows.append(chat_run_from_result(result))
        return rows
    finally:
        await close_api(api)


def run_worker(
    worker_index: int,
    request_ids: Sequence[int],
    config: BenchmarkConfig,
) -> list[ChatRun]:
    return asyncio.run(run_worker_async(worker_index, request_ids, config))


def print_summary(
    config: BenchmarkConfig,
    total_requests: int,
    worker_count: int,
    elapsed_s: float,
    rows: Sequence[ChatRun],
    worker_failures: Sequence[WorkerFailure],
) -> None:
    successful = [row for row in rows if row.error_type is None]
    failed = [row for row in rows if row.error_type is not None]

    completion_tokens = sum(row.completion_tokens for row in successful)
    prompt_tokens = sum(row.prompt_tokens for row in successful)
    total_tokens = sum(row.total_tokens for row in successful)
    avg_latency_s = (
        sum(row.latency_s for row in successful) / len(successful)
        if successful
        else 0.0
    )
    output_tokens_per_s = completion_tokens / elapsed_s if elapsed_s > 0 else 0.0

    print()
    print("Benchmark summary")
    print(f"base_url: {config.base_url}")
    print(f"model: {config.model}")
    print(f"requested_chats: {total_requests}")
    print(f"client_threads: {worker_count}")
    print(f"max_tokens_per_request: {config.max_tokens}")
    print(f"elapsed_s: {elapsed_s:.3f}")
    print(f"successful_chats: {len(successful)}")
    print(f"failed_chats: {len(failed)}")
    print(f"worker_failures: {len(worker_failures)}")
    print(f"completion_tokens: {completion_tokens}")
    print(f"prompt_tokens: {prompt_tokens}")
    print(f"total_tokens: {total_tokens}")
    print(f"avg_success_latency_s: {avg_latency_s:.3f}")
    print(f"output_tokens_per_s: {output_tokens_per_s:.2f}")

    if failed:
        print()
        print("Request error summary")
        error_counts = Counter(
            f"{row.error_type}: {row.error_message}" for row in failed
        )
        for error, count in error_counts.most_common(5):
            print(f"{count}x {error[:300]}")

    if worker_failures:
        print()
        print("Worker failure summary")
        for failure in worker_failures[:5]:
            print(
                f"worker-{failure.worker_index}: "
                f"{failure.error_type}: {failure.error_message[:300]}"
            )


def main() -> int:
    args = parse_args()
    config = build_config(args)
    worker_count = min(args.threads, args.requests)
    partitions = partition_request_ids(args.requests, worker_count)

    print(f"base_url: {config.base_url}")
    print(f"model: {config.model}")
    print(
        f"running {args.requests} chat requests with {worker_count} client threads"
    )

    rows: list[ChatRun] = []
    worker_failures: list[WorkerFailure] = []
    start_time = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(run_worker, index, request_ids, config): index
                for index, request_ids in enumerate(partitions, start=1)
                if request_ids
            }
            for future in as_completed(futures):
                worker_index = futures[future]
                try:
                    worker_rows = future.result()
                except Exception as exc:  # noqa: BLE001 - report benchmark failures.
                    worker_failures.append(
                        WorkerFailure(
                            worker_index=worker_index,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        )
                    )
                    print(f"worker-{worker_index}: failed", file=sys.stderr)
                else:
                    rows.extend(worker_rows)
                    print(
                        f"worker-{worker_index}: finished "
                        f"{len(worker_rows)} requests"
                    )
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130

    elapsed_s = time.perf_counter() - start_time
    print_summary(
        config=config,
        total_requests=args.requests,
        worker_count=worker_count,
        elapsed_s=elapsed_s,
        rows=rows,
        worker_failures=worker_failures,
    )

    successful_count = sum(1 for row in rows if row.error_type is None)
    failed_count = len(rows) - successful_count
    if worker_failures or failed_count or successful_count == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# python test/test_speed_vllm.py Qwen3-32B 8331 --requests 128 --threads 16 --max-tokens 1024

# 4v100
# python test/test_speed_vllm.py Qwen3-8B 8381 --requests 128 --threads 16 --max-tokens 1024

