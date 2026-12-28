#!/usr/bin/env python3
"""Qwen4-35B-A3B vLLM OpenAI-compatible inference acceptance & benchmark suite
with long-context (1K / 32K / 64K prompt) criteria.

Subcommands:
  smoke            Functional / determinism gate (/v1/models, temp=0 duplicate, long generation)
                   (kept byte-for-byte compatible with the original eval_qwen4.py behavior)
  ttft             Legacy 1K/32K exact-token prompt TTFT; supports --sizes/--concurrency/--rounds
  ttft-long        1K + 32K + 64K exact-token prompt TTFT with configurable concurrency & rounds
  throughput       Legacy 64-concurrency decode throughput (256-512 input, max_tokens=512)
  throughput-long  64-concurrency long-context decode throughput at BOTH input=1024 and
                   input=65536 (max-model-len 69632), per-request output 1024..2000 tokens
                   (hard cap 2000, never exceeded), gated at steady-window >=1200 tok/s
  --self-test      Offline end-to-end self test against a local async mock OpenAI SSE server

Important long-context acceptance details:
  * Every long-context request uses temperature=0.0, ignore_eos=True,
    stream_options.include_usage=True, and counts tokens from usage.completion_tokens
    (never from SSE chunk counts).
  * Long prompts use the official tokenizer to align the templated prompt token count to
    the target within +/-1 token (default --alignment-tolerance 1).  Each stream gets a
    unique deterministic prefix marker and a genuine long-form task instruction suffix;
    its long-context body is expanded deterministically from a realistic engineering
    document reservoir rotated per stream.
  * Output tokens per request are asserted to be >=1024 and STRICTLY <=2000.  The hard
    ceiling is not configurable and applies even if a server misbehaves and returns more.
  * Steady-window decode throughput uses the exact original metric formula:
      per-stream decode_rate_i = (N_i - 1) / (t_last_i - t_first_i)
      window = [max_i(t_first_i), min_i(t_last_i)]
      tokens_in_window = sum_i decode_rate_i * overlap_i
      steady_window_tps = tokens_in_window / window_duration
    and is gated >=1200 tok/s for EACH scenario with zero failures.
  * PREPARE/PREFILL CAVEAT: 64 concurrent 64K prompts = 4,194,304 input tokens in one
    batch.  Prefill latency and KV-cache / activation memory are huge (max-model-len is
    69632); expect long prefill time and high memory pressure.  The script prints the
    estimated batch input tokens, enforces --max-input-len (default 69632) on both the
    configured target and every built prompt, and generates all prompts/alignment checks
    BEFORE opening the request gate so prompt-building failures fail fast without load.
  * JSON summaries: pass --json-out PATH to any command; ttft-long / throughput-long and
    --self-test also write a default summary under track_eval_long/logs/.

Examples:
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py smoke
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py ttft \
      --sizes 1024,32768,65536 --concurrency 1 --rounds-1k 5 --rounds-32k 3 --rounds-64k 3
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py ttft-long \
      --concurrency 1 --warmup 1 --rounds-1k 5 --rounds-32k 3 --rounds-64k 3
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py ttft-long \
      --concurrency 64 --rounds-1k 3 --rounds-32k 1 --rounds-64k 1
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py throughput \
      --concurrency 64 --max-tokens 512 --input-min 256 --input-max 512
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py throughput-long \
      --concurrency 64 --scenarios 1k,64k --max-tokens 1024 --max-input-len 69632 \
      --json-out /workspace/qwen4_moe_plugin/track_eval_long/logs/throughput_long.json
  python3 /workspace/qwen4_moe_plugin/track_eval_long/eval_qwen4_long.py --self-test \
      --no-gpu-sampling --json-out /workspace/qwen4_moe_plugin/track_eval_long/logs/self_test.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# Keep tokenizer/remote-code cache under our own track directory (strict isolation).
_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPT_DIR = _BENCH_DIR
os.environ.setdefault("HF_HOME", os.path.join(_SCRIPT_DIR, ".hf_cache"))

try:
    import aiohttp
except ImportError as exc:  # pragma: no cover
    print(f"ERROR: aiohttp is required: {exc}", file=sys.stderr)
    raise

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "Qwen4-35B-A3B"
DEFAULT_MODEL_DIR = "/workspace/models/Qwen4-35B-A3B"
DEFAULT_REASONING_EFFORT = "off"
DEFAULT_MIN_DECODE_TPS = 1200.0
DEFAULT_MAX_INPUT_LEN = 69632

# Long-context throughput acceptance output bounds (per request, hard cap).
MIN_LONG_OUTPUT_TOKENS = 1024
MAX_LONG_OUTPUT_TOKENS = 2000
DEFAULT_LONG_SCENARIOS = "1k,64k"
DEFAULT_LONG_THROUGHPUT_SEED = "eval-qwen4-long-v1"
DEFAULT_TTFT_LONG_SIZES = "1024,32768,65536"
DEFAULT_TTFT_LEGACY_SIZES = "1024,32768"

# ---------------------------------------------------------------------------
# Tokenizer / prompt construction
# ---------------------------------------------------------------------------

_TOKENIZER = None


def load_tokenizer(model_dir: str = DEFAULT_MODEL_DIR):
    """Read-only load of the official Qwen4 tokenizer from the model directory."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    return _TOKENIZER


_NATURAL_LANGUAGE_PARAGRAPHS = [
    "Large language models are trained on vast collections of text drawn from books, articles, documentation, and public conversations. During training, the model learns statistical patterns that allow it to predict the next token in a sequence. This simple objective gives rise to surprisingly broad capabilities, including summarization, translation, reasoning, and software development. Modern serving systems must handle thousands of requests at once while keeping latency predictable for every user.",
    "Inference performance depends on both prefill and decode phases. Prefill processes the entire input prompt in parallel and determines the time to first token, while decode generates output tokens one step at a time and determines the observed token rate. Batching many requests together improves hardware utilization during decode, but very long prompts can still delay scheduling and consume substantial key-value cache memory. Engineers therefore measure both latency and aggregate throughput under realistic concurrency.",
    "Reliable evaluation requires careful experimental design. Prompts should be realistic, token lengths should be verified with the exact production tokenizer, and caches should be disabled or avoided when measuring cold-start latency. Streaming responses expose the moment when the first useful token arrives, which is far more informative than waiting for a complete response. Every metric should be reported with its distribution rather than a single average, because tail latency often determines user experience.",
    "Distributed clusters combine multiple accelerators connected by high-bandwidth links. Tensor parallelism splits weight matrices across devices, while data parallelism replicates the model for independent batches. Communication collectives synchronize partial results after each layer. A well-tuned deployment balances computation, memory capacity, and interconnect bandwidth. Monitoring tools report memory occupancy, utilization, power draw, and temperature so operators can detect bottlenecks before they affect service quality.",
    "Careful software engineering keeps benchmarks reproducible. Fixed seeds, explicit token budgets, and machine-readable summaries reduce accidental variation between runs. Configuration should be kept outside source code where possible, and defaults should be safe for production. When an automated check fails, the diagnostic output should identify the exact request, timing sample, and assertion that triggered the failure so that investigation can begin immediately.",
    "Operating systems schedule threads across processor cores using run queues and priority heuristics. When a thread blocks on input or synchronization, the scheduler selects another ready thread so hardware resources remain productive. Memory management translates virtual addresses into physical frames through page tables and translation lookaside buffers. Efficient synchronization primitives avoid unnecessary contention while preserving correctness under concurrency.",
    "Scientific computing relies on numerical stability as much as raw speed. Matrix multiplication dominates the runtime of many neural networks, so specialized libraries partition work into tiles that fit local caches and register files. Mixed precision formats reduce memory traffic while retaining enough dynamic range for accurate accumulation. Engineers validate outputs against higher precision references to catch rounding errors and implementation bugs early.",
    "Good observability turns a black-box service into a measurable system. Structured logs capture request identifiers, token counts, queue delays, and error causes. Metrics record percentiles over sliding windows instead of stale lifetime averages. Traces follow a request across front-end proxies, schedulers, model workers, and storage backends. Together these signals let operators distinguish capacity limits from software faults without guesswork.",
]


def _percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        return float(vals[0])
    rank = (len(vals) - 1) * p
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(vals[lo])
    frac = rank - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


def compute_latency_stats(values_ms: list[float]) -> dict[str, Optional[float]]:
    if not values_ms:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    vals = [float(v) for v in values_ms]
    return {
        "count": len(vals),
        "min": min(vals),
        "mean": statistics.fmean(vals),
        "p50": _percentile(vals, 0.50),
        "p95": _percentile(vals, 0.95),
        "max": max(vals),
    }


def compute_steady_window_metrics(per_stream: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact steady-window aggregate decode throughput formula (shared by all modes).

    start  = time when the last of the N streams receives its first content token
    end    = time when the first stream receives its last content token
    tokens_in_window = sum_i decode_rate_i * overlap_i
    steady_window_tps = tokens_in_window / (end - start)
    """
    if not per_stream:
        return {
            "start": None,
            "end": None,
            "duration_s": 0.0,
            "tokens": None,
            "tps": None,
        }
    start = max(float(s["t_first"]) for s in per_stream)
    end = min(float(s["t_last"]) for s in per_stream)
    duration_s = end - start
    if duration_s > 1e-6:
        tokens_in_window = 0.0
        for s in per_stream:
            overlap = max(
                0.0,
                min(float(s["t_last"]), end) - max(float(s["t_first"]), start),
            )
            tokens_in_window += float(s["decode_rate_tps"]) * overlap
        return {
            "start": start,
            "end": end,
            "duration_s": duration_s,
            "tokens": tokens_in_window,
            "tps": tokens_in_window / duration_s,
        }
    return {
        "start": start,
        "end": end,
        "duration_s": duration_s,
        "tokens": None,
        "tps": None,
    }


def validate_long_throughput_config(
    *,
    max_tokens: int,
    concurrency: int,
    target_input_tokens: int,
    max_input_len: int,
    ignore_eos: bool,
    alignment_tolerance: int,
    min_output_tokens: int = MIN_LONG_OUTPUT_TOKENS,
    max_output_tokens: int = MAX_LONG_OUTPUT_TOKENS,
) -> None:
    """Hard config sanity checks for the long-context acceptance scenario."""
    if not isinstance(max_tokens, int):
        raise ValueError("--max-tokens must be an integer")
    if max_tokens > max_output_tokens:
        raise ValueError(
            f"--max-tokens={max_tokens} exceeds hard output cap {max_output_tokens}; "
            "single-request total output MUST be <=2000 tokens"
        )
    if max_tokens < min_output_tokens:
        raise ValueError(
            f"--max-tokens={max_tokens} is below required minimum output "
            f"{min_output_tokens}; single-request output MUST be >=1024 tokens"
        )
    if min_output_tokens > max_output_tokens:
        raise ValueError("min_output_tokens cannot exceed max_output_tokens")
    if not ignore_eos:
        raise ValueError("throughput-long requires ignore_eos=True")
    if concurrency != 64:
        raise ValueError(
            f"throughput-long requires --concurrency 64 (got {concurrency})"
        )
    if target_input_tokens <= 0:
        raise ValueError("target input length must be > 0")
    if target_input_tokens > max_input_len:
        raise ValueError(
            f"target input tokens {target_input_tokens} exceeds --max-input-len "
            f"{max_input_len}"
        )
    if alignment_tolerance < 0 or alignment_tolerance > 1:
        raise ValueError(
            "--alignment-tolerance must be 0 or 1 for long-context acceptance"
        )


def evaluate_long_output_bounds(
    per_stream: list[dict[str, Any]],
    min_output_tokens: int = MIN_LONG_OUTPUT_TOKENS,
    max_output_tokens: int = MAX_LONG_OUTPUT_TOKENS,
) -> dict[str, Any]:
    tokens = [int(s["completion_tokens"]) for s in per_stream]
    below = [
        int(s.get("index", -1))
        for s in per_stream
        if int(s["completion_tokens"]) < min_output_tokens
    ]
    above = [
        int(s.get("index", -1))
        for s in per_stream
        if int(s["completion_tokens"]) > max_output_tokens
    ]
    return {
        "count": len(tokens),
        "min_completion_tokens": min(tokens) if tokens else None,
        "max_completion_tokens": max(tokens) if tokens else None,
        "min_output_tokens_required": min_output_tokens,
        "max_output_tokens_cap": max_output_tokens,
        "min_ok": bool(tokens) and len(below) == 0,
        "cap_ok": bool(tokens) and len(above) == 0,
        "below_min_indices": below[:10],
        "above_cap_indices": above[:10],
        "below_min_count": len(below),
        "above_cap_count": len(above),
    }


def evaluate_long_scenario_gate(
    *,
    successes: int,
    failures: int,
    concurrency: int,
    input_alignment_ok: bool,
    output_bounds: dict[str, Any],
    steady_window_tps: Optional[float],
    min_decode_tps: float,
    usage_source_ok: bool,
    prompt_task_ok: bool,
) -> dict[str, Any]:
    no_failures = failures == 0 and successes == concurrency and concurrency > 0
    steady_ok = (
        steady_window_tps is not None and float(steady_window_tps) >= float(min_decode_tps)
    )
    bounds_ok = bool(output_bounds.get("min_ok")) and bool(output_bounds.get("cap_ok"))
    passed = bool(
        no_failures
        and steady_ok
        and bounds_ok
        and input_alignment_ok
        and usage_source_ok
        and prompt_task_ok
    )
    return {
        "no_failures": no_failures,
        "steady_window_ok": steady_ok,
        "output_bounds_ok": bounds_ok,
        "input_alignment_ok": bool(input_alignment_ok),
        "usage_source_ok": bool(usage_source_ok),
        "prompt_task_ok": bool(prompt_task_ok),
        "passed": passed,
    }


@dataclass
class BuiltPrompt:
    content: str
    token_ids: list[int]
    marker: str
    target_tokens: int

    @property
    def token_count(self) -> int:
        return len(self.token_ids)

    @property
    def target_diff(self) -> int:
        return len(self.token_ids) - self.target_tokens


_LONG_FORM_TASK_TOPICS = [
    (
        "designing a low-latency transformer inference server with continuous batching",
        "machine learning systems engineer",
        "Python",
    ),
    (
        "building a fault-tolerant distributed key-value cache",
        "distributed systems engineer",
        "Go",
    ),
    (
        "implementing a GPU memory allocator for tensor workloads",
        "GPU systems engineer",
        "C++",
    ),
    (
        "profiling and optimizing a transformer model for high-concurrency serving",
        "ML performance engineer",
        "Python",
    ),
    (
        "designing a deterministic test harness for an asynchronous streaming API",
        "software reliability engineer",
        "Python",
    ),
    (
        "building an observability pipeline for a high-throughput microservice fleet",
        "site reliability engineer",
        "Go",
    ),
    (
        "implementing a lock-free work-stealing thread pool",
        "systems programmer",
        "Rust",
    ),
    (
        "designing online schema migrations with rollback safety",
        "database engineer",
        "SQL and Python",
    ),
    (
        "implementing a compiler optimization pass for common subexpression elimination",
        "compiler engineer",
        "C++",
    ),
    (
        "designing a permissioned event-sourcing ledger for financial transfers",
        "platform architect",
        "Java",
    ),
]

_LONG_FORM_TASK_TEMPLATE = (
    "\n\nTask:\n"
    "Write a complete engineering guide on {topic} for a {audience} who will "
    "implement it in production. Include a title, an executive summary, at least "
    "six numbered sections with headings, design trade-offs, failure modes, a "
    "validation plan, and at least two {language} code examples with explanations. "
    "The guide must contain at least 900 words of coherent technical prose and code, "
    "not an outline or short summary."
)

_ENGINEERING_ASPECTS = [
    "backpressure and admission control under bursty traffic",
    "deterministic failure recovery and idempotent retries",
    "memory footprint accounting across every request lifecycle",
    "observability through structured metrics, traces, and audit logs",
    "safe rollout and rollback strategies for production deployments",
    "numerical accuracy and reproducibility of benchmark measurements",
    "tail-latency isolation between interactive and batch workloads",
    "capacity planning and predictive autoscaling thresholds",
    "resource ownership and clean shutdown ordering under load",
    "config validation and defensive limits for hostile inputs",
    "cache locality, batching efficiency, and data layout decisions",
    "testing methodology including fault injection and load profiles",
]


class PromptBuilder:
    """Builds natural-language chat prompts whose templated token length is exact.

    It calls apply_chat_template(..., add_generation_prompt=True, tokenize=True,
    reasoning_effort=...) on every built prompt and verifies the resulting id length.
    Each prompt starts with a unique request marker (random UUID by default, or a
    deterministic per-stream marker when `salt` is supplied), a long realistic body
    expanded from a topic-aware document reservoir, and a genuine long-form task
    instruction suffix.  The body can be rotated deterministically per marker so
    concurrent streams at 64K tokens do not share an identical body while remaining
    reproducible for a fixed seed/salt.
    """

    def __init__(
        self,
        tokenizer,
        max_target_tokens: int,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        tolerance: int = 2,
    ):
        self.tokenizer = tokenizer
        self.reasoning_effort = reasoning_effort
        self.tolerance = tolerance
        self.empty_template_len = len(self.apply_template(""))
        # Extra headroom covers the unique marker prefix and task suffix (~150 tokens).
        min_reservoir = max_target_tokens + 1024 + max(0, int(tolerance))
        self._reservoir_blocks: list[list[int]] = []
        self._reservoir_ids: list[int] = self._build_reservoir(min_reservoir)

    def apply_template(self, content: str) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            reasoning_effort=self.reasoning_effort,
        )
        return list(ids)

    def _make_section_text(self, i: int) -> str:
        para = _NATURAL_LANGUAGE_PARAGRAPHS[i % len(_NATURAL_LANGUAGE_PARAGRAPHS)]
        topic, audience, language = _LONG_FORM_TASK_TOPICS[
            i % len(_LONG_FORM_TASK_TOPICS)
        ]
        aspect = _ENGINEERING_ASPECTS[i % len(_ENGINEERING_ASPECTS)]
        mode = i % 3
        if mode == 0:
            return (
                f"Section {i + 1}. For a {audience} implementing {topic} in "
                f"{language}, {para} This section emphasizes {aspect}.\n\n"
            )
        if mode == 1:
            return (
                f"Section {i + 1}. {para} In the context of {topic}, teams should "
                f"document {aspect} before production rollout.\n\n"
            )
        return f"Section {i + 1}. {para}\n\n"

    def _build_reservoir(self, min_tokens: int) -> list[int]:
        blocks: list[list[int]] = []
        flat: list[int] = []
        total = 0
        i = 0
        # Build realistic, topic-aware sections until we have enough token headroom.
        while total < min_tokens:
            ids = self.tokenizer.encode(
                self._make_section_text(i), add_special_tokens=False
            )
            if ids:
                blocks.append(ids)
                flat.extend(ids)
                total += len(ids)
            i += 1
            if i > 50000:
                raise RuntimeError(
                    f"Reservoir build stalled at {total} < {min_tokens} tokens"
                )
        self._reservoir_blocks = blocks
        if total < min_tokens:
            raise RuntimeError(f"Reservoir too short: {total} < {min_tokens} tokens")
        return flat

    def _reservoir_slice(self, length: int, marker: str) -> list[int]:
        if length <= 0:
            return []
        if not self._reservoir_blocks:
            return self._reservoir_ids[:length]
        digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
        start_block = int(digest[8:16], 16) % len(self._reservoir_blocks)
        out: list[int] = []
        j = 0
        while len(out) < length:
            out.extend(self._reservoir_blocks[(start_block + j) % len(self._reservoir_blocks)])
            j += 1
            if j > len(self._reservoir_blocks) + 2:
                raise RuntimeError(
                    f"Reservoir slice exhausted: need {length}, have {len(out)}"
                )
        return out[:length]

    def _make_task_suffix(self, marker: str) -> str:
        # Select a topic deterministically from the unique marker so the prompt
        # is reproducible for a given marker without adding RNG state.
        digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % len(_LONG_FORM_TASK_TOPICS)
        topic, audience, language = _LONG_FORM_TASK_TOPICS[idx]
        return _LONG_FORM_TASK_TEMPLATE.format(
            topic=topic,
            audience=audience,
            language=language,
        )

    def build_prompt(
        self, target_tokens: int, salt: Optional[str] = None
    ) -> BuiltPrompt:
        if salt is None:
            marker = f"Unique request ID: {uuid.uuid4().hex}."
        else:
            digest = hashlib.sha256(str(salt).encode("utf-8")).hexdigest()
            marker = f"Unique request ID: {digest[:32]}."
        prefix = marker + "\n\n"
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        suffix = self._make_task_suffix(marker)
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        need = (
            target_tokens
            - self.empty_template_len
            - len(prefix_ids)
            - len(suffix_ids)
        )
        if need < 0:
            raise ValueError(
                f"target_tokens={target_tokens} too small for template+marker+task "
                f"({self.empty_template_len}+{len(prefix_ids)}+{len(suffix_ids)})"
            )
        if need > len(self._reservoir_ids):
            raise ValueError(
                f"Reservoir exhausted: need {need}, have {len(self._reservoir_ids)}"
            )

        def compose(filler_len: int) -> str:
            filler = self.tokenizer.decode(
                self._reservoir_slice(filler_len, marker), skip_special_tokens=True
            )
            return prefix + filler + suffix

        content = compose(need)
        full_ids = self.apply_template(content)
        for _ in range(8):
            diff = target_tokens - len(full_ids)
            if diff == 0:
                break
            candidate = need + diff
            if candidate < 0 or candidate > len(self._reservoir_ids):
                break
            if candidate == need:
                break
            need = candidate
            content = compose(need)
            full_ids = self.apply_template(content)

        diff = len(full_ids) - target_tokens
        if abs(diff) > self.tolerance:
            raise RuntimeError(
                f"Prompt alignment failed: target={target_tokens}, observed={len(full_ids)}, "
                f"diff={diff} (allowed +/-{self.tolerance})"
            )
        if not content.startswith(marker):
            raise RuntimeError("Random unique marker was not embedded at prompt start")
        if "\n\nTask:\n" not in content:
            raise RuntimeError("Long-form task instruction was not embedded")
        return BuiltPrompt(
            content=content,
            token_ids=full_ids,
            marker=marker,
            target_tokens=target_tokens,
        )

# ---------------------------------------------------------------------------
# HTTP client / SSE streaming helpers
# ---------------------------------------------------------------------------


def make_extra_body(reasoning_effort: str = DEFAULT_REASONING_EFFORT) -> dict[str, Any]:
    return {"chat_template_kwargs": {"reasoning_effort": reasoning_effort}}


def make_headers(api_key: Optional[str]) -> dict[str, str]:
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def _extract_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks = []
        for part in value:
            if isinstance(part, dict):
                txt = part.get("text")
                if isinstance(txt, str):
                    chunks.append(txt)
            elif isinstance(part, str):
                chunks.append(part)
        return "".join(chunks)
    return ""


@dataclass
class StreamResult:
    index: int
    t_start: float
    t_first: Optional[float] = None
    t_last_content: Optional[float] = None
    t_end: Optional[float] = None
    http_status: Optional[int] = None
    content_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    completion_tokens: Optional[int] = None
    usage_completion_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    usage_source: str = "missing"
    usage_seen: bool = False
    chunk_count: int = 0
    delta_count: int = 0
    error: Optional[str] = None

    @property
    def content(self) -> str:
        return "".join(self.content_parts)

    @property
    def reasoning_content(self) -> str:
        return "".join(self.reasoning_parts)

    @property
    def ttft_s(self) -> Optional[float]:
        if self.t_first is None:
            return None
        return self.t_first - self.t_start


async def stream_chat_completion(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    index: int = 0,
    request_start: Optional[float] = None,
    timeout_s: float = 600.0,
    tokenizer_loader: Optional[Callable[[], Any]] = None,
) -> StreamResult:
    """Send one streaming chat completion request and parse SSE deltas + usage."""
    t_start = request_start if request_start is not None else time.perf_counter()
    result = StreamResult(index=index, t_start=t_start)
    timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        sock_connect=min(30.0, timeout_s),
        sock_read=timeout_s,
    )

    async with session.post(url, json=payload, timeout=timeout) as resp:
        result.http_status = resp.status
        if resp.status != 200:
            body_text = await resp.text()
            raise RuntimeError(
                f"HTTP {resp.status} from {url}: {body_text[:1000]}"
            )

        buf = b""
        done = False

        def handle_line(raw_line: bytes) -> bool:
            """Process one SSE line. Returns True when [DONE] is seen."""
            line = raw_line.strip()
            if not line or line.startswith(b":") or not line.startswith(b"data:"):
                return False
            data_bytes = line[5:].strip()
            if not data_bytes:
                return False
            if data_bytes == b"[DONE]":
                return True
            try:
                obj = json.loads(data_bytes.decode("utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Invalid SSE JSON: {exc}: {data_bytes[:200]!r}")
            if isinstance(obj, dict) and obj.get("error"):
                raise RuntimeError(f"Server SSE error: {obj.get('error')}")

            usage = obj.get("usage") if isinstance(obj, dict) else None
            if isinstance(usage, dict):
                result.usage_seen = True
                uct = usage.get("completion_tokens")
                if isinstance(uct, (int, float)):
                    result.usage_completion_tokens = int(uct)
                    result.completion_tokens = int(uct)
                    result.usage_source = "usage"
                pt = usage.get("prompt_tokens")
                if isinstance(pt, (int, float)):
                    result.prompt_tokens = int(pt)

            choices = obj.get("choices") if isinstance(obj, dict) else None
            if isinstance(choices, list):
                result.chunk_count += 1
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        delta = choice.get("message") if isinstance(choice.get("message"), dict) else {}
                    rc = _extract_content(delta.get("reasoning_content"))
                    if rc:
                        result.reasoning_parts.append(rc)
                    content_piece = _extract_content(delta.get("content"))
                    if content_piece:
                        now = time.perf_counter()
                        if result.t_first is None:
                            result.t_first = now
                        result.t_last_content = now
                        result.content_parts.append(content_piece)
                        result.delta_count += 1
            return False

        async for chunk in resp.content.iter_any():
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if handle_line(line):
                    done = True
                    break
            if done:
                break
        if not done and buf.strip():
            handle_line(buf)
        result.t_end = time.perf_counter()

    if result.t_first is None:
        raise RuntimeError("Stream ended without any non-empty content delta")

    if result.completion_tokens is None or result.usage_source != "usage":
        # Fallback: exact tokenizer count on concatenated generated text.
        if tokenizer_loader is None:
            tokenizer_loader = load_tokenizer
        tokenizer = tokenizer_loader()
        fallback_tokens = len(tokenizer.encode(result.content, add_special_tokens=False))
        result.completion_tokens = fallback_tokens
        result.usage_source = "tokenizer_fallback"

    return result


async def nonstream_chat_completion(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        sock_connect=min(30.0, timeout_s),
        sock_read=timeout_s,
    )
    t0 = time.perf_counter()
    async with session.post(url, json=payload, timeout=timeout) as resp:
        status = resp.status
        text = await resp.text()
        elapsed = time.perf_counter() - t0
        if status != 200:
            return {
                "status": status,
                "error": f"HTTP {status}: {text[:1000]}",
                "elapsed_s": elapsed,
            }
        try:
            data = json.loads(text)
        except Exception as exc:
            return {
                "status": status,
                "error": f"Invalid JSON response: {exc}: {text[:500]}",
                "elapsed_s": elapsed,
            }
        return {"status": status, "data": data, "elapsed_s": elapsed}


# ---------------------------------------------------------------------------
# Output validation (smoke gate)
# ---------------------------------------------------------------------------

_NAN_RE = re.compile(r"(?i)(?<![A-Za-z])nan(?![A-Za-z])")


def detect_repetition_loop(text: str) -> Optional[str]:
    """Detect high-frequency phrase/ngram repetition or dead-loop repetition."""
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 160:
        return None

    words = re.findall(r"[A-Za-z0-9_']+|[\u4e00-\u9fff]", norm.lower())
    n_words = len(words)

    # 1) Consecutive repetition of the same word/phrase block.
    if n_words >= 40:
        max_n = min(12, max(1, n_words // 8))
        for n in range(1, max_n + 1):
            threshold = 15 if n == 1 else (8 if n == 2 else 5)
            i = 0
            while i + n * (threshold - 1) <= n_words:
                block = words[i : i + n]
                repeats = 1
                j = i + n
                while j + n <= n_words and words[j : j + n] == block:
                    repeats += 1
                    j += n
                if repeats >= threshold:
                    phrase = " ".join(block)[:120]
                    return f"consecutive phrase repeat x{repeats} ({n} words): {phrase!r}"
                i += 1

    # 2) Global high-frequency word n-grams.
    if n_words >= 96:
        for n in (4, 6, 8, 12):
            if n_words < n * 12:
                continue
            grams = [tuple(words[i : i + n]) for i in range(n_words - n + 1)]
            top_gram, top_count = Counter(grams).most_common(1)[0]
            coverage = top_count / max(1, len(grams))
            if top_count >= 10 and coverage >= 0.15:
                phrase = " ".join(top_gram)[:120]
                return (
                    f"frequent {n}-gram x{top_count} ({coverage:.1%} of text): "
                    f"{phrase!r}"
                )

    # 3) Repeated character windows (catches CJK loops without spaces as well).
    window = 16
    if len(norm) >= window * 40:
        windows = [norm[i : i + window] for i in range(len(norm) - window + 1)]
        top_win, top_count = Counter(windows).most_common(1)[0]
        coverage = top_count / max(1, len(windows))
        if top_count >= 8 and coverage >= 0.15:
            return (
                f"frequent {window}-char fragment x{top_count} "
                f"({coverage:.1%} of text): {top_win!r}"
            )
    return None


def validate_generation_text(
    content: str,
    reasoning_content: str = "",
    label: str = "generation",
) -> list[str]:
    issues: list[str] = []
    if not isinstance(content, str) or not content.strip():
        issues.append(f"{label}: content is empty")
        return issues
    if "\ufffd" in content:
        issues.append(f"{label}: contains U+FFFD replacement character")
    if _NAN_RE.search(content):
        issues.append(f"{label}: contains NaN token")
    lower = content.lower()
    for bad in ("<think", "</think", "<|im_start|>", "<|im_end|>"):
        if bad in lower:
            issues.append(f"{label}: possible thinking/template leak marker {bad!r}")
    if "reasoning effort is set to off" in lower:
        issues.append(f"{label}: system prompt text leaked into content")
    if reasoning_content and reasoning_content.strip():
        issues.append(
            f"{label}: reasoning_content leaked ({len(reasoning_content)} chars)"
        )
    rep = detect_repetition_loop(content)
    if rep:
        issues.append(f"{label}: repetition loop detected: {rep}")
    return issues


def _extract_chat_response(response: dict[str, Any]) -> dict[str, Any]:
    data = response.get("data") or {}
    choices = data.get("choices") or []
    if not choices:
        return {
            "content": "",
            "reasoning_content": "",
            "finish_reason": None,
            "usage": data.get("usage") or {},
        }
    choice = choices[0] or {}
    message = choice.get("message") or {}
    return {
        "content": _extract_content(message.get("content")),
        "reasoning_content": _extract_content(message.get("reasoning_content")),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
    }


# ---------------------------------------------------------------------------
# GPU sampling (mthreads-gmi) during throughput test
# ---------------------------------------------------------------------------


class GpuSampler:
    """Samples mthreads-gmi once per interval in the background."""

    def __init__(self, interval_s: float = 1.0, enabled: bool = True):
        self.interval_s = max(0.1, float(interval_s))
        self.enabled = enabled
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self.samples: list[dict[int, dict[str, float]]] = []
        self.error: Optional[str] = None

    async def _take_sample(self) -> Optional[dict[int, dict[str, float]]]:
        cmd = [
            "mthreads-gmi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
            "--format=csv,noheader",
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await proc.communicate()
        except FileNotFoundError:
            self.error = "mthreads-gmi not found in PATH"
            return None
        except Exception as exc:
            self.error = f"mthreads-gmi launch failed: {exc}"
            return None
        if proc.returncode != 0:
            self.error = (
                f"mthreads-gmi exit {proc.returncode}: "
                f"{err.decode('utf-8', 'replace')[:300]}"
            )
            return None
        parsed: dict[int, dict[str, float]] = {}
        for line in out.decode("utf-8", "replace").splitlines():
            fields = [f.strip() for f in line.split(",")]
            if len(fields) < 5:
                continue
            try:
                idx = int(re.search(r"-?\d+", fields[0]).group(0))
            except Exception:
                continue
            nums = []
            for f in fields[1:5]:
                m = re.search(r"-?\d+(?:\.\d+)?", f)
                nums.append(float(m.group(0)) if m else float("nan"))
            parsed[idx] = {
                "memory_used_mib": nums[0],
                "memory_total_mib": nums[1],
                "utilization_gpu_pct": nums[2],
                "power_draw_w": nums[3],
            }
        if not parsed:
            self.error = f"mthreads-gmi returned no parsable GPU rows: {out[:300]!r}"
            return None
        return parsed

    async def _run(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            sample = await self._take_sample()
            if sample:
                self.samples.append(sample)
            if self.error and "not found" in self.error:
                break
            elapsed = time.perf_counter() - t0
            delay = max(0.0, self.interval_s - elapsed)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def start(self) -> None:
        if not self.enabled:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if not self.enabled or self._task is None:
            return
        self._stop_event.set()
        try:
            await self._task
        except Exception:
            pass
        self._task = None

    def summary(self) -> dict[str, Any]:
        if not self.enabled:
            return {"available": False, "reason": "disabled", "samples": 0, "gpus": {}}
        if not self.samples:
            return {
                "available": False,
                "reason": self.error or "no samples collected",
                "samples": 0,
                "gpus": {},
            }
        gpu_ids = sorted({idx for sample in self.samples for idx in sample})
        gpus: dict[int, dict[str, Any]] = {}
        for idx in gpu_ids:
            rows = [sample[idx] for sample in self.samples if idx in sample]
            mem = [r["memory_used_mib"] for r in rows if not math.isnan(r["memory_used_mib"])]
            mem_total = [
                r["memory_total_mib"]
                for r in rows
                if not math.isnan(r["memory_total_mib"])
            ]
            util = [
                r["utilization_gpu_pct"]
                for r in rows
                if not math.isnan(r["utilization_gpu_pct"])
            ]
            power = [
                r["power_draw_w"] for r in rows if not math.isnan(r["power_draw_w"])
            ]
            gpus[idx] = {
                "samples": len(rows),
                "peak_memory_used_mib": max(mem) if mem else None,
                "memory_total_mib": max(mem_total) if mem_total else None,
                "util_mean_pct": statistics.fmean(util) if util else None,
                "util_peak_pct": max(util) if util else None,
                "power_mean_w": statistics.fmean(power) if power else None,
                "power_peak_w": max(power) if power else None,
            }
        return {
            "available": True,
            "reason": None,
            "samples": len(self.samples),
            "gpus": gpus,
        }


def print_gpu_summary(summary: dict[str, Any]) -> None:
    print("\n[GPU] mthreads-gmi sampling during throughput:")
    if not summary.get("available"):
        print(f"  unavailable ({summary.get('reason')})")
        return
    print(f"  samples={summary.get('samples')}")
    print(
        f"  {'GPU':>3} | {'peak_mem_used':>15} | {'util_mean':>10} | "
        f"{'util_peak':>10} | {'power_mean':>11} | {'power_peak':>11}"
    )
    print("  " + "-" * 80)
    for idx in sorted(summary["gpus"]):
        g = summary["gpus"][idx]
        peak_mem = g.get("peak_memory_used_mib")
        mem_total = g.get("memory_total_mib")
        mem_str = (
            f"{peak_mem:.0f}/{mem_total:.0f}MiB"
            if peak_mem is not None and mem_total is not None
            else "N/A"
        )
        util_mean = g.get("util_mean_pct")
        util_peak = g.get("util_peak_pct")
        power_mean = g.get("power_mean_w")
        power_peak = g.get("power_peak_w")
        print(
            f"  {idx:>3} | {mem_str:>15} | "
            f"{(f'{util_mean:.1f}%' if util_mean is not None else 'N/A'):>10} | "
            f"{(f'{util_peak:.1f}%' if util_peak is not None else 'N/A'):>10} | "
            f"{(f'{power_mean:.1f}W' if power_mean is not None else 'N/A'):>11} | "
            f"{(f'{power_peak:.1f}W' if power_peak is not None else 'N/A'):>11}"
        )


# ---------------------------------------------------------------------------
# Command: smoke
# ---------------------------------------------------------------------------


async def run_smoke(
    base_url: str,
    model: str,
    timeout_s: float,
    api_key: Optional[str],
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    headers = make_headers(api_key)
    extra_body = make_extra_body(reasoning_effort)
    timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        sock_connect=min(30.0, timeout_s),
        sock_read=timeout_s,
    )
    report: dict[str, Any] = {
        "passed": False,
        "checks": [],
        "models": None,
        "determinism": None,
        "long_generation": None,
    }

    def record(name: str, ok: bool, detail: str) -> None:
        report["checks"].append({"name": name, "ok": ok, "detail": detail})
        print(f"[smoke] {'PASS' if ok else 'FAIL'} {name}: {detail}")

    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
        # 1) /v1/models
        models_url = f"{base}/models"
        try:
            async with session.get(models_url) as resp:
                status = resp.status
                text = await resp.text()
            if status != 200:
                record("models_http_200", False, f"HTTP {status}: {text[:300]}")
                model_ids = []
            else:
                data = json.loads(text)
                model_ids = []
                for item in data.get("data") or []:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        model_ids.append(item["id"])
                record("models_http_200", True, f"HTTP 200, {len(model_ids)} models")
            found = model in model_ids
            report["models"] = model_ids
            record(
                "models_contains_target",
                found,
                f"target={model!r} present={found}; models={model_ids[:8]}",
            )
        except Exception as exc:
            record("models_http_200", False, f"request failed: {exc}")
            record("models_contains_target", False, f"request failed: {exc}")

        chat_url = f"{base}/chat/completions"

        async def smoke_request(
            name: str,
            messages: list[dict[str, str]],
            max_tokens: int,
            temperature: float,
        ) -> Optional[dict[str, Any]]:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **extra_body,
            }
            response = await nonstream_chat_completion(session, chat_url, payload, timeout_s)
            status = response.get("status")
            record(f"{name}_http_200", status == 200, f"HTTP {status}")
            if status != 200:
                record(f"{name}_validated", False, response.get("error", "no data"))
                return None
            extracted = _extract_chat_response(response)
            issues = validate_generation_text(
                extracted["content"], extracted["reasoning_content"], label=name
            )
            record(
                f"{name}_validated",
                len(issues) == 0,
                "ok" if not issues else "; ".join(issues),
            )
            if issues:
                return None
            usage = extracted.get("usage") or {}
            preview = extracted["content"].replace("\n", " ")[:120]
            print(
                f"[smoke] {name}: chars={len(extracted['content'])}, "
                f"completion_tokens={usage.get('completion_tokens')}, "
                f"finish_reason={extracted.get('finish_reason')}, preview={preview!r}"
            )
            return {
                "content": extracted["content"],
                "usage": usage,
                "elapsed_s": response.get("elapsed_s"),
                "finish_reason": extracted.get("finish_reason"),
            }

        # 2) temperature=0 determinism check (two identical short Q&A requests)
        short_messages = [
            {
                "role": "user",
                "content": "What is 2 + 2? Reply with the number only.",
            }
        ]
        first = await smoke_request("determinism_run1", short_messages, 128, 0.0)
        second = await smoke_request("determinism_run2", short_messages, 128, 0.0)
        if first is not None and second is not None:
            identical = first["content"] == second["content"]
            record(
                "temperature0_identical",
                identical,
                f"run1={first['content']!r} run2={second['content']!r}",
            )
            report["determinism"] = {
                "identical": identical,
                "content": first["content"],
            }
        else:
            record("temperature0_identical", False, "a determinism run failed")

        # 3) max_tokens=2048 long text generation check
        long_messages = [
            {
                "role": "user",
                "content": (
                    "Write a detailed, coherent explanation of how a modern processor "
                    "executes a program, covering instruction fetch, decode, execute, "
                    "memory access, and pipelining. Use your own words and avoid "
                    "repeating phrases."
                ),
            }
        ]
        long_res = await smoke_request("long_generation", long_messages, 2048, 0.0)
        if long_res is not None:
            report["long_generation"] = long_res

    report["passed"] = all(c["ok"] for c in report["checks"])
    return report


# ---------------------------------------------------------------------------
# Command: ttft
# ---------------------------------------------------------------------------


def parse_size_list(spec: str) -> list[int]:
    """Parse comma-separated size spec supporting 1k/32k/64k shorthands."""
    aliases = {"1k": 1024, "32k": 32768, "64k": 65536}
    out: list[int] = []
    for raw in str(spec).split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok in aliases:
            val = aliases[tok]
        else:
            try:
                val = int(tok)
            except ValueError as exc:
                raise ValueError(f"invalid size token {raw!r} in {spec!r}") from exc
        if val <= 0:
            raise ValueError(f"size must be > 0, got {val}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("empty size list")
    return out


def _fmt_stat(value: Optional[float], digits: int = 2) -> str:
    return "N/A" if value is None else f"{float(value):.{digits}f}"


async def run_ttft(
    base_url: str,
    model: str,
    timeout_s: float,
    api_key: Optional[str],
    rounds_1k: int = 5,
    rounds_32k: int = 3,
    rounds_64k: int = 3,
    warmup: int = 1,
    max_tokens: int = 16,
    model_dir: str = DEFAULT_MODEL_DIR,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    sizes: Optional[list[int]] = None,
    concurrency: int = 1,
    alignment_tolerance: int = 1,
    max_input_len: int = DEFAULT_MAX_INPUT_LEN,
    rounds_override: Optional[int] = None,
    prompt_seed: str = "eval-qwen4-ttft",
) -> dict[str, Any]:
    if sizes is None:
        sizes = [1024, 32768]
    targets = [int(s) for s in sizes]
    if not targets:
        raise ValueError("at least one TTFT size is required")
    if concurrency <= 0:
        raise ValueError("--concurrency must be > 0")
    if max_tokens <= 0:
        raise ValueError("--max-tokens must be > 0")
    if max_tokens > MAX_LONG_OUTPUT_TOKENS:
        raise ValueError(
            f"--max-tokens={max_tokens} exceeds hard cap {MAX_LONG_OUTPUT_TOKENS}"
        )
    if alignment_tolerance < 0 or alignment_tolerance > 1:
        raise ValueError(
            "--alignment-tolerance must be 0 or 1 for long-context acceptance"
        )
    for target in targets:
        if target > max_input_len:
            raise ValueError(
                f"TTFT target input tokens {target} exceeds --max-input-len "
                f"{max_input_len}"
            )
    if sum(targets) * concurrency >= 1024 * 1024:
        print(
            "[ttft] WARNING: large concurrent long-context prefill plan: "
            f"concurrency={concurrency}, sizes={targets}, "
            f"aggregate input tokens per round={sum(targets) * concurrency:,}"
        )

    base = base_url.rstrip("/")
    chat_url = f"{base}/chat/completions"
    headers = make_headers(api_key)
    extra_body = make_extra_body(reasoning_effort)

    print("[ttft] loading official tokenizer (read-only) ...")
    tokenizer = load_tokenizer(model_dir)
    builder = PromptBuilder(
        tokenizer,
        max_target_tokens=max(targets),
        reasoning_effort=reasoning_effort,
        tolerance=alignment_tolerance,
    )
    print(
        f"[ttft] template empty length={builder.empty_template_len}; "
        f"reservoir={len(builder._reservoir_ids)} tokens; "
        f"sizes={targets}; concurrency={concurrency}; "
        f"alignment_tolerance={alignment_tolerance}; max_input_len={max_input_len}"
    )

    def rounds_for(target: int) -> int:
        if rounds_override is not None:
            return int(rounds_override)
        if target == 1024:
            return int(rounds_1k)
        if target == 32768:
            return int(rounds_32k)
        if target == 65536:
            return int(rounds_64k)
        return 1

    results_by_size: dict[Any, Any] = {}
    all_passed = True
    timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        sock_connect=min(30.0, timeout_s),
        sock_read=timeout_s,
    )
    connector = aiohttp.TCPConnector(limit=max(16, concurrency + 4))
    async with aiohttp.ClientSession(
        headers=headers, timeout=timeout, connector=connector
    ) as session:
        for target in targets:
            rounds = rounds_for(target)
            if rounds <= 0:
                results_by_size[target] = {
                    "skipped": True,
                    "target_tokens": target,
                    "concurrency": concurrency,
                }
                continue
            print(
                f"\n[ttft] target={target} tokens: warmup={warmup}, rounds={rounds}, "
                f"concurrency={concurrency}"
            )
            observed_list: list[int] = []
            markers: list[str] = []
            warmup_ttfts: list[float] = []
            measured_ttfts_ms: list[float] = []
            failed_requests = 0
            errors: list[str] = []

            # Warmup requests (discarded from statistics, still length-checked).
            for w in range(max(0, warmup)):
                prompt = builder.build_prompt(
                    target, salt=f"{prompt_seed}:ttft:{target}:warmup:{w}"
                )
                observed_list.append(prompt.token_count)
                markers.append(prompt.marker)
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt.content}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    **extra_body,
                }
                try:
                    res = await stream_chat_completion(
                        session,
                        chat_url,
                        payload,
                        index=-1 - w,
                        timeout_s=timeout_s,
                        tokenizer_loader=lambda: tokenizer,
                    )
                    ttft_ms = (res.ttft_s or 0.0) * 1000.0
                    warmup_ttfts.append(ttft_ms)
                    print(
                        f"[ttft] size={target} warmup {w + 1}/{warmup}: "
                        f"prompt_tokens={prompt.token_count} (target {target}, "
                        f"diff {prompt.target_diff:+d}), ttft_ms={ttft_ms:.2f}"
                    )
                except Exception as exc:
                    failed_requests += 1
                    msg = f"warmup {w + 1}/{warmup}: {type(exc).__name__}: {exc}"
                    errors.append(msg)
                    print(f"[ttft] size={target} FAIL {msg}")

            for r in range(rounds):
                prompts = []
                payloads = []
                for i in range(concurrency):
                    prompt = builder.build_prompt(
                        target, salt=f"{prompt_seed}:ttft:{target}:round:{r}:stream:{i}"
                    )
                    observed_list.append(prompt.token_count)
                    markers.append(prompt.marker)
                    prompts.append(prompt)
                    payloads.append(
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt.content}],
                            "stream": True,
                            "stream_options": {"include_usage": True},
                            "temperature": 0.0,
                            "max_tokens": max_tokens,
                            **extra_body,
                        }
                    )

                gate = asyncio.Event()

                async def worker(idx: int):
                    await gate.wait()
                    t_send = time.perf_counter()
                    try:
                        res = await stream_chat_completion(
                            session,
                            chat_url,
                            payloads[idx],
                            index=idx,
                            request_start=t_send,
                            timeout_s=timeout_s,
                            tokenizer_loader=lambda: tokenizer,
                        )
                        return idx, res, None
                    except Exception as exc:
                        return idx, None, f"{type(exc).__name__}: {exc}"

                tasks = [asyncio.create_task(worker(i)) for i in range(concurrency)]
                await asyncio.sleep(0)
                await asyncio.sleep(0.02 if concurrency > 1 else 0.0)
                gate.set()
                raw_results = await asyncio.gather(*tasks)
                raw_results.sort(key=lambda item: item[0])
                for idx, res, err in raw_results:
                    prompt = prompts[idx]
                    if err is not None or res is None:
                        failed_requests += 1
                        msg = f"round {r + 1}/{rounds} stream {idx}: {err or 'no result'}"
                        errors.append(msg)
                        print(
                            f"[ttft] size={target} FAIL round {r + 1}/{rounds} "
                            f"stream {idx}/{concurrency}: {err}"
                        )
                        continue
                    ttft_ms = (res.ttft_s or 0.0) * 1000.0
                    measured_ttfts_ms.append(ttft_ms)
                    if concurrency == 1:
                        print(
                            f"[ttft] size={target} round {r + 1}/{rounds}: "
                            f"prompt_tokens={prompt.token_count} (target {target}, "
                            f"diff {prompt.target_diff:+d}), "
                            f"unique_prefix={prompt.marker!r}, ttft_ms={ttft_ms:.2f}"
                        )
                    else:
                        print(
                            f"[ttft] size={target} concurrency={concurrency} "
                            f"round {r + 1}/{rounds} stream {idx}: "
                            f"prompt_tokens={prompt.token_count} "
                            f"(target {target}, diff {prompt.target_diff:+d}), "
                            f"ttft_ms={ttft_ms:.2f}"
                        )

            expected_requests = max(0, warmup) + rounds * concurrency
            max_abs_diff = max((abs(x - target) for x in observed_list), default=0)
            unique_markers = len(set(markers))
            alignment_ok = (
                len(observed_list) == expected_requests
                and max_abs_diff <= alignment_tolerance
                and unique_markers == len(markers)
            )
            requests_ok = (
                failed_requests == 0
                and len(measured_ttfts_ms) == rounds * concurrency
            )
            stats = compute_latency_stats(measured_ttfts_ms)
            passed_size = bool(
                alignment_ok
                and requests_ok
                and stats.get("count", 0) > 0
                and all(
                    stats.get(k) is not None and stats.get(k) > 0
                    for k in ("min", "mean", "p50", "p95", "max")
                )
            )
            if not passed_size:
                all_passed = False
            results_by_size[target] = {
                "target_tokens": target,
                "concurrency": concurrency,
                "rounds": rounds,
                "warmup": max(0, warmup),
                "observed_tokens": observed_list,
                "max_abs_diff": max_abs_diff,
                "alignment_tolerance": alignment_tolerance,
                "aligned_within_tolerance": alignment_ok,
                "aligned_within_2": bool(
                    len(observed_list) == expected_requests
                    and max_abs_diff <= 2
                    and unique_markers == len(markers)
                ),
                "unique_markers": unique_markers,
                "request_count": expected_requests,
                "measured_count": len(measured_ttfts_ms),
                "failed_requests": failed_requests,
                "errors": errors,
                "requests_ok": requests_ok,
                "warmup_ttft_ms": warmup_ttfts,
                "ttft_ms_samples": measured_ttfts_ms,
                "stats": stats,
                "passed": passed_size,
            }
            print(
                f"[ttft] size={target} alignment: observed_count={len(observed_list)} "
                f"max_abs_diff={max_abs_diff} "
                f"aligned_within_{alignment_tolerance}="
                f"{'PASS' if alignment_ok else 'FAIL'} "
                f"unique_markers={unique_markers}/{len(markers)} "
                f"failed_requests={failed_requests}"
            )
            print(
                f"[ttft] size={target} stats(ms): count={stats['count']} "
                f"min={_fmt_stat(stats['min'])} mean={_fmt_stat(stats['mean'])} "
                f"p50={_fmt_stat(stats['p50'])} p95={_fmt_stat(stats['p95'])} "
                f"max={_fmt_stat(stats['max'])}"
            )
            print(
                f"[ttft] size={target} result: "
                f"{'PASS' if passed_size else 'FAIL'}"
            )

    results_by_size["passed"] = all_passed
    return results_by_size


# ---------------------------------------------------------------------------
# Command: throughput
# ---------------------------------------------------------------------------


async def run_throughput(
    base_url: str,
    model: str,
    timeout_s: float,
    api_key: Optional[str],
    concurrency: int = 64,
    max_tokens: int = 512,
    input_min: int = 256,
    input_max: int = 512,
    ignore_eos: bool = True,
    min_decode_tps: float = DEFAULT_MIN_DECODE_TPS,
    model_dir: str = DEFAULT_MODEL_DIR,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    gpu_sample_interval: float = 1.0,
    enable_gpu_sampling: bool = True,
) -> dict[str, Any]:
    if concurrency <= 0:
        raise ValueError("--concurrency must be > 0")
    if max_tokens <= 0:
        raise ValueError("--max-tokens must be > 0")
    if max_tokens > MAX_LONG_OUTPUT_TOKENS:
        raise ValueError(
            f"--max-tokens={max_tokens} exceeds hard cap {MAX_LONG_OUTPUT_TOKENS}"
        )
    if input_min <= 0 or input_max < input_min:
        raise ValueError("invalid --input-min/--input-max")

    base = base_url.rstrip("/")
    chat_url = f"{base}/chat/completions"
    headers = make_headers(api_key)
    extra_body = make_extra_body(reasoning_effort)

    print("[throughput] loading official tokenizer (read-only) for prompt sizing / fallback ...")
    tokenizer = load_tokenizer(model_dir)
    builder = PromptBuilder(
        tokenizer,
        max_target_tokens=input_max,
        reasoning_effort=reasoning_effort,
    )

    rng = random.SystemRandom()
    prompts: list[BuiltPrompt] = []
    for _ in range(concurrency):
        target = rng.randint(input_min, input_max)
        prompt = builder.build_prompt(target)
        prompts.append(prompt)
    observed_inputs = [p.token_count for p in prompts]
    unique_markers = len({p.marker for p in prompts})
    print(
        f"[throughput] prepared {concurrency} prompts: "
        f"input_tokens min={min(observed_inputs)} max={max(observed_inputs)} "
        f"unique_prefixes={unique_markers}/{concurrency} "
        f"max_alignment_diff={max(abs(p.target_diff) for p in prompts)}"
    )

    payloads = []
    for prompt in prompts:
        payloads.append(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt.content}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "ignore_eos": bool(ignore_eos),
                **extra_body,
            }
        )

    timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        sock_connect=min(30.0, timeout_s),
        sock_read=timeout_s,
    )
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=False)
    sampler = GpuSampler(interval_s=gpu_sample_interval, enabled=enable_gpu_sampling)

    results: list[StreamResult] = []
    wall_start = 0.0
    wall_end = 0.0

    async with aiohttp.ClientSession(
        headers=headers, timeout=timeout, connector=connector
    ) as session:
        gate = asyncio.Event()

        async def worker(idx: int) -> StreamResult:
            await gate.wait()
            t_send = time.perf_counter()
            try:
                return await stream_chat_completion(
                    session,
                    chat_url,
                    payloads[idx],
                    index=idx,
                    request_start=t_send,
                    timeout_s=timeout_s,
                    tokenizer_loader=lambda: tokenizer,
                )
            except Exception as exc:
                return StreamResult(
                    index=idx,
                    t_start=t_send,
                    t_end=time.perf_counter(),
                    error=f"{type(exc).__name__}: {exc}",
                )

        tasks = [asyncio.create_task(worker(i)) for i in range(concurrency)]
        # Give every task a chance to park on the gate, then release all at once.
        await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        await sampler.start()
        wall_start = time.perf_counter()
        gate.set()
        results = await asyncio.gather(*tasks)
        wall_end = time.perf_counter()
        await sampler.stop()

    results.sort(key=lambda r: r.index)
    failures = [r for r in results if r.error or r.completion_tokens is None or r.completion_tokens <= 0]
    successes = [
        r for r in results if not r.error and r.completion_tokens is not None and r.completion_tokens > 0
    ]

    print(f"\n[throughput] completed: success={len(successes)}/{concurrency}, failures={len(failures)}")
    for r in failures[:10]:
        print(f"[throughput] FAIL stream={r.index}: {r.error or 'zero completion_tokens'}")

    if not successes:
        return {
            "passed": False,
            "concurrency": concurrency,
            "successes": 0,
            "failures": len(failures),
            "error": "no successful requests",
            "gpu": sampler.summary(),
        }

    total_tokens = sum(int(r.completion_tokens) for r in successes)
    usage_sources = Counter(r.usage_source for r in successes)
    wall_time = max(wall_end - wall_start, 1e-9)
    e2e_tps = total_tokens / wall_time

    # Per-stream decode statistics.  TTFT is defined as first non-empty content
    # delta time minus request send time.  Decode duration runs from the first
    # content delta to the last content delta; the first token is excluded from
    # decode token count (N - 1), matching standard TPOT definition.
    per_stream: list[dict[str, Any]] = []
    for r in successes:
        t_first = r.t_first if r.t_first is not None else r.t_start
        t_last = r.t_last_content if r.t_last_content is not None else (r.t_end or t_first)
        decode_duration = max(t_last - t_first, 1e-6)
        n_tok = int(r.completion_tokens)
        decode_tokens = max(n_tok - 1, 0)
        decode_rate = decode_tokens / decode_duration
        tpot_ms = (decode_duration * 1000.0) / max(n_tok - 1, 1)
        per_stream.append(
            {
                "index": r.index,
                "t_start": r.t_start,
                "t_first": t_first,
                "t_last": t_last,
                "t_end": r.t_end or t_last,
                "ttft_ms": (t_first - r.t_start) * 1000.0,
                "decode_duration_s": decode_duration,
                "completion_tokens": n_tok,
                "decode_tokens": decode_tokens,
                "decode_rate_tps": decode_rate,
                "tpot_ms": tpot_ms,
                "chunk_count": r.chunk_count,
                "delta_count": r.delta_count,
                "usage_source": r.usage_source,
            }
        )

    # Pure-decode aggregate throughput = sum of per-stream decode rates
    # (each stream's tokens after the first divided by its decode duration).
    pure_decode_tps = sum(s["decode_rate_tps"] for s in per_stream)

    # Steady-state all-streams-online window (exact original formula, shared helper):
    #   start = time when the last of the N streams receives its first token
    #   end   = time when the first stream receives its last content token
    # All N streams are simultaneously decoding throughout [start, end].
    steady = compute_steady_window_metrics(per_stream)
    steady_window_start = steady["start"] if steady["start"] is not None else 0.0
    steady_window_end = steady["end"] if steady["end"] is not None else 0.0
    steady_window_s = steady["duration_s"]
    steady_window_tps: Optional[float] = steady["tps"]
    steady_window_tokens: Optional[float] = steady["tokens"]

    tpot_values = [s["tpot_ms"] for s in per_stream]
    tpot_stats = compute_latency_stats(tpot_values)
    ttft_values = [s["ttft_ms"] for s in per_stream]
    ttft_stats = compute_latency_stats(ttft_values)
    total_chunks = sum(s["chunk_count"] for s in per_stream)

    threshold_ok_e2e = e2e_tps >= min_decode_tps
    threshold_ok_pure = pure_decode_tps >= min_decode_tps
    threshold_ok_steady = (
        steady_window_tps is not None and steady_window_tps >= min_decode_tps
    )

    gpu_summary = sampler.summary()

    print("\n[throughput] === 64-concurrency decode throughput summary ===")
    print(f"  concurrency                 : {concurrency}")
    print(f"  successes / failures        : {len(successes)} / {len(failures)}")
    print(f"  max_tokens / ignore_eos     : {max_tokens} / {ignore_eos}")
    print(
        f"  token counting source       : {dict(usage_sources)} "
        f"(usage.completion_tokens preferred; tokenizer fallback only if missing)"
    )
    print(f"  total completion_tokens     : {total_tokens}")
    print(f"  total SSE chunks            : {total_chunks} (NOT used as token count)")
    print(f"  wall_time                   : {wall_time:.4f} s")
    print(
        f"  [1] end-to-end total output throughput : {e2e_tps:.2f} tok/s "
        f"(sum(completion_tokens) / wall_time)  "
        f">= {min_decode_tps:.0f}: {'PASS' if threshold_ok_e2e else 'FAIL'}"
    )
    print(
        f"  [2a] pure-decode aggregate throughput  : {pure_decode_tps:.2f} tok/s "
        f"(sum per-stream (N_i-1)/(t_last_i-t_first_i), TTFT excluded)  "
        f">= {min_decode_tps:.0f}: {'PASS' if threshold_ok_pure else 'FAIL'}"
    )
    if steady_window_tps is not None:
        print(
            f"  [2b] steady-window aggregate decode    : {steady_window_tps:.2f} tok/s "
            f"(all {concurrency} streams online, window={steady_window_s:.4f}s, "
            f"~{steady_window_tokens:.1f} tokens)  "
            f">= {min_decode_tps:.0f}: {'PASS' if threshold_ok_steady else 'FAIL'}"
        )
    else:
        print(
            f"  [2b] steady-window aggregate decode    : N/A "
            f"(no positive all-{concurrency}-online window; "
            f"start={steady_window_start:.4f}, end={steady_window_end:.4f})  "
            f">= {min_decode_tps:.0f}: FAIL"
        )
    print(
        f"  [3] per-stream TPOT (ms/tok)           : "
        f"p50={tpot_stats['p50']:.3f} p95={tpot_stats['p95']:.3f} "
        f"mean={tpot_stats['mean']:.3f} min={tpot_stats['min']:.3f} "
        f"max={tpot_stats['max']:.3f}"
    )
    print(
        f"  per-stream TTFT (ms)                   : "
        f"p50={ttft_stats['p50']:.2f} p95={ttft_stats['p95']:.2f} "
        f"mean={ttft_stats['mean']:.2f}"
    )
    print(
        f"  acceptance gate (steady-window decode >= {min_decode_tps:.0f} tok/s "
        f"and zero failures): {'PASS' if (threshold_ok_steady and not failures) else 'FAIL'}"
    )
    print_gpu_summary(gpu_summary)

    passed = (not failures) and threshold_ok_steady
    return {
        "passed": passed,
        "concurrency": concurrency,
        "successes": len(successes),
        "failures": len(failures),
        "total_completion_tokens": total_tokens,
        "usage_sources": dict(usage_sources),
        "total_sse_chunks": total_chunks,
        "wall_time_s": wall_time,
        "end_to_end_tps": e2e_tps,
        "pure_decode_tps": pure_decode_tps,
        "steady_window_tps": steady_window_tps,
        "steady_window_s": steady_window_s,
        "steady_window_tokens": steady_window_tokens,
        "tpot_ms": tpot_stats,
        "ttft_ms": ttft_stats,
        "threshold_tps": min_decode_tps,
        "threshold_ok_e2e": threshold_ok_e2e,
        "threshold_ok_pure_decode": threshold_ok_pure,
        "threshold_ok_steady_window": threshold_ok_steady,
        "gpu": gpu_summary,
        "per_stream": per_stream,
        "max_tokens": max_tokens,
        "ignore_eos": ignore_eos,
    }


# ---------------------------------------------------------------------------
# Command: throughput-long (1K and 64K long-context acceptance)
# ---------------------------------------------------------------------------


def _scenario_label(target_tokens: int) -> str:
    if target_tokens % 1024 == 0:
        return f"{target_tokens // 1024}k"
    return str(target_tokens)


async def run_throughput_long(
    base_url: str,
    model: str,
    timeout_s: float,
    api_key: Optional[str],
    scenarios: Optional[list[int]] = None,
    concurrency: int = 64,
    max_tokens: int = MIN_LONG_OUTPUT_TOKENS,
    min_decode_tps: float = DEFAULT_MIN_DECODE_TPS,
    max_input_len: int = DEFAULT_MAX_INPUT_LEN,
    alignment_tolerance: int = 1,
    ignore_eos: bool = True,
    model_dir: str = DEFAULT_MODEL_DIR,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    gpu_sample_interval: float = 1.0,
    enable_gpu_sampling: bool = True,
    prompt_seed: str = DEFAULT_LONG_THROUGHPUT_SEED,
    min_output_tokens: int = MIN_LONG_OUTPUT_TOKENS,
) -> dict[str, Any]:
    if min_output_tokens < MIN_LONG_OUTPUT_TOKENS:
        raise ValueError(
            f"min_output_tokens={min_output_tokens} below hard minimum "
            f"{MIN_LONG_OUTPUT_TOKENS}"
        )
    if min_output_tokens > MAX_LONG_OUTPUT_TOKENS:
        raise ValueError(
            f"min_output_tokens={min_output_tokens} exceeds cap "
            f"{MAX_LONG_OUTPUT_TOKENS}"
        )
    if timeout_s <= 0:
        raise ValueError("--timeout must be > 0")
    if scenarios is None:
        scenarios = [1024, 65536]
    targets: list[int] = []
    for raw in scenarios:
        target = int(raw)
        if target not in targets:
            targets.append(target)
    if not targets:
        raise ValueError("at least one long-context scenario is required")
    for target in targets:
        validate_long_throughput_config(
            max_tokens=int(max_tokens),
            concurrency=int(concurrency),
            target_input_tokens=target,
            max_input_len=int(max_input_len),
            ignore_eos=bool(ignore_eos),
            alignment_tolerance=int(alignment_tolerance),
            min_output_tokens=int(min_output_tokens),
            max_output_tokens=MAX_LONG_OUTPUT_TOKENS,
        )

    total_input_tokens = int(concurrency) * sum(targets)
    print("=" * 78)
    print("[throughput-long] Qwen4 long-context acceptance: 64-concurrency decode")
    print(
        "[throughput-long] PREPARE/PREFILL CAVEAT: 64x64K input = 4,194,304 input "
        "tokens in one batch; prefill time and KV-cache/activation memory are huge "
        "(max-model-len=69632)."
    )
    print(
        f"[throughput-long] plan: concurrency={concurrency}; "
        f"scenarios={[(_scenario_label(t), t) for t in targets]}; "
        f"max_tokens={max_tokens} (required >=1024, hard cap {MAX_LONG_OUTPUT_TOKENS}); "
        f"ignore_eos={bool(ignore_eos)}; temperature=0.0; "
        f"max_input_len={max_input_len}; alignment_tolerance=+/-{alignment_tolerance}; "
        f"gate=steady-window >= {min_decode_tps:.0f} tok/s; "
        f"aggregate_input_tokens_per_run={total_input_tokens:,}"
    )
    print("=" * 78)

    base = base_url.rstrip("/")
    chat_url = f"{base}/chat/completions"
    headers = make_headers(api_key)
    extra_body = make_extra_body(reasoning_effort)

    print("[throughput-long] loading official tokenizer (read-only) ...")
    tokenizer = load_tokenizer(model_dir)
    builder = PromptBuilder(
        tokenizer,
        max_target_tokens=max(targets),
        reasoning_effort=reasoning_effort,
        tolerance=alignment_tolerance,
    )
    print(
        f"[throughput-long] template empty length={builder.empty_template_len}; "
        f"reservoir={len(builder._reservoir_ids)} tokens; "
        f"max_input_len={max_input_len}; seed={prompt_seed!r}"
    )

    scenario_reports: dict[str, dict[str, Any]] = {}
    for target in targets:
        label = _scenario_label(target)
        print(
            f"\n[throughput-long][{label}] scenario target={target} input tokens; "
            f"concurrency={concurrency}; max_tokens={max_tokens}; "
            f"output bounds=[{min_output_tokens}, {MAX_LONG_OUTPUT_TOKENS}]"
        )

        prompts: list[BuiltPrompt] = []
        try:
            for idx in range(concurrency):
                prompt = builder.build_prompt(
                    target, salt=f"{prompt_seed}:throughput-long:{label}:{idx}"
                )
                if prompt.token_count > max_input_len:
                    raise RuntimeError(
                        f"built prompt tokens {prompt.token_count} exceeds "
                        f"--max-input-len {max_input_len}"
                    )
                prompts.append(prompt)
        except Exception as exc:
            err = f"prompt preparation failed: {type(exc).__name__}: {exc}"
            print(f"[throughput-long][{label}] FAIL {err}")
            scenario_reports[label] = {
                "scenario": label,
                "target_input_tokens": target,
                "concurrency": concurrency,
                "max_tokens": max_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
                "error": err,
                "passed": False,
                "successes": 0,
                "failures": concurrency,
                "threshold_tps": min_decode_tps,
            }
            continue

        observed_inputs = [p.token_count for p in prompts]
        unique_markers = len({p.marker for p in prompts})
        max_abs_diff = max((abs(p.target_diff) for p in prompts), default=0)
        prompt_task_ok = all(
            p.content.startswith(p.marker) and "\n\nTask:\n" in p.content
            for p in prompts
        )
        input_alignment_ok = bool(
            len(prompts) == concurrency
            and max_abs_diff <= alignment_tolerance
            and unique_markers == concurrency
            and all(tok <= max_input_len for tok in observed_inputs)
            and prompt_task_ok
        )
        input_alignment = {
            "target_input_tokens": target,
            "observed_min": min(observed_inputs) if observed_inputs else None,
            "observed_max": max(observed_inputs) if observed_inputs else None,
            "observed_tokens": observed_inputs,
            "max_abs_diff": max_abs_diff,
            "alignment_tolerance": alignment_tolerance,
            "unique_markers": unique_markers,
            "prompt_count": len(prompts),
            "max_input_len": max_input_len,
            "all_within_max_input_len": all(tok <= max_input_len for tok in observed_inputs),
            "prompt_task_ok": prompt_task_ok,
            "aligned": input_alignment_ok,
            "total_scenario_input_tokens": sum(observed_inputs),
        }
        print(
            f"[throughput-long][{label}] prepared {len(prompts)} prompts: "
            f"input_tokens min={min(observed_inputs)} max={max(observed_inputs)} "
            f"target={target} max_abs_diff={max_abs_diff} "
            f"tolerance=+/-{alignment_tolerance} "
            f"unique_prefixes={unique_markers}/{concurrency} "
            f"max_input_len={max_input_len} "
            f"task_prompt_ok={prompt_task_ok} "
            f"aggregate_input_tokens={sum(observed_inputs):,}"
        )
        if not input_alignment_ok:
            err = (
                "input prompt alignment/validation failed; refusing to send "
                f"long-context load: {input_alignment}"
            )
            print(f"[throughput-long][{label}] FAIL {err}")
            scenario_reports[label] = {
                "scenario": label,
                "target_input_tokens": target,
                "concurrency": concurrency,
                "max_tokens": max_tokens,
                "min_output_tokens": min_output_tokens,
                "max_output_tokens_cap": MAX_LONG_OUTPUT_TOKENS,
                "ignore_eos": True,
                "temperature": 0.0,
                "max_input_len": max_input_len,
                "alignment_tolerance": alignment_tolerance,
                "input_alignment": input_alignment,
                "output_bounds": evaluate_long_output_bounds(
                    [], min_output_tokens, MAX_LONG_OUTPUT_TOKENS
                ),
                "usage_source_ok": False,
                "prompt_task_ok": prompt_task_ok,
                "error": err,
                "passed": False,
                "successes": 0,
                "failures": concurrency,
                "threshold_tps": min_decode_tps,
            }
            continue

        payloads = []
        for prompt in prompts:
            payloads.append(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt.content}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": 0.0,
                    "max_tokens": int(max_tokens),
                    "ignore_eos": True,
                    **extra_body,
                }
            )

        timeout = aiohttp.ClientTimeout(
            total=timeout_s,
            sock_connect=min(30.0, timeout_s),
            sock_read=timeout_s,
        )
        connector = aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=False)
        sampler = GpuSampler(
            interval_s=gpu_sample_interval, enabled=enable_gpu_sampling
        )

        results: list[StreamResult] = []
        wall_start = 0.0
        wall_end = 0.0
        async with aiohttp.ClientSession(
            headers=headers, timeout=timeout, connector=connector
        ) as session:
            gate = asyncio.Event()

            async def worker(idx: int) -> StreamResult:
                await gate.wait()
                t_send = time.perf_counter()
                try:
                    return await stream_chat_completion(
                        session,
                        chat_url,
                        payloads[idx],
                        index=idx,
                        request_start=t_send,
                        timeout_s=timeout_s,
                        tokenizer_loader=lambda: tokenizer,
                    )
                except Exception as exc:
                    return StreamResult(
                        index=idx,
                        t_start=t_send,
                        t_end=time.perf_counter(),
                        error=f"{type(exc).__name__}: {exc}",
                    )

            tasks = [asyncio.create_task(worker(i)) for i in range(concurrency)]
            await asyncio.sleep(0)
            await asyncio.sleep(0.05)
            await sampler.start()
            wall_start = time.perf_counter()
            gate.set()
            results = await asyncio.gather(*tasks)
            wall_end = time.perf_counter()
            await sampler.stop()

        results.sort(key=lambda r: r.index)
        failures = [
            r
            for r in results
            if r.error or r.completion_tokens is None or r.completion_tokens <= 0
        ]
        successes = [
            r
            for r in results
            if not r.error
            and r.completion_tokens is not None
            and r.completion_tokens > 0
        ]

        print(
            f"\n[throughput-long][{label}] completed: success={len(successes)}/"
            f"{concurrency}, failures={len(failures)}"
        )
        for r in failures[:10]:
            print(
                f"[throughput-long][{label}] FAIL stream={r.index}: "
                f"{r.error or 'zero completion_tokens'}"
            )

        total_tokens = sum(int(r.completion_tokens) for r in successes)
        usage_sources = Counter(r.usage_source for r in successes)
        wall_time = max(wall_end - wall_start, 1e-9)
        e2e_tps = total_tokens / wall_time

        per_stream: list[dict[str, Any]] = []
        for r in successes:
            t_first = r.t_first if r.t_first is not None else r.t_start
            t_last = (
                r.t_last_content
                if r.t_last_content is not None
                else (r.t_end or t_first)
            )
            decode_duration = max(t_last - t_first, 1e-6)
            n_tok = int(r.completion_tokens)
            decode_tokens = max(n_tok - 1, 0)
            decode_rate = decode_tokens / decode_duration
            tpot_ms = (decode_duration * 1000.0) / max(n_tok - 1, 1)
            per_stream.append(
                {
                    "index": r.index,
                    "t_start": r.t_start,
                    "t_first": t_first,
                    "t_last": t_last,
                    "t_end": r.t_end or t_last,
                    "ttft_ms": (t_first - r.t_start) * 1000.0,
                    "decode_duration_s": decode_duration,
                    "completion_tokens": n_tok,
                    "decode_tokens": decode_tokens,
                    "decode_rate_tps": decode_rate,
                    "tpot_ms": tpot_ms,
                    "chunk_count": r.chunk_count,
                    "delta_count": r.delta_count,
                    "usage_source": r.usage_source,
                }
            )

        pure_decode_tps = sum(s["decode_rate_tps"] for s in per_stream)
        steady = compute_steady_window_metrics(per_stream)
        steady_window_tps = steady["tps"]
        steady_window_s = steady["duration_s"]
        steady_window_tokens = steady["tokens"]
        tpot_stats = compute_latency_stats([s["tpot_ms"] for s in per_stream])
        ttft_stats = compute_latency_stats([s["ttft_ms"] for s in per_stream])
        total_chunks = sum(s["chunk_count"] for s in per_stream)

        output_bounds = evaluate_long_output_bounds(
            per_stream, min_output_tokens, MAX_LONG_OUTPUT_TOKENS
        )
        usage_source_ok = (
            len(successes) > 0
            and all(r.usage_source == "usage" for r in successes)
        )
        gate_eval = evaluate_long_scenario_gate(
            successes=len(successes),
            failures=len(failures),
            concurrency=concurrency,
            input_alignment_ok=input_alignment_ok,
            output_bounds=output_bounds,
            steady_window_tps=steady_window_tps,
            min_decode_tps=min_decode_tps,
            usage_source_ok=usage_source_ok,
            prompt_task_ok=prompt_task_ok,
        )
        threshold_ok_e2e = e2e_tps >= min_decode_tps
        threshold_ok_pure = pure_decode_tps >= min_decode_tps
        threshold_ok_steady = gate_eval["steady_window_ok"]

        print(
            f"\n[throughput-long][{label}] === 64-concurrency long-context decode summary ==="
        )
        print(f"  concurrency                 : {concurrency}")
        print(f"  input target / observed     : {target} / "
              f"[{min(observed_inputs)}, {max(observed_inputs)}] tokens "
              f"(diff<=+/-{alignment_tolerance}: "
              f"{'PASS' if max_abs_diff <= alignment_tolerance else 'FAIL'})")
        print(f"  unique random prefixes      : {unique_markers}/{concurrency}")
        print(f"  successes / failures        : {len(successes)} / {len(failures)}")
        print(
            f"  max_tokens / ignore_eos     : {max_tokens} / True "
            f"(temperature=0.0, per-stream required >={min_output_tokens} and "
            f"<= {MAX_LONG_OUTPUT_TOKENS})"
        )
        print(
            f"  token counting source       : {dict(usage_sources)} "
            f"(usage.completion_tokens required: "
            f"{'PASS' if usage_source_ok else 'FAIL'})"
        )
        print(
            f"  per-stream completion_tokens: min={output_bounds['min_completion_tokens']} "
            f"max={output_bounds['max_completion_tokens']} "
            f"min_ok={output_bounds['min_ok']} cap_ok={output_bounds['cap_ok']}"
        )
        print(f"  total completion_tokens     : {total_tokens}")
        print(f"  total SSE chunks            : {total_chunks} (NOT used as token count)")
        print(f"  wall_time                   : {wall_time:.4f} s")
        print(
            f"  [1] end-to-end total output throughput : {_fmt_stat(e2e_tps)} tok/s "
            f">= {min_decode_tps:.0f}: {'PASS' if threshold_ok_e2e else 'FAIL'}"
        )
        print(
            f"  [2a] pure-decode aggregate throughput  : {_fmt_stat(pure_decode_tps)} tok/s "
            f">= {min_decode_tps:.0f}: {'PASS' if threshold_ok_pure else 'FAIL'}"
        )
        if steady_window_tps is not None:
            print(
                f"  [2b] steady-window aggregate decode    : "
                f"{steady_window_tps:.2f} tok/s (all {concurrency} streams online, "
                f"window={steady_window_s:.4f}s, ~{steady_window_tokens:.1f} tokens) "
                f">= {min_decode_tps:.0f}: "
                f"{'PASS' if threshold_ok_steady else 'FAIL'}"
            )
        else:
            print(
                f"  [2b] steady-window aggregate decode    : N/A "
                f"(no positive all-{concurrency}-online window) >= "
                f"{min_decode_tps:.0f}: FAIL"
            )
        print(
            f"  [3] per-stream TPOT (ms/tok)           : "
            f"p50={_fmt_stat(tpot_stats['p50'], 3)} "
            f"p95={_fmt_stat(tpot_stats['p95'], 3)} "
            f"mean={_fmt_stat(tpot_stats['mean'], 3)} "
            f"min={_fmt_stat(tpot_stats['min'], 3)} "
            f"max={_fmt_stat(tpot_stats['max'], 3)}"
        )
        print(
            f"  per-stream TTFT (ms)                   : "
            f"p50={_fmt_stat(ttft_stats['p50'])} "
            f"p95={_fmt_stat(ttft_stats['p95'])} "
            f"mean={_fmt_stat(ttft_stats['mean'])}"
        )
        print(
            f"  gate breakdown: no_failures={gate_eval['no_failures']} "
            f"steady_ok={gate_eval['steady_window_ok']} "
            f"output_bounds_ok={gate_eval['output_bounds_ok']} "
            f"input_alignment_ok={gate_eval['input_alignment_ok']} "
            f"usage_source_ok={gate_eval['usage_source_ok']} "
            f"prompt_task_ok={gate_eval['prompt_task_ok']}"
        )
        print(
            f"  acceptance gate (steady-window decode >= {min_decode_tps:.0f} tok/s, "
            f"zero failures, per-stream output in [{min_output_tokens}, "
            f"{MAX_LONG_OUTPUT_TOKENS}]): "
            f"{'PASS' if gate_eval['passed'] else 'FAIL'}"
        )
        gpu_summary = sampler.summary()
        print_gpu_summary(gpu_summary)

        scenario_reports[label] = {
            "scenario": label,
            "target_input_tokens": target,
            "concurrency": concurrency,
            "max_tokens": max_tokens,
            "min_output_tokens": min_output_tokens,
            "max_output_tokens_cap": MAX_LONG_OUTPUT_TOKENS,
            "ignore_eos": True,
            "temperature": 0.0,
            "max_input_len": max_input_len,
            "alignment_tolerance": alignment_tolerance,
            "input_alignment": input_alignment,
            "prompt_task_ok": prompt_task_ok,
            "successes": len(successes),
            "failures": len(failures),
            "errors": [r.error for r in failures][:10],
            "total_completion_tokens": total_tokens,
            "usage_sources": dict(usage_sources),
            "usage_source_ok": usage_source_ok,
            "total_sse_chunks": total_chunks,
            "wall_time_s": wall_time,
            "end_to_end_tps": e2e_tps,
            "pure_decode_tps": pure_decode_tps,
            "steady_window_tps": steady_window_tps,
            "steady_window_s": steady_window_s,
            "steady_window_tokens": steady_window_tokens,
            "steady_window_start": steady["start"],
            "steady_window_end": steady["end"],
            "tpot_ms": tpot_stats,
            "ttft_ms": ttft_stats,
            "threshold_tps": min_decode_tps,
            "threshold_ok_e2e": threshold_ok_e2e,
            "threshold_ok_pure_decode": threshold_ok_pure,
            "threshold_ok_steady_window": threshold_ok_steady,
            "output_bounds": output_bounds,
            "gate": gate_eval,
            "passed": gate_eval["passed"],
            "gpu": gpu_summary,
            "per_stream": per_stream,
        }

    overall_passed = bool(
        len(scenario_reports) == len(targets)
        and all(r.get("passed") for r in scenario_reports.values())
    )
    print("\n" + "=" * 78)
    print(
        f"THROUGHPUT-LONG RESULT: {'PASS' if overall_passed else 'FAIL'} "
        f"(scenarios={list(scenario_reports.keys())})"
    )
    print("=" * 78)
    return {
        "mode": "throughput-long",
        "passed": overall_passed,
        "concurrency": concurrency,
        "scenarios_requested": targets,
        "max_tokens": max_tokens,
        "min_output_tokens": min_output_tokens,
        "max_output_tokens_cap": MAX_LONG_OUTPUT_TOKENS,
        "ignore_eos": True,
        "temperature": 0.0,
        "max_input_len": max_input_len,
        "alignment_tolerance": alignment_tolerance,
        "threshold_tps": min_decode_tps,
        "prompt_seed": prompt_seed,
        "aggregate_input_tokens": total_input_tokens,
        "prefill_caveat": (
            "64 concurrent 64K-token prompts = 4,194,304 input tokens per scenario; "
            "prefill latency and KV-cache/activation memory are very large "
            "(max-model-len=69632)."
        ),
        "scenarios": scenario_reports,
    }


# ---------------------------------------------------------------------------
# Offline mock OpenAI-compatible SSE server (for --self-test)
# ---------------------------------------------------------------------------


_MOCK_STREAM_WORDS = [
    "parallel", "decode", "stream", "token", "batch", "window", "steady",
    "latency", "throughput", "memory", "compute", "cache", "request",
    "output", "model", "sample", "pipeline", "worker", "scheduler", "tensor",
]

_MOCK_LONG_SUBJECTS = [
    "The control unit", "The arithmetic logic unit", "The instruction decoder",
    "The register file", "The load-store queue", "The branch predictor",
    "The memory management unit", "The execution pipeline", "The retire stage",
    "The fetch engine",
]
_MOCK_LONG_VERBS = [
    "coordinates", "inspects", "schedules", "decodes", "computes", "retires",
    "buffers", "dispatches", "tracks", "validates", "assembles", "forwards",
]
_MOCK_LONG_OBJECTS = [
    "incoming instructions", "operand values", "memory addresses",
    "register dependencies", "speculative paths", "cache lines",
    "micro-operations", "pipeline stages", "control signals",
    "branch targets", "outstanding requests", "partial results",
]
_MOCK_LONG_CLAUSES = [
    "while preserving architectural state",
    "before the next clock edge arrives",
    "without stalling unrelated work",
    "to keep every stage balanced",
    "so dependent operations remain correct",
    "and passes results downstream promptly",
    "under strict timing constraints",
    "using compact hardware tables",
    "to minimize wasted energy",
    "for predictable sustained throughput",
]
_MOCK_LONG_OPENERS = [
    "Step {idx}:", "Consider stage {idx}:", "During cycle {idx}:",
    "At phase {idx}:", "In pipeline level {idx}:", "For operation {idx}:",
]


class MockOpenAIServer:
    """Small async OpenAI-compatible chat/mock server for offline self-testing."""

    def __init__(self, model: str):
        from aiohttp import web

        self._web = web
        self.model = model
        self.records: list[dict[str, Any]] = []
        self.port: Optional[int] = None
        self._runner = None
        self._site = None
        self._rng = random.Random(20261227)
        # Self-test hooks (reset after use; default behavior is unchanged).
        self.prefill_delay_scale: float = 1.0
        self.completion_tokens_override: Optional[int] = None
        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app.router.add_get("/v1/models", self._handle_models)
        self.app.router.add_post("/v1/chat/completions", self._handle_chat)
        self.app.router.add_get("/health", self._handle_health)

    async def start(self) -> int:
        self._runner = self._web.AppRunner(self.app, access_log=None)
        await self._runner.setup()
        last_exc: Optional[Exception] = None
        for _ in range(20):
            port = self._rng.randint(18000, 19999)
            site = self._web.TCPSite(self._runner, "127.0.0.1", port)
            try:
                await site.start()
                self._site = site
                self.port = port
                return port
            except OSError as exc:
                last_exc = exc
                continue
        # Fallback: let OS choose an ephemeral high port.
        site = self._web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self._site = site
        sockets = getattr(site, "_server", None)
        if sockets is not None and sockets.sockets:
            self.port = sockets.sockets[0].getsockname()[1]
        else:
            await self._runner.cleanup()
            raise RuntimeError(f"could not bind mock server: {last_exc}")
        return self.port

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def _handle_health(self, request):
        return self._web.json_response({"status": "ok"})

    async def _handle_models(self, request):
        return self._web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.model,
                        "object": "model",
                        "created": 0,
                        "owned_by": "mock",
                    }
                ],
            }
        )

    @staticmethod
    def _user_content(body: dict[str, Any]) -> str:
        messages = body.get("messages") or []
        parts = []
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                c = msg.get("content", "")
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):
                    parts.append(
                        "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p)
                            for p in c
                        )
                    )
        return "\n".join(parts)

    def _generate_nonstream_text(self, content: str, max_tokens: int) -> str:
        if "2 + 2" in content or "2+2" in content:
            return "2 + 2 equals 4."
        seed = int(hashlib.sha256(content.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        if max_tokens >= 1024 or "detailed" in content.lower():
            sentences = []
            for i in range(34):
                opener = rng.choice(_MOCK_LONG_OPENERS).format(idx=i + 1)
                subj = rng.choice(_MOCK_LONG_SUBJECTS)
                verb = rng.choice(_MOCK_LONG_VERBS)
                obj = rng.choice(_MOCK_LONG_OBJECTS)
                clause = rng.choice(_MOCK_LONG_CLAUSES)
                sentences.append(f"{opener} {subj} {verb} {obj} {clause}.")
            text = " ".join(sentences)
            # Keep it comfortably inside max_tokens for the mock.
            words = text.split()
            limit = max(20, min(max_tokens - 8, 500))
            return " ".join(words[:limit])
        subj = rng.choice(_MOCK_LONG_SUBJECTS)
        verb = rng.choice(_MOCK_LONG_VERBS)
        obj = rng.choice(_MOCK_LONG_OBJECTS)
        return f"{subj} {verb} {obj} and returns the result."

    @staticmethod
    def _approx_token_count(text: str) -> int:
        return max(1, len(re.findall(r"\S+", text)))

    async def _handle_chat(self, request):
        web = self._web
        req_start = time.perf_counter()
        body = await request.json()
        content = self._user_content(body)
        model = body.get("model") or self.model
        stream = bool(body.get("stream"))
        max_tokens = int(body.get("max_tokens") or 256)
        ignore_eos = bool(body.get("ignore_eos", False))
        temperature = body.get("temperature", 0.0)
        ctk = body.get("chat_template_kwargs") or {}
        reasoning_effort = ctk.get("reasoning_effort") if isinstance(ctk, dict) else None
        stream_options = body.get("stream_options") or {}

        record: dict[str, Any] = {
            "time": req_start,
            "stream": stream,
            "model": model,
            "max_tokens": max_tokens,
            "ignore_eos": ignore_eos,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            "include_usage": bool(
                isinstance(stream_options, dict)
                and stream_options.get("include_usage")
            ),
            "prompt_chars": len(content),
            "prompt_head": content[:80],
            "completion_tokens_claimed": 0,
            "chunks_emitted": 0,
            "completed": False,
        }
        self.records.append(record)

        if not stream:
            text = self._generate_nonstream_text(content, max_tokens)
            completion_tokens = min(max_tokens, self._approx_token_count(text))
            prompt_tokens = max(1, len(content) // 4)
            record["completion_tokens_claimed"] = completion_tokens
            record["chunks_emitted"] = 1
            record["completed"] = True
            return web.json_response(
                {
                    "id": f"chatcmpl-mock-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )

        # Streaming path.
        if ignore_eos:
            target_tokens = max_tokens
        else:
            target_tokens = min(max_tokens, 128)
        if self.completion_tokens_override is not None:
            target_tokens = int(self.completion_tokens_override)
        target_tokens = max(1, target_tokens)
        chunk_size = 8
        num_chunks = max(1, math.ceil(target_tokens / chunk_size))

        # Simulate prefill / TTFT delay. Long 32K/64K prompts are slower than 1K.
        if len(content) > 20000:
            ttft_delay = 0.12
        elif len(content) > 4000:
            ttft_delay = 0.06
        else:
            ttft_delay = 0.025
        ttft_delay += self._rng.uniform(0.0, 0.01)
        ttft_delay *= max(0.0, float(self.prefill_delay_scale))

        # Decode pacing: throughput-style requests (large max_tokens) stream
        # multi-token deltas over a measurable decode window.
        if max_tokens >= 128:
            chunk_delay = self._rng.uniform(0.0025, 0.0040)
        else:
            chunk_delay = 0.0005

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        completion_id = f"chatcmpl-mock-{uuid.uuid4().hex[:8]}"
        created = int(time.time())

        async def send_sse(obj: dict[str, Any]) -> None:
            line = "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"
            await resp.write(line.encode("utf-8"))

        try:
            # Role-only chunk has empty content; TTFT timer must skip it.
            await send_sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            await asyncio.sleep(ttft_delay)

            stream_id = len(self.records)
            emitted_chunks = 0
            for chunk_idx in range(num_chunks):
                remaining = target_tokens - chunk_idx * chunk_size
                chunk_tokens = min(chunk_size, remaining)
                words = [
                    _MOCK_STREAM_WORDS[
                        (stream_id + chunk_idx * 3 + j) % len(_MOCK_STREAM_WORDS)
                    ]
                    for j in range(chunk_tokens)
                ]
                text_delta = " ".join(words) + " "
                await send_sse(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": text_delta},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                emitted_chunks += 1
                if chunk_idx + 1 < num_chunks:
                    await asyncio.sleep(chunk_delay)

            await send_sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": (
                                "length" if ignore_eos or target_tokens >= max_tokens else "stop"
                            ),
                        }
                    ],
                }
            )
            prompt_tokens = max(1, len(content) // 4)
            if isinstance(stream_options, dict) and stream_options.get("include_usage"):
                await send_sse(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": target_tokens,
                            "total_tokens": prompt_tokens + target_tokens,
                        },
                    }
                )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            record["completion_tokens_claimed"] = target_tokens
            record["chunks_emitted"] = emitted_chunks
            record["completed"] = True
        except (ConnectionResetError, asyncio.CancelledError):
            record["completed"] = False
            try:
                await resp.write_eof()
            except Exception:
                pass
        return resp


# ---------------------------------------------------------------------------
# Self test
# ---------------------------------------------------------------------------


def write_json_summary(path: str, payload: dict[str, Any]) -> str:
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = abs_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
        fh.write("\n")
    os.replace(tmp_path, abs_path)
    print(f"[json] summary written to {abs_path}")
    return abs_path


async def run_self_test(args) -> int:
    print("=" * 78)
    print("Qwen4-35B-A3B long-context benchmark suite -- offline self-test")
    print("=" * 78)
    mock = MockOpenAIServer(args.model)
    port = await mock.start()
    base_url = f"http://127.0.0.1:{port}/v1"
    print(f"[self-test] mock OpenAI SSE server started on 127.0.0.1:{port}")

    failures: list[str] = []
    checks: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {}

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"[self-test] {'PASS' if ok else 'FAIL'} {name}: {detail}")
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append(f"{name}: {detail}")

    def check_raises(name: str, fn, expected: str = "ValueError") -> None:
        try:
            fn()
        except ValueError as exc:
            check(name, True, f"raised TypeError/ValueError as expected: {exc}")
        except Exception as exc:
            check(name, False, f"raised {type(exc).__name__} instead of {expected}: {exc}")
        else:
            check(name, False, f"did not raise {expected}")

    tol = int(getattr(args, "alignment_tolerance", 1))
    max_input_len = int(getattr(args, "max_input_len", DEFAULT_MAX_INPUT_LEN))
    min_tps = float(getattr(args, "min_decode_tps", DEFAULT_MIN_DECODE_TPS))

    try:
        # ------------------------------------------------------------------
        # STEP 1: smoke (must stay unchanged / backward compatible)
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("SELF-TEST STEP 1/6: smoke (unchanged legacy behavior)")
        print("=" * 78)
        smoke = await run_smoke(
            base_url=base_url,
            model=args.model,
            timeout_s=args.timeout,
            api_key=args.api_key,
            reasoning_effort=args.reasoning_effort,
        )
        check("smoke_all_checks", bool(smoke.get("passed")), str(smoke.get("checks")))
        check(
            "smoke_determinism_identical",
            bool((smoke.get("determinism") or {}).get("identical")),
            f"content={(smoke.get('determinism') or {}).get('content')!r}",
        )
        check(
            "smoke_long_generation_present",
            bool((smoke.get("long_generation") or {}).get("content")),
            f"chars={len(((smoke.get('long_generation') or {}).get('content') or ''))}",
        )
        artifacts["smoke"] = smoke

        # ------------------------------------------------------------------
        # STEP 2: TTFT 1K / 32K / 64K concurrency=1 + concurrency=64 @ 1K
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("SELF-TEST STEP 2/6: TTFT (exact 1024 / 32768 / 65536 token prompts, c=1)")
        print("=" * 78)
        ttft = await run_ttft(
            base_url=base_url,
            model=args.model,
            timeout_s=args.timeout,
            api_key=args.api_key,
            rounds_1k=2,
            rounds_32k=1,
            rounds_64k=1,
            warmup=1,
            max_tokens=16,
            model_dir=args.model_dir,
            reasoning_effort=args.reasoning_effort,
            sizes=[1024, 32768, 65536],
            concurrency=1,
            alignment_tolerance=tol,
            max_input_len=max_input_len,
            prompt_seed="selftest-ttft",
        )
        check("ttft_long_overall_passed", bool(ttft.get("passed")), f"passed={ttft.get('passed')}")
        for size in (1024, 32768, 65536):
            r = ttft.get(size) or {}
            check(
                f"ttft_{size}_token_alignment",
                bool(r.get("aligned_within_tolerance"))
                and int(r.get("max_abs_diff", 99)) <= tol,
                f"observed={r.get('observed_tokens')} "
                f"max_abs_diff={r.get('max_abs_diff')} tolerance={tol}",
            )
            stats = r.get("stats") or {}
            check(
                f"ttft_{size}_measured",
                stats.get("count", 0) > 0
                and all(
                    stats.get(k) is not None and stats.get(k) > 0
                    for k in ("min", "mean", "p50", "p95", "max")
                ),
                f"stats={stats}",
            )
            check(
                f"ttft_{size}_unique_random_prefixes",
                r.get("unique_markers", 0) == len(r.get("observed_tokens") or []),
                f"unique={r.get('unique_markers')} total={len(r.get('observed_tokens') or [])}",
            )
            check(
                f"ttft_{size}_result_passed",
                bool(r.get("passed")) and int(r.get("failed_requests", 1)) == 0,
                f"passed={r.get('passed')} failed_requests={r.get('failed_requests')}",
            )

        print("\n" + "=" * 78)
        print("SELF-TEST STEP 2b/6: TTFT concurrency=64 @ 1024 tokens (concurrent path)")
        print("=" * 78)
        ttft_c64 = await run_ttft(
            base_url=base_url,
            model=args.model,
            timeout_s=args.timeout,
            api_key=args.api_key,
            rounds_1k=1,
            rounds_32k=0,
            rounds_64k=0,
            warmup=0,
            max_tokens=16,
            model_dir=args.model_dir,
            reasoning_effort=args.reasoning_effort,
            sizes=[1024],
            concurrency=64,
            alignment_tolerance=tol,
            max_input_len=max_input_len,
            prompt_seed="selftest-ttft-c64",
        )
        rc64 = ttft_c64.get(1024) or {}
        stats_c64 = rc64.get("stats") or {}
        check(
            "ttft_concurrency_64_1k",
            bool(ttft_c64.get("passed"))
            and int(rc64.get("measured_count", 0)) == 64
            and int(rc64.get("unique_markers", 0)) == 64
            and bool(rc64.get("aligned_within_tolerance"))
            and stats_c64.get("p50") is not None
            and stats_c64.get("p95") is not None
            and stats_c64.get("mean") is not None,
            f"passed={ttft_c64.get('passed')} measured={rc64.get('measured_count')} "
            f"unique={rc64.get('unique_markers')} stats={stats_c64}",
        )
        artifacts["ttft_long_c1"] = ttft
        artifacts["ttft_c64_1k"] = ttft_c64

        # ------------------------------------------------------------------
        # STEP 3: legacy throughput (backward compatibility)
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("SELF-TEST STEP 3/6: legacy throughput (64 concurrent, 256-512 in, 512 out)")
        print("=" * 78)
        self_legacy_max_tokens = 512
        thr = await run_throughput(
            base_url=base_url,
            model=args.model,
            timeout_s=args.timeout,
            api_key=args.api_key,
            concurrency=64,
            max_tokens=self_legacy_max_tokens,
            input_min=256,
            input_max=512,
            ignore_eos=True,
            min_decode_tps=args.min_decode_tps,
            model_dir=args.model_dir,
            reasoning_effort=args.reasoning_effort,
            gpu_sample_interval=args.gpu_sample_interval,
            enable_gpu_sampling=not args.no_gpu_sampling,
        )
        check(
            "legacy_throughput_64_successes",
            int(thr.get("successes", 0)) == 64 and int(thr.get("failures", 0)) == 0,
            f"successes={thr.get('successes')} failures={thr.get('failures')}",
        )
        expected_tokens = 64 * self_legacy_max_tokens
        check(
            "legacy_throughput_usage_based_total_tokens",
            int(thr.get("total_completion_tokens", -1)) == expected_tokens
            and thr.get("usage_sources") == {"usage": 64},
            f"total_completion_tokens={thr.get('total_completion_tokens')} "
            f"expected={expected_tokens} sources={thr.get('usage_sources')}",
        )
        check(
            "legacy_throughput_multi_token_delta_not_chunk_counted",
            int(thr.get("total_sse_chunks", 10**9)) < int(thr.get("total_completion_tokens", 0)),
            f"chunks={thr.get('total_sse_chunks')} tokens={thr.get('total_completion_tokens')}",
        )
        check(
            "legacy_throughput_steady_window_passed",
            bool(thr.get("passed"))
            and float(thr.get("steady_window_tps") or 0.0)
            >= float(thr.get("threshold_tps") or args.min_decode_tps),
            f"steady_window_tps={thr.get('steady_window_tps')} "
            f"threshold={thr.get('threshold_tps')}",
        )
        artifacts["throughput_legacy"] = thr

        # ------------------------------------------------------------------
        # STEP 4: long-context throughput at BOTH 1K and 64K inputs
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("SELF-TEST STEP 4/6: throughput-long (64 concurrent, 1K + 64K input, 1024 out)")
        print("=" * 78)
        self_long_max_tokens = 1024
        long_res = await run_throughput_long(
            base_url=base_url,
            model=args.model,
            timeout_s=args.timeout,
            api_key=args.api_key,
            scenarios=[1024, 65536],
            concurrency=64,
            max_tokens=self_long_max_tokens,
            min_decode_tps=args.min_decode_tps,
            max_input_len=max_input_len,
            alignment_tolerance=tol,
            ignore_eos=True,
            model_dir=args.model_dir,
            reasoning_effort=args.reasoning_effort,
            gpu_sample_interval=args.gpu_sample_interval,
            enable_gpu_sampling=not args.no_gpu_sampling,
            prompt_seed="selftest-long-v1",
        )
        check(
            "long_throughput_overall_passed",
            bool(long_res.get("passed"))
            and set((long_res.get("scenarios") or {}).keys()) == {"1k", "64k"},
            f"passed={long_res.get('passed')} scenarios="
            f"{list((long_res.get('scenarios') or {}).keys())}",
        )
        for label, target in (("1k", 1024), ("64k", 65536)):
            sc = (long_res.get("scenarios") or {}).get(label) or {}
            check(
                f"long_{label}_scenario_present_and_passed",
                bool(sc) and bool(sc.get("passed")) and int(sc.get("target_input_tokens", -1)) == target,
                f"present={bool(sc)} passed={sc.get('passed')} target={sc.get('target_input_tokens')}",
            )
            check(
                f"long_{label}_successes_64_zero_failures",
                int(sc.get("successes", 0)) == 64 and int(sc.get("failures", 1)) == 0,
                f"successes={sc.get('successes')} failures={sc.get('failures')}",
            )
            ia = sc.get("input_alignment") or {}
            observed = ia.get("observed_tokens") or []
            check(
                f"long_{label}_input_tokens_aligned",
                bool(ia.get("aligned"))
                and int(ia.get("max_abs_diff", 99)) <= tol
                and int(ia.get("unique_markers", 0)) == 64
                and len(observed) == 64
                and all(abs(int(x) - target) <= tol for x in observed)
                and bool(ia.get("all_within_max_input_len"))
                and bool(sc.get("prompt_task_ok")),
                f"target={target} observed_min={ia.get('observed_min')} "
                f"observed_max={ia.get('observed_max')} "
                f"max_abs_diff={ia.get('max_abs_diff')} tolerance={tol} "
                f"unique={ia.get('unique_markers')} task_ok={sc.get('prompt_task_ok')}",
            )
            check(
                f"long_{label}_usage_completion_tokens",
                int(sc.get("total_completion_tokens", -1)) == 64 * self_long_max_tokens
                and sc.get("usage_sources") == {"usage": 64}
                and bool(sc.get("usage_source_ok"))
                and int(sc.get("total_sse_chunks", 10**9)) < int(sc.get("total_completion_tokens", 0)),
                f"total={sc.get('total_completion_tokens')} "
                f"expected={64 * self_long_max_tokens} sources={sc.get('usage_sources')} "
                f"chunks={sc.get('total_sse_chunks')}",
            )
            bounds = sc.get("output_bounds") or {}
            check(
                f"long_{label}_per_stream_output_bounds",
                bool(bounds.get("min_ok"))
                and bool(bounds.get("cap_ok"))
                and int(bounds.get("min_completion_tokens", 0)) >= MIN_LONG_OUTPUT_TOKENS
                and int(bounds.get("max_completion_tokens", 10**9)) <= MAX_LONG_OUTPUT_TOKENS
                and int(bounds.get("count", 0)) == 64,
                f"bounds={bounds}",
            )
            check(
                f"long_{label}_steady_window_gate",
                bool(sc.get("passed"))
                and bool(sc.get("threshold_ok_steady_window"))
                and float(sc.get("steady_window_tps") or 0.0) >= min_tps
                and float(sc.get("steady_window_s") or 0.0) > 0.0
                and float(sc.get("steady_window_tokens") or 0.0) > 0.0,
                f"passed={sc.get('passed')} steady_window_tps={sc.get('steady_window_tps')} "
                f"threshold={sc.get('threshold_tps')} window_s={sc.get('steady_window_s')}",
            )
            tpot = sc.get("tpot_ms") or {}
            ttft_s = sc.get("ttft_ms") or {}
            check(
                f"long_{label}_metrics_complete",
                all(tpot.get(k) is not None for k in ("p50", "p95", "mean"))
                and all(ttft_s.get(k) is not None for k in ("p50", "p95", "mean")),
                f"tpot={tpot} ttft={ttft_s}",
            )
        artifacts["throughput_long"] = long_res

        # Validate mock-side request records for the long-context runs.
        print("\n[self-test] validating mock records for long-context 64x(1K/64K) ...")
        long_records = [
            r
            for r in mock.records
            if r.get("stream")
            and r.get("max_tokens") == self_long_max_tokens
            and r.get("ignore_eos") is True
        ]
        long_heads = {r.get("prompt_head") for r in long_records}
        check(
            "mock_long_128_unique_streams",
            len(long_records) == 128
            and len(long_heads) == 128
            and all(
                str(r.get("prompt_head", "")).startswith("Unique request ID:")
                for r in long_records
            ),
            f"records={len(long_records)} unique_heads={len(long_heads)}",
        )
        check(
            "mock_long_all_temp0_ignore_eos_usage_reasoning_off",
            all(
                r.get("temperature") == 0.0
                and r.get("ignore_eos") is True
                and r.get("include_usage") is True
                and r.get("reasoning_effort") == args.reasoning_effort
                for r in long_records
            ),
            f"count={len(long_records)}",
        )
        check(
            "mock_long_usage_matches_request_and_multi_token_deltas",
            all(
                r.get("completion_tokens_claimed") == self_long_max_tokens
                and 0 < r.get("chunks_emitted", 0) < r.get("completion_tokens_claimed", 0)
                for r in long_records
            ),
            f"all_claimed={self_long_max_tokens} "
            f"chunks_min={min((r.get('chunks_emitted', 0) for r in long_records), default=0)} "
            f"chunks_max={max((r.get('chunks_emitted', 0) for r in long_records), default=0)}",
        )
        char_64k = [r.get("prompt_chars", 0) for r in long_records if r.get("prompt_chars", 0) > 100000]
        char_1k = [r.get("prompt_chars", 0) for r in long_records if r.get("prompt_chars", 0) <= 100000]
        check(
            "mock_long_prompt_sizes_match_1k_and_64k",
            len(char_64k) == 64
            and len(char_1k) == 64
            and min(char_64k, default=0) > 150000
            and max(char_1k, default=10**9) < 30000,
            f"64k_records={len(char_64k)} min_chars={min(char_64k, default=0)} "
            f"1k_records={len(char_1k)} max_chars={max(char_1k, default=0)}",
        )

        # ------------------------------------------------------------------
        # STEP 5: hard config / <=2000 / gate / steady-window unit checks
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("SELF-TEST STEP 5/6: config bounds, <=2000 gate, steady formula, timeout")
        print("=" * 78)
        base_cfg = dict(
            concurrency=64,
            target_input_tokens=1024,
            max_input_len=max_input_len,
            ignore_eos=True,
            alignment_tolerance=tol,
        )
        validate_long_throughput_config(max_tokens=1024, **base_cfg)
        validate_long_throughput_config(max_tokens=2000, **base_cfg)
        check("long_config_accepts_1024_and_2000", True, "1024 and 2000 accepted")
        check_raises(
            "long_config_rejects_max_tokens_gt_2000",
            lambda: validate_long_throughput_config(max_tokens=2048, **base_cfg),
        )
        check_raises(
            "long_config_rejects_max_tokens_lt_1024",
            lambda: validate_long_throughput_config(max_tokens=1023, **base_cfg),
        )
        check_raises(
            "long_config_rejects_input_over_max_input_len",
            lambda: validate_long_throughput_config(
                max_tokens=1024, **{**base_cfg, "target_input_tokens": max_input_len + 1}
            ),
        )
        check_raises(
            "long_config_rejects_concurrency_not_64",
            lambda: validate_long_throughput_config(
                max_tokens=1024, **{**base_cfg, "concurrency": 63}
            ),
        )
        check_raises(
            "long_config_rejects_ignore_eos_false",
            lambda: validate_long_throughput_config(
                max_tokens=1024, **{**base_cfg, "ignore_eos": False}
            ),
        )

        # Exact steady-window formula unit test with known synthetic streams.
        synthetic = [
            {"t_first": 1.0, "t_last": 5.0, "decode_rate_tps": 10.0},
            {"t_first": 2.0, "t_last": 6.0, "decode_rate_tps": 20.0},
            {"t_first": 0.5, "t_last": 4.0, "decode_rate_tps": 5.0},
            {"t_first": 1.5, "t_last": 5.5, "decode_rate_tps": 8.0},
        ]
        steady_syn = compute_steady_window_metrics(synthetic)
        # window [2.0, 4.0], duration 2.0; tokens = 2*(10+20+5+8) = 86; tps = 43
        check(
            "steady_window_formula_exact",
            abs(float(steady_syn["start"]) - 2.0) < 1e-9
            and abs(float(steady_syn["end"]) - 4.0) < 1e-9
            and abs(float(steady_syn["duration_s"]) - 2.0) < 1e-9
            and abs(float(steady_syn["tokens"]) - 86.0) < 1e-9
            and abs(float(steady_syn["tps"]) - 43.0) < 1e-9,
            f"computed={steady_syn} expected start=2 end=4 tokens=86 tps=43",
        )

        # Per-stream <=2000 gate unit tests.
        good_streams = [
            {"index": i, "completion_tokens": 1024} for i in range(64)
        ]
        over_streams = [
            {"index": i, "completion_tokens": 1024} for i in range(63)
        ] + [{"index": 63, "completion_tokens": 2001}]
        below_streams = [
            {"index": i, "completion_tokens": 1024} for i in range(63)
        ] + [{"index": 63, "completion_tokens": 1023}]
        bounds_good = evaluate_long_output_bounds(good_streams)
        bounds_over = evaluate_long_output_bounds(over_streams)
        bounds_below = evaluate_long_output_bounds(below_streams)
        gate_good = evaluate_long_scenario_gate(
            successes=64,
            failures=0,
            concurrency=64,
            input_alignment_ok=True,
            output_bounds=bounds_good,
            steady_window_tps=1200.0,
            min_decode_tps=1200.0,
            usage_source_ok=True,
            prompt_task_ok=True,
        )
        gate_over = evaluate_long_scenario_gate(
            successes=64,
            failures=0,
            concurrency=64,
            input_alignment_ok=True,
            output_bounds=bounds_over,
            steady_window_tps=5000.0,
            min_decode_tps=1200.0,
            usage_source_ok=True,
            prompt_task_ok=True,
        )
        gate_below = evaluate_long_scenario_gate(
            successes=64,
            failures=0,
            concurrency=64,
            input_alignment_ok=True,
            output_bounds=bounds_below,
            steady_window_tps=1200.0,
            min_decode_tps=1200.0,
            usage_source_ok=True,
            prompt_task_ok=True,
        )
        gate_slow = evaluate_long_scenario_gate(
            successes=64,
            failures=0,
            concurrency=64,
            input_alignment_ok=True,
            output_bounds=bounds_good,
            steady_window_tps=1199.9,
            min_decode_tps=1200.0,
            usage_source_ok=True,
            prompt_task_ok=True,
        )
        check(
            "output_bounds_gate_accepts_1024_to_2000",
            bool(bounds_good["min_ok"])
            and bool(bounds_good["cap_ok"])
            and bool(gate_good["passed"]),
            f"bounds={bounds_good} gate={gate_good}",
        )
        check(
            "output_bounds_gate_rejects_2001",
            not bool(bounds_over["cap_ok"])
            and int(bounds_over["max_completion_tokens"]) == 2001
            and not bool(gate_over["passed"]),
            f"bounds={bounds_over} gate={gate_over}",
        )
        check(
            "output_bounds_gate_rejects_below_1024",
            not bool(bounds_below["min_ok"])
            and not bool(gate_below["passed"]),
            f"bounds={bounds_below} gate={gate_below}",
        )
        check(
            "steady_window_threshold_not_weakened",
            not bool(gate_slow["passed"]) and not bool(gate_slow["steady_window_ok"]),
            f"gate={gate_slow}",
        )

        # Timeout propagation + failure accounting (mock prefill artificially slowed).
        mock.prefill_delay_scale = 10.0
        timed_out = False
        timeout_elapsed = 0.0
        timeout_err = ""
        try:
            timeout = aiohttp.ClientTimeout(total=0.12, sock_connect=0.12, sock_read=0.12)
            async with aiohttp.ClientSession(
                headers=make_headers(args.api_key), timeout=timeout
            ) as timeout_session:
                payload = {
                    "model": args.model,
                    "messages": [
                        {"role": "user", "content": "Unique request ID: selftest-timeout."}
                    ],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "ignore_eos": True,
                }
                t0 = time.perf_counter()
                try:
                    await stream_chat_completion(
                        timeout_session,
                        f"{base_url}/chat/completions",
                        payload,
                        timeout_s=0.12,
                    )
                except Exception as exc:
                    timeout_elapsed = time.perf_counter() - t0
                    timeout_err = f"{type(exc).__name__}: {exc}"
                    timed_out = (
                        isinstance(exc, (asyncio.TimeoutError, aiohttp.ServerTimeoutError))
                        or "timeout" in timeout_err.lower()
                    )
        finally:
            mock.prefill_delay_scale = 1.0
        check(
            "timeout_raises_within_bound",
            timed_out and 0.05 <= timeout_elapsed <= 2.0,
            f"timed_out={timed_out} elapsed={timeout_elapsed:.3f}s err={timeout_err!r}",
        )

        mock.prefill_delay_scale = 10.0
        try:
            thr_timeout = await run_throughput(
                base_url=base_url,
                model=args.model,
                timeout_s=0.12,
                api_key=args.api_key,
                concurrency=2,
                max_tokens=16,
                input_min=256,
                input_max=256,
                ignore_eos=True,
                min_decode_tps=args.min_decode_tps,
                model_dir=args.model_dir,
                reasoning_effort=args.reasoning_effort,
                enable_gpu_sampling=False,
            )
        finally:
            mock.prefill_delay_scale = 1.0
            await asyncio.sleep(0.35)
        check(
            "timeout_counted_as_failure_no_hang",
            not bool(thr_timeout.get("passed"))
            and int(thr_timeout.get("failures", 0)) == 2
            and int(thr_timeout.get("successes", -1)) == 0,
            f"passed={thr_timeout.get('passed')} successes={thr_timeout.get('successes')} "
            f"failures={thr_timeout.get('failures')} error={thr_timeout.get('error')}",
        )

        # ------------------------------------------------------------------
        # STEP 6: end-to-end <=2000 cap gate against a misbehaving mock server
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("SELF-TEST STEP 6/6: <=2000 per-stream cap gate end-to-end (mock returns 2001)")
        print("=" * 78)
        mock.completion_tokens_override = 2001
        try:
            cap_res = await run_throughput_long(
                base_url=base_url,
                model=args.model,
                timeout_s=args.timeout,
                api_key=args.api_key,
                scenarios=[1024],
                concurrency=64,
                max_tokens=1024,
                min_decode_tps=args.min_decode_tps,
                max_input_len=max_input_len,
                alignment_tolerance=tol,
                ignore_eos=True,
                model_dir=args.model_dir,
                reasoning_effort=args.reasoning_effort,
                gpu_sample_interval=args.gpu_sample_interval,
                enable_gpu_sampling=False,
                prompt_seed="selftest-cap-2001",
            )
        finally:
            mock.completion_tokens_override = None
        cap_sc = (cap_res.get("scenarios") or {}).get("1k") or {}
        cap_bounds = cap_sc.get("output_bounds") or {}
        cap_gate = cap_sc.get("gate") or {}
        check(
            "long_output_cap_gate_rejects_server_2001",
            not bool(cap_res.get("passed"))
            and not bool(cap_sc.get("passed"))
            and cap_bounds.get("cap_ok") is False
            and int(cap_bounds.get("max_completion_tokens", 0)) == 2001
            and int(cap_bounds.get("above_cap_count", 0)) == 64
            and cap_gate.get("output_bounds_ok") is False,
            f"overall_passed={cap_res.get('passed')} scenario_passed={cap_sc.get('passed')} "
            f"bounds={cap_bounds} gate={cap_gate}",
        )
        artifacts["cap_2001_test"] = cap_res

    except Exception as exc:
        check("self_test_unexpected_exception", False, f"{type(exc).__name__}: {exc}")
        import traceback

        traceback.print_exc()
    finally:
        await mock.stop()
        print("\n[self-test] mock server stopped cleanly.")

    summary_payload = {
        "command": "self-test",
        "timestamp": time.time(),
        "passed": len(failures) == 0,
        "failed_checks": failures,
        "checks": checks,
        "artifacts": artifacts,
    }
    json_path = getattr(args, "json_out", None) or os.path.join(
        _SCRIPT_DIR, "logs", "self_test_summary.json"
    )
    try:
        write_json_summary(json_path, summary_payload)
    except Exception as exc:
        print(f"[self-test] FAIL writing summary JSON to {json_path}: {exc}")
        failures.append(f"summary_json_write: {exc}")

    if failures:
        print("\n" + "=" * 78)
        print(f"SELF-TEST RESULT: FAIL ({len(failures)} failures)")
        for f in failures:
            print(f"  - {f}")
        print("=" * 78)
        return 1
    print("\n" + "=" * 78)
    print(
        "SELF-TEST RESULT: PASS (smoke / TTFT 1K+32K+64K / legacy throughput / "
        "long-context 1K+64K throughput / <=2000 cap / timeout / steady-window)"
    )
    print("=" * 78)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common_args(parser: argparse.ArgumentParser, suppress: bool = False) -> None:
    def default(value):
        return argparse.SUPPRESS if suppress else value

    parser.add_argument("--base-url", default=default(DEFAULT_BASE_URL))
    parser.add_argument("--model", default=default(DEFAULT_MODEL))
    parser.add_argument("--model-dir", default=default(DEFAULT_MODEL_DIR))
    parser.add_argument("--api-key", default=default(os.environ.get("OPENAI_API_KEY")))
    parser.add_argument("--timeout", type=float, default=default(600.0))
    parser.add_argument(
        "--reasoning-effort",
        default=default(DEFAULT_REASONING_EFFORT),
        help="Value placed in chat_template_kwargs.reasoning_effort (default: off)",
    )
    parser.add_argument(
        "--json-out",
        default=default(None),
        help="Write JSON summary to this path",
    )
    parser.add_argument(
        "--max-input-len",
        type=int,
        default=default(DEFAULT_MAX_INPUT_LEN),
        help=f"Hard sanity limit for prompt input length in tokens (default: {DEFAULT_MAX_INPUT_LEN})",
    )
    parser.add_argument(
        "--alignment-tolerance",
        type=int,
        default=default(1),
        help="Allowed |observed-target| prompt token alignment error (0 or 1; default: 1)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qwen4-35B-A3B inference acceptance and benchmark suite (long-context)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_args(parser, suppress=False)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline end-to-end self-test against a local mock OpenAI SSE server",
    )
    parser.add_argument(
        "--min-decode-tps",
        type=float,
        default=DEFAULT_MIN_DECODE_TPS,
        help="Hard throughput gate in tok/s (default: 1200)",
    )
    parser.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=1.0,
        help="Seconds between mthreads-gmi samples during throughput test",
    )
    parser.add_argument(
        "--no-gpu-sampling",
        action="store_true",
        help="Disable mthreads-gmi background sampling",
    )

    subparsers = parser.add_subparsers(dest="command")

    smoke = subparsers.add_parser("smoke", help="Functional and determinism gate")
    add_common_args(smoke, suppress=True)

    def add_ttft_args(p, default_sizes: str, default_seed: str) -> None:
        add_common_args(p, suppress=True)
        p.add_argument(
            "--sizes",
            default=default_sizes,
            help="Comma-separated prompt token sizes (supports 1k/32k/64k; "
            f"default: {default_sizes})",
        )
        p.add_argument("--rounds-1k", type=int, default=5)
        p.add_argument("--rounds-32k", type=int, default=3)
        p.add_argument("--rounds-64k", type=int, default=3)
        p.add_argument(
            "--rounds",
            type=int,
            default=None,
            help="Optional generic round count overriding per-size --rounds-*",
        )
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--max-tokens", type=int, default=16)
        p.add_argument(
            "--concurrency",
            type=int,
            default=1,
            help="Concurrent TTFT requests per round (e.g. 1 or 64; default: 1)",
        )
        p.add_argument("--prompt-seed", default=default_seed)

    ttft = subparsers.add_parser(
        "ttft",
        help="Exact-token prompt TTFT (legacy default 1K/32K; pass --sizes to include 64K)",
    )
    add_ttft_args(ttft, DEFAULT_TTFT_LEGACY_SIZES, "eval-qwen4-ttft")

    ttft_long = subparsers.add_parser(
        "ttft-long",
        help="Long-context TTFT at 1K/32K/64K with configurable concurrency & rounds",
    )
    add_ttft_args(ttft_long, DEFAULT_TTFT_LONG_SIZES, "eval-qwen4-ttft-long")

    thr = subparsers.add_parser(
        "throughput", help="Legacy 64-concurrency decode throughput benchmark"
    )
    add_common_args(thr, suppress=True)
    thr.add_argument("--concurrency", type=int, default=64)
    thr.add_argument("--max-tokens", type=int, default=512)
    thr.add_argument("--input-min", type=int, default=256)
    thr.add_argument("--input-max", type=int, default=512)
    thr.add_argument(
        "--ignore-eos",
        dest="ignore_eos",
        action="store_true",
        default=True,
        help="Send ignore_eos=True so all streams emit max_tokens (default)",
    )
    thr.add_argument(
        "--no-ignore-eos",
        dest="ignore_eos",
        action="store_false",
        help="Do not send ignore_eos=True (streams may stop early)",
    )
    thr.add_argument(
        "--min-decode-tps",
        type=float,
        default=DEFAULT_MIN_DECODE_TPS,
        help="Hard throughput gate in tok/s (default: 1200)",
    )
    thr.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=1.0,
        help="Seconds between mthreads-gmi samples",
    )
    thr.add_argument(
        "--no-gpu-sampling",
        action="store_true",
        help="Disable mthreads-gmi background sampling",
    )

    thr_long = subparsers.add_parser(
        "throughput-long",
        help="64-concurrency long-context throughput at 1K and 64K input, 1024..2000 output",
    )
    add_common_args(thr_long, suppress=True)
    thr_long.add_argument("--concurrency", type=int, default=64)
    thr_long.add_argument(
        "--max-tokens",
        type=int,
        default=MIN_LONG_OUTPUT_TOKENS,
        help="Per-request max_tokens; must satisfy 1024 <= max_tokens <= 2000 "
        f"(default: {MIN_LONG_OUTPUT_TOKENS})",
    )
    thr_long.add_argument(
        "--scenarios",
        default=DEFAULT_LONG_SCENARIOS,
        help=f"Comma-separated input token targets, supports 1k/64k (default: {DEFAULT_LONG_SCENARIOS})",
    )
    thr_long.add_argument(
        "--min-decode-tps",
        type=float,
        default=DEFAULT_MIN_DECODE_TPS,
        help="Hard steady-window decode gate in tok/s (default: 1200)",
    )
    thr_long.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=1.0,
        help="Seconds between mthreads-gmi samples",
    )
    thr_long.add_argument(
        "--no-gpu-sampling",
        action="store_true",
        help="Disable mthreads-gmi background sampling",
    )
    thr_long.add_argument("--prompt-seed", default=DEFAULT_LONG_THROUGHPUT_SEED)

    return parser


def _maybe_write_summary(args, command: str, result: Any, config: dict[str, Any]) -> None:
    json_path = getattr(args, "json_out", None)
    if json_path is None and command in ("ttft-long", "throughput-long"):
        json_path = os.path.join(_SCRIPT_DIR, "logs", f"{command}_summary.json")
    if json_path:
        write_json_summary(
            json_path,
            {
                "command": command,
                "timestamp": time.time(),
                "config": config,
                "result": result,
            },
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return asyncio.run(run_self_test(args))

    if not args.command:
        parser.print_help()
        return 2

    if args.command == "smoke":
        report = asyncio.run(
            run_smoke(
                base_url=args.base_url,
                model=args.model,
                timeout_s=args.timeout,
                api_key=args.api_key,
                reasoning_effort=args.reasoning_effort,
            )
        )
        print("\n" + "=" * 78)
        print(f"SMOKE RESULT: {'PASS' if report['passed'] else 'FAIL'}")
        print("=" * 78)
        _maybe_write_summary(
            args,
            "smoke",
            report,
            {
                "base_url": args.base_url,
                "model": args.model,
                "model_dir": args.model_dir,
                "timeout": args.timeout,
                "reasoning_effort": args.reasoning_effort,
            },
        )
        return 0 if report["passed"] else 1

    if args.command in ("ttft", "ttft-long"):
        sizes = parse_size_list(args.sizes)
        config = {
            "base_url": args.base_url,
            "model": args.model,
            "model_dir": args.model_dir,
            "timeout": args.timeout,
            "reasoning_effort": args.reasoning_effort,
            "sizes": sizes,
            "rounds_1k": args.rounds_1k,
            "rounds_32k": args.rounds_32k,
            "rounds_64k": args.rounds_64k,
            "rounds_override": args.rounds,
            "warmup": args.warmup,
            "max_tokens": args.max_tokens,
            "concurrency": args.concurrency,
            "alignment_tolerance": args.alignment_tolerance,
            "max_input_len": args.max_input_len,
            "prompt_seed": args.prompt_seed,
        }
        try:
            result = asyncio.run(
                run_ttft(
                    base_url=args.base_url,
                    model=args.model,
                    timeout_s=args.timeout,
                    api_key=args.api_key,
                    rounds_1k=args.rounds_1k,
                    rounds_32k=args.rounds_32k,
                    rounds_64k=args.rounds_64k,
                    warmup=args.warmup,
                    max_tokens=args.max_tokens,
                    model_dir=args.model_dir,
                    reasoning_effort=args.reasoning_effort,
                    sizes=sizes,
                    concurrency=args.concurrency,
                    alignment_tolerance=args.alignment_tolerance,
                    max_input_len=args.max_input_len,
                    rounds_override=args.rounds,
                    prompt_seed=args.prompt_seed,
                )
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print("\n" + "=" * 78)
        print(
            f"{args.command.upper()} RESULT: "
            f"{'PASS' if result.get('passed') else 'FAIL'}"
        )
        print("=" * 78)
        _maybe_write_summary(args, args.command, result, config)
        return 0 if result.get("passed") else 1

    if args.command == "throughput":
        try:
            result = asyncio.run(
                run_throughput(
                    base_url=args.base_url,
                    model=args.model,
                    timeout_s=args.timeout,
                    api_key=args.api_key,
                    concurrency=args.concurrency,
                    max_tokens=args.max_tokens,
                    input_min=args.input_min,
                    input_max=args.input_max,
                    ignore_eos=args.ignore_eos,
                    min_decode_tps=args.min_decode_tps,
                    model_dir=args.model_dir,
                    reasoning_effort=args.reasoning_effort,
                    gpu_sample_interval=args.gpu_sample_interval,
                    enable_gpu_sampling=not args.no_gpu_sampling,
                )
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print("\n" + "=" * 78)
        print(f"THROUGHPUT RESULT: {'PASS' if result.get('passed') else 'FAIL'}")
        print("=" * 78)
        _maybe_write_summary(
            args,
            "throughput",
            result,
            {
                "base_url": args.base_url,
                "model": args.model,
                "model_dir": args.model_dir,
                "timeout": args.timeout,
                "reasoning_effort": args.reasoning_effort,
                "concurrency": args.concurrency,
                "max_tokens": args.max_tokens,
                "input_min": args.input_min,
                "input_max": args.input_max,
                "ignore_eos": args.ignore_eos,
                "min_decode_tps": args.min_decode_tps,
            },
        )
        return 0 if result.get("passed") else 1

    if args.command == "throughput-long":
        scenarios = parse_size_list(args.scenarios)
        config = {
            "base_url": args.base_url,
            "model": args.model,
            "model_dir": args.model_dir,
            "timeout": args.timeout,
            "reasoning_effort": args.reasoning_effort,
            "scenarios": scenarios,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "min_decode_tps": args.min_decode_tps,
            "max_input_len": args.max_input_len,
            "alignment_tolerance": args.alignment_tolerance,
            "ignore_eos": True,
            "prompt_seed": args.prompt_seed,
            "gpu_sample_interval": args.gpu_sample_interval,
            "enable_gpu_sampling": not args.no_gpu_sampling,
        }
        try:
            result = asyncio.run(
                run_throughput_long(
                    base_url=args.base_url,
                    model=args.model,
                    timeout_s=args.timeout,
                    api_key=args.api_key,
                    scenarios=scenarios,
                    concurrency=args.concurrency,
                    max_tokens=args.max_tokens,
                    min_decode_tps=args.min_decode_tps,
                    max_input_len=args.max_input_len,
                    alignment_tolerance=args.alignment_tolerance,
                    ignore_eos=True,
                    model_dir=args.model_dir,
                    reasoning_effort=args.reasoning_effort,
                    gpu_sample_interval=args.gpu_sample_interval,
                    enable_gpu_sampling=not args.no_gpu_sampling,
                    prompt_seed=args.prompt_seed,
                )
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        _maybe_write_summary(args, "throughput-long", result, config)
        # run_throughput_long already prints its final result banner.
        return 0 if result.get("passed") else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
