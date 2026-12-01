#!/usr/bin/env python3
"""Closed-loop streaming load test for an OpenAI-compatible vLLM server.

For each concurrency level, keeps `concurrency` requests in flight until
`max(min_requests, concurrency * requests_per_user)` requests have finished.
Also reads the server's /metrics endpoint before, during (sampled), and after
each level. Writes one summary row per level to results/<label>.csv.
"""

import argparse
import asyncio
import contextlib
import csv
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import numpy as np

WORDS = (
    "system model token batch cache memory latency throughput server GPU "
    "request queue kernel attention decode prefill tensor quantization weight "
    "user prompt answer context stream network compute bandwidth schedule"
).split()


@dataclass
class RequestResult:
    ok: bool
    ttft: float = 0.0
    itl: list = field(default_factory=list)
    output_tokens: int = 0
    latency: float = 0.0
    error: str = ""


def make_prompts(count, seed, input_words, shared_prefix_words):
    rng = random.Random(seed)
    prefix = " ".join(rng.choice(WORDS) for _ in range(shared_prefix_words))
    prompts = []
    for _ in range(count):
        body = " ".join(rng.choice(WORDS) for _ in range(input_words))
        prompts.append(f"{prefix} {body}\nSummarize the text above in one paragraph.".strip())
    return prompts


async def send_request(session, url, model, prompt, max_tokens, sem):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        start = time.perf_counter()
        try:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    return RequestResult(ok=False, error=f"HTTP {resp.status}: {body[:200]}")
                first = last = None
                gaps = []
                usage_tokens = 0
                async for raw in resp.content:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    now = time.perf_counter()
                    if chunk.get("usage"):
                        usage_tokens = chunk["usage"]["completion_tokens"]
                    choices = chunk.get("choices") or []
                    if choices and choices[0].get("text"):
                        if first is None:
                            first = now
                        else:
                            gaps.append(now - last)
                        last = now
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return RequestResult(ok=False, error=repr(exc))
        end = time.perf_counter()

    if first is None:
        return RequestResult(ok=False, error="no tokens received")
    return RequestResult(
        ok=True,
        ttft=first - start,
        itl=gaps,
        output_tokens=usage_tokens,
        latency=end - start,
    )


async def run_level(url, model, prompts, max_tokens, concurrency):
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=900)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        start = time.perf_counter()
        results = await asyncio.gather(
            *(send_request(session, url, model, p, max_tokens, sem) for p in prompts)
        )
        wall = time.perf_counter() - start
    return results, wall


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


METRIC_LINE = re.compile(r"^(vllm:[A-Za-z_:]+?)(?:\{[^}]*\})?\s+(\S+)$", re.MULTILINE)


async def scrape_metrics(session, base_url):
    """Returns vLLM metrics summed across label sets, keyed by name without `_total`."""
    async with session.get(f"{base_url}/metrics") as resp:
        text = await resp.text()
    totals = {}
    for name, value in METRIC_LINE.findall(text):
        try:
            number = float(value)
        except ValueError:
            continue
        name = name.removesuffix("_total")
        totals[name] = totals.get(name, 0.0) + number
    return totals


async def sample_metrics(session, base_url, samples, interval):
    while True:
        with contextlib.suppress(aiohttp.ClientError):
            samples.append(await scrape_metrics(session, base_url))
        await asyncio.sleep(interval)


def server_summary(before, after, samples):
    def series(key):
        return [s[key] for s in samples if key in s]

    def delta(key):
        return after.get(key, 0.0) - before.get(key, 0.0)

    kv = series("vllm:kv_cache_usage_perc")
    running = series("vllm:num_requests_running")
    waiting = series("vllm:num_requests_waiting")
    queries = delta("vllm:prefix_cache_queries")
    return {
        "kv_cache_peak_pct": round(100 * max(kv), 1) if kv else float("nan"),
        "requests_running_mean": round(float(np.mean(running)), 2) if running else float("nan"),
        "requests_waiting_peak": round(max(waiting), 1) if waiting else float("nan"),
        "preemptions": int(delta("vllm:num_preemptions")),
        "prefix_hit_rate_pct": round(100 * delta("vllm:prefix_cache_hits") / queries, 1)
        if queries > 0
        else float("nan"),
    }


def summarize(label, concurrency, results, wall, slo_ttft, slo_itl):
    ok = [r for r in results if r.ok]
    ttfts = [r.ttft for r in ok]
    itls = [g for r in ok for g in r.itl]
    tokens = sum(r.output_tokens for r in ok)
    # A request meets the SLO if its TTFT and its mean inter-token gap are within bounds.
    good = [
        r for r in ok
        if r.ttft <= slo_ttft and (not r.itl or np.mean(r.itl) <= slo_itl)
    ]
    return {
        "label": label,
        "concurrency": concurrency,
        "requests": len(results),
        "failed": len(results) - len(ok),
        "wall_s": round(wall, 3),
        "throughput_tok_s": round(tokens / wall, 2),
        "request_rps": round(len(ok) / wall, 3),
        "goodput_rps": round(len(good) / wall, 3),
        "slo_attainment_pct": round(100 * len(good) / len(results), 1),
        "ttft_p50_s": round(pct(ttfts, 50), 4),
        "ttft_p95_s": round(pct(ttfts, 95), 4),
        "itl_p50_ms": round(1000 * pct(itls, 50), 2),
        "itl_p95_ms": round(1000 * pct(itls, 95), 2),
        "latency_p50_s": round(pct([r.latency for r in ok], 50), 3),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


async def main_async(args):
    concurrencies = [int(c) for c in args.concurrency.split(",")]
    url = f"{args.base_url}/v1/completions"
    counts = {c: max(args.min_requests, c * args.requests_per_user) for c in concurrencies}
    # Every request gets its own prompt (same seed in every repeat), so the only
    # prompt overlap is the shared prefix. Otherwise vLLM's prefix cache would also
    # speed up Part A.
    prompts = make_prompts(
        args.warmup + sum(counts.values()), args.seed, args.input_words, args.shared_prefix_words
    )

    if args.warmup:
        await run_level(url, args.model, prompts[: args.warmup], args.max_tokens, 1)

    rows = []
    cursor = args.warmup
    async with aiohttp.ClientSession() as metrics_session:
        for c in concurrencies:
            n = counts[c]
            level_prompts = prompts[cursor : cursor + n]
            cursor += n
            before = await scrape_metrics(metrics_session, args.base_url)
            samples = []
            sampler = asyncio.create_task(
                sample_metrics(metrics_session, args.base_url, samples, args.metrics_interval)
            )
            results, wall = await run_level(url, args.model, level_prompts, args.max_tokens, c)
            sampler.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sampler
            after = await scrape_metrics(metrics_session, args.base_url)
            row = summarize(args.label, c, results, wall, args.slo_ttft, args.slo_itl)
            row.update(server_summary(before, after, samples))
            rows.append(row)
            print(json.dumps(row))

    out = Path(args.out) if args.out else Path("results") / f"{args.label}.csv"
    write_csv(out, rows)
    print(f"Wrote {out}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct-AWQ")
    parser.add_argument("--label", required=True, help="Name of this configuration, e.g. awq-int4")
    parser.add_argument("--concurrency", default="1,2,4,8,16,32,64", help="Comma-separated user counts")
    parser.add_argument("--requests-per-user", type=int, default=8)
    parser.add_argument("--min-requests", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--input-words", type=int, default=128)
    parser.add_argument(
        "--shared-prefix-words",
        type=int,
        default=0,
        help="Words shared by every prompt (use >0 to exercise prefix caching)",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--metrics-interval", type=float, default=0.5, help="Seconds between /metrics samples during a level"
    )
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds")
    parser.add_argument("--slo-itl", type=float, default=0.1, help="Mean inter-token latency SLO in seconds")
    parser.add_argument("--out", default=None, help="CSV path (default results/<label>.csv)")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
