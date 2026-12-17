#!/usr/bin/env python3
"""
Multimodal, Long-Context Prefill, Warm Prefix-Hit, and High-Concurrency Decode Benchmark
for Swift-Qwen4-35B-A3B-Abliterated on NVIDIA DGX Spark (GB10) + ALDRISE Engine V8.2.

Zero third-party dependencies (Python 3.9+ stdlib only).
"""

import argparse
import base64
import concurrent.futures
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Dict, List, Tuple


def make_png_base64(width: int, height: int, rgb: Tuple[int, int, int], accent: Tuple[int, int, int]) -> str:
    """Generate a valid RGB PNG with a centered colored rectangle using pure stdlib."""
    r, g, b = rgb
    ar, ag, ab = accent
    x0, x1 = width // 4, (3 * width) // 4
    y0, y1 = height // 4, (3 * height) // 4

    rows = bytearray()
    bg_row = bytes([0]) + bytes([r, g, b]) * width
    mid_row = (
        bytes([0])
        + bytes([r, g, b]) * x0
        + bytes([ar, ag, ab]) * (x1 - x0)
        + bytes([r, g, b]) * (width - x1)
    )
    for y in range(height):
        rows.extend(mid_row if y0 <= y < y1 else bg_row)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def post_json(url: str, payload: Dict[str, Any], timeout: float = 300.0) -> Tuple[Dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.perf_counter() - t0
    return json.loads(raw), dt


def post_sse_ttft(url: str, payload: Dict[str, Any], timeout: float = 300.0) -> Tuple[float, float, Dict[str, Any]]:
    """Measure TTFT and total latency via SSE streaming."""
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    usage: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            try:
                obj = json.loads(chunk_str)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and ttft is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return (ttft if ttft is not None else total), total, usage


def make_prompt_of_tokens(approx_tokens: int, salt: str) -> str:
    """Create a deterministic, low-repetition technical log prompt of ~approx_tokens."""
    lines = [f"[SESSION={salt}] Distributed telemetry verification log:"]
    # Roughly ~16 tokens per line
    n_lines = max(1, (approx_tokens - 32) // 16)
    for i in range(n_lines):
        lines.append(
            f"node-{i % 64:02d} rack-{(i // 64) % 16:02d} seq={i:06d} "
            f"lat_us={(i * 37 + 13) % 997:03d} bw_gbs={(i * 11 + 5) % 273:03d} ok"
        )
    lines.append("Reply with the single word OK.")
    return "\n".join(lines)


def bench_vision(endpoint: str, model: str) -> None:
    print("\n=== 1. Multimodal Vision Benchmark (512x384 RGB PNG) ===")
    palette = [
        ("red", (220, 30, 30), (255, 255, 255)),
        ("blue", (30, 70, 220), (255, 255, 255)),
        ("green", (30, 180, 50), (255, 255, 255)),
        ("yellow", (240, 210, 20), (20, 20, 20)),
        ("purple", (140, 40, 190), (255, 255, 255)),
        ("orange", (240, 120, 20), (255, 255, 255)),
        ("cyan", (20, 200, 210), (20, 20, 20)),
        ("magenta", (220, 30, 160), (255, 255, 255)),
    ]
    images = [(name, make_png_base64(512, 384, bg, fg)) for name, bg, fg in palette]

    def run_one(name: str, b64: str) -> Tuple[str, float, str, bool]:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": "What is the dominant outer background color of this image? Answer in 1-3 words."},
                    ],
                }
            ],
        }
        res, dt = post_json(endpoint, payload)
        text = (res["choices"][0]["message"].get("content") or "").strip()
        hit = name in text.lower()
        return name, dt, text, hit

    # Single request (warm up + timed)
    name, dt, text, hit = run_one(*images[0])
    print(f"  1x Vision ({name}): {dt:.2f}s | match={hit} | reply={text!r}")

    # 8-way concurrent distinct images
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, name, b64) for name, b64 in images]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    passed = sum(1 for _, _, _, h in results if h)
    print(f"  8x Concurrent Distinct Images: wall={wall:.2f}s | accurate={passed}/8")
    for name, dt, text, hit in results:
        print(f"    - {name:8s}: {dt:.2f}s | match={hit} | {text!r}")


def bench_prefill(endpoint: str, model: str, lengths: List[int]) -> None:
    print("\n=== 2. Cold Prefill & Warm Prefix-Cache Hit Benchmark ===")
    last_prompt = None
    for target_len in lengths:
        salt = f"cold-{target_len}-{int(time.time() * 1000)}"
        prompt = make_prompt_of_tokens(target_len, salt)
        last_prompt = prompt
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }
        ttft, total, usage = post_sse_ttft(endpoint, payload, timeout=300.0)
        ptok = usage.get("prompt_tokens", target_len)
        pf_tps = ptok / max(ttft, 1e-6)
        print(f"  Cold {target_len:>6d} (~{ptok:>7d} tok): TTFT={ttft:6.2f}s | Prefill={pf_tps:9.1f} tok/s")

    if last_prompt is not None:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": last_prompt + "\nConfirm OK."}],
        }
        ttft, total, usage = post_sse_ttft(endpoint, payload, timeout=120.0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        ptok = usage.get("prompt_tokens", 0)
        print(f"  Warm Prefix Hit ({ptok} tok, cached={cached}): TTFT={ttft * 1000.0:.1f} ms")


def bench_concurrent_decode(endpoint: str, model: str, concurrencies: List[int]) -> None:
    print("\n=== 3. Concurrent Code Decode Benchmark (max_tokens=256, temp=0.6) ===")
    topics = [
        "lock-free ring buffer in C++20",
        "async HTTP/1.1 connection pool in Python",
        "B+ tree page split implementation in Rust",
        "SIMD-friendly radix sort in C",
        "Raft leader election state machine in Go",
        "consistent hashing ring with virtual nodes in TypeScript",
        "zero-copy JSON tokenizer in C++",
        "LRU-K cache eviction manager in Python",
    ]

    for c in concurrencies:
        def run_req(idx: int) -> Tuple[int, float]:
            topic = topics[idx % len(topics)]
            payload = {
                "model": model,
                "temperature": 0.6,
                "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": f"[req-{idx}] Write a clean, well-structured implementation of a {topic}.",
                    }
                ],
            }
            res, dt = post_json(endpoint, payload, timeout=180.0)
            ctok = (res.get("usage") or {}).get("completion_tokens", 0)
            return ctok, dt

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            out = list(ex.map(run_req, range(c)))
        wall = time.perf_counter() - t0
        total_tok = sum(t for t, _ in out)
        agg_tps = total_tok / max(wall, 1e-6)
        avg_req_tps = sum(t / max(d, 1e-6) for t, d in out) / len(out)
        print(
            f"  {c:>2d}-way Decode: total={total_tok:>5d} tok in {wall:5.2f}s | "
            f"agg={agg_tps:6.1f} tok/s | per-req={avg_req_tps:5.1f} tok/s"
        )


def bench_mixed_8k_128(endpoint: str, model: str, concurrency: int = 8) -> None:
    print(f"\n=== 4. Mixed Workload ({concurrency}-way 8K Prefill + 128 Decode) ===")
    salt_base = int(time.time() * 1000)

    def run_one(idx: int) -> Tuple[int, int, float]:
        prompt = make_prompt_of_tokens(8192, f"mix-{salt_base}-{idx}")
        prompt = prompt.replace(
            "Reply with the single word OK.",
            "Summarize the latency and bandwidth pattern above in one concise paragraph.",
        )
        payload = {
            "model": model,
            "temperature": 0.6,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }
        res, dt = post_json(endpoint, payload, timeout=180.0)
        u = res.get("usage") or {}
        return u.get("prompt_tokens", 0), u.get("completion_tokens", 0), dt

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        out = list(ex.map(run_one, range(concurrency)))
    wall = time.perf_counter() - t0
    tot_p = sum(x[0] for x in out)
    tot_c = sum(x[1] for x in out)
    print(
        f"  {concurrency}-way 8K+128: wall={wall:.2f}s | prompt={tot_p} tok "
        f"(eff {tot_p / wall:.1f} tok/s) | gen={tot_c} tok (eff {tot_c / wall:.1f} tok/s)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="DGX Spark ALDRISE V8.2 Multimodal & Throughput Benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8100", help="Server base URL")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="Model name")
    parser.add_argument("--skip-vision", action="store_true", help="Skip multimodal vision tests")
    parser.add_argument("--skip-128k", action="store_true", help="Skip 128K prefill test")
    args = parser.parse_args()

    endpoint = args.url.rstrip("/") + "/v1/chat/completions"
    print(f"Target: {endpoint} | Model: {args.model}")

    if not args.skip_vision:
        bench_vision(endpoint, args.model)

    lengths = [8192, 32768, 65536] if args.skip_128k else [8192, 32768, 65536, 131072]
    bench_prefill(endpoint, args.model, lengths)
    bench_concurrent_decode(endpoint, args.model, [8, 16, 24])
    bench_mixed_8k_128(endpoint, args.model, concurrency=8)
    return 0


if __name__ == "__main__":
    sys.exit(main())
