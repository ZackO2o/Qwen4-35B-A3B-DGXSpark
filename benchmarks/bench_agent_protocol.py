#!/usr/bin/env python3
"""
18-Case Downstream Agent, Hermes, OpenAI Tool-Calling, Anthropic /v1/messages,
and Multimodal Vision+Tool Protocol Compliance Suite.

Zero third-party dependencies (Python 3.9+ stdlib only).
"""

import argparse
import base64
import concurrent.futures
import json
import struct
import sys
import time
import urllib.request
import zlib
from typing import Any, Dict, List, Tuple


TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python snippet and return stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code"},
                    "note": {"type": "string", "description": "Short explanation"},
                },
                "required": ["code"],
            },
        },
    },
]

TOOLS_ANTHROPIC = [
    {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]


def make_tiny_red_png_b64() -> str:
    w, h = 64, 64
    rows = b"".join(b"\x00" + bytes([230, 25, 25]) * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def post_json(url: str, payload: Dict[str, Any], extra_headers: Dict[str, str] = None, timeout: float = 120.0) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_openai_sse(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tc_map: Dict[int, Dict[str, Any]] = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            chunk = json.loads(s)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tc_map.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map)],
        "finish_reason": finish_reason,
    }


def post_anthropic_sse(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "anthropic-version": "2023-06-01",
            "x-api-key": "test-key",
        },
        method="POST",
    )
    events: List[Tuple[str, Dict[str, Any]]] = []
    cur_event = ""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                events.append((cur_event, json.loads(line[5:].strip())))
    return {"events": events}


def run_suite(base_url: str, model: str, skip_vision: bool = False) -> int:
    oai = base_url.rstrip("/") + "/v1/chat/completions"
    ant = base_url.rstrip("/") + "/v1/messages"
    ant_headers = {"anthropic-version": "2023-06-01", "x-api-key": "test-key"}

    results: List[Tuple[str, bool, str]] = []

    def check(name: str, fn) -> None:
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        dt = time.perf_counter() - t0
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:34s} ({dt:4.2f}s) | {detail}")

    # 1. Basic OpenAI tool call
    def t01():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "tools": TOOLS_OPENAI,
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo in celsius."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and tcs[0]["function"]["name"] == "get_weather" and "tokyo" in str(args).lower()), f"tcs={len(tcs)} args={args}"

    # 2. Streaming SSE thinking + tool call
    def t02():
        r = post_openai_sse(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "Check the weather in Berlin using get_weather."}],
        })
        tcs = r["tool_calls"]
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and tcs[0]["function"]["name"] == "get_weather" and "berlin" in str(args).lower()), f"reason_len={len(r['reasoning'])} args={args}"

    # 3. Multi-turn tool_result roundtrip
    def t03():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "user", "content": "What is the weather in Osaka?"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_osaka_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Osaka","unit":"celsius"}'}}
                ]},
                {"role": "tool", "tool_call_id": "call_osaka_1", "name": "get_weather", "content": '{"temp_c": 23, "condition": "sunny"}'},
            ],
        })
        txt = r["choices"][0]["message"].get("content") or ""
        return ("23" in txt and "sunny" in txt.lower()), f"reply={txt[:80]!r}"

    # 4. Parallel tool calls (non-streaming)
    def t04():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Call get_weather for Paris and London in parallel right now."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        parsed = [json.loads(tc["function"]["arguments"]) for tc in tcs]
        return len(tcs) >= 2, f"count={len(tcs)} parsed={parsed}"

    # 5. Parallel tool calls (streaming SSE)
    def t05():
        r = post_openai_sse(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Call get_weather for Seoul and Taipei simultaneously."}],
        })
        tcs = r["tool_calls"]
        parsed = [json.loads(tc["function"]["arguments"]) for tc in tcs]
        return len(tcs) >= 2, f"sse_count={len(tcs)} parsed={parsed}"

    # 6. tool_choice="none"
    def t06():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "tools": TOOLS_OPENAI,
            "tool_choice": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Call get_weather for Rome."}],
        })
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        return len(tcs) == 0 and bool(msg.get("content")), f"tcs={len(tcs)} content_len={len(msg.get('content') or '')}"

    # 7. Named tool_choice
    def t07():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192,
            "tools": TOOLS_OPENAI,
            "tool_choice": {"type": "function", "function": {"name": "run_python"}},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Compute 2**16."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        ok = bool(tcs and tcs[0]["function"]["name"] == "run_python")
        if ok:
            json.loads(tcs[0]["function"]["arguments"])
        return ok, f"fn={tcs[0]['function']['name'] if tcs else None}"

    # 8. tool_choice="required"
    def t08():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "tools": TOOLS_OPENAI,
            "tool_choice": "required",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Check weather in Madrid."}],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        return len(tcs) >= 1, f"tcs={len(tcs)}"

    # 9. Hermes-style array content in system & tool roles
    def t09():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "You are a concise Hermes agent."}]},
                {"role": "user", "content": "Report the weather in Zurich."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_zrh", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Zurich"}'}}
                ]},
                {"role": "tool", "tool_call_id": "call_zrh", "content": [{"type": "text", "text": "11C overcast"}]},
            ],
        })
        txt = r["choices"][0]["message"].get("content") or ""
        return "11" in txt, f"reply={txt[:80]!r}"

    # 10. Multiline Python + HTML + Chinese in SSE tool args
    def t10():
        r = post_openai_sse(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{
                "role": "user",
                "content": (
                    "Call run_python with multi-line code that defines a variable html='<div>你好</div>\\n<p>OK</p>' "
                    "and prints it, and set note to '多行测试'."
                ),
            }],
        })
        tcs = r["tool_calls"]
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        code = args.get("code", "")
        return bool(tcs and "<div>" in code and "你好" in code), f"args_keys={list(args.keys())} code_len={len(code)}"

    # 11. response_format json_object
    def t11():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": 'Return JSON with keys "status" ("ok") and "count" (3).'}],
        })
        obj = json.loads(r["choices"][0]["message"]["content"])
        return obj.get("status") == "ok" and obj.get("count") == 3, f"obj={obj}"

    # 12. response_format json_schema
    def t12():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "server_status",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "healthy": {"type": "boolean"},
                            "slots": {"type": "integer"},
                        },
                        "required": ["healthy", "slots"],
                        "additionalProperties": False,
                    },
                },
            },
            "messages": [{"role": "user", "content": "Report healthy=true and slots=24 as JSON."}],
        })
        obj = json.loads(r["choices"][0]["message"]["content"])
        return obj == {"healthy": True, "slots": 24}, f"obj={obj}"

    # 13. Thinking separation (reasoning_content vs content)
    def t13():
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number."}],
        })
        msg = r["choices"][0]["message"]
        txt = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        return ("391" in txt) and ("<think>" not in txt) and (len(rc) > 0), f"rc_len={len(rc)} content={txt[:40]!r}"

    # 14. Anthropic /v1/messages non-streaming tool_use
    def t14():
        r = post_json(ant, {
            "model": model, "max_tokens": 192, "temperature": 0.0,
            "tools": TOOLS_ANTHROPIC,
            "messages": [{"role": "user", "content": "Use get_weather for Sydney."}],
        }, extra_headers=ant_headers)
        blocks = r.get("content") or []
        tu = [b for b in blocks if b.get("type") == "tool_use"]
        return bool(tu and tu[0]["name"] == "get_weather" and "sydney" in str(tu[0].get("input")).lower()), f"blocks={[b.get('type') for b in blocks]}"

    # 15. Anthropic /v1/messages SSE streaming
    def t15():
        r = post_anthropic_sse(ant, {
            "model": model, "max_tokens": 192, "temperature": 0.0,
            "tools": TOOLS_ANTHROPIC,
            "messages": [{"role": "user", "content": "Call get_weather for Toronto."}],
        })
        ev_names = [e for e, _ in r["events"]]
        ok = "message_start" in ev_names and "content_block_start" in ev_names and "message_stop" in ev_names
        return ok, f"events={len(ev_names)}"

    # 16. Anthropic tool_result roundtrip + tool_choice=none
    def t16():
        r1 = post_json(ant, {
            "model": model, "max_tokens": 128, "temperature": 0.0,
            "tools": TOOLS_ANTHROPIC,
            "messages": [
                {"role": "user", "content": "Weather in Singapore?"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_sg", "name": "get_weather", "input": {"city": "Singapore"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_sg", "content": "31C humid"}]},
            ],
        }, extra_headers=ant_headers)
        txt = "".join(b.get("text", "") for b in (r1.get("content") or []) if b.get("type") == "text")
        r2 = post_json(ant, {
            "model": model, "max_tokens": 96, "temperature": 0.0,
            "tools": TOOLS_ANTHROPIC,
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "Call get_weather for Vienna."}],
        }, extra_headers=ant_headers)
        tu2 = [b for b in (r2.get("content") or []) if b.get("type") == "tool_use"]
        return ("31" in txt) and (len(tu2) == 0), f"rt_ok={'31' in txt} none_tu={len(tu2)}"

    # 17. Multimodal Vision + OpenAI Tool Call
    def t17():
        if skip_vision:
            return True, "skipped (--skip-vision)"
        b64 = make_tiny_red_png_b64()
        r = post_json(oai, {
            "model": model, "temperature": 0.0, "max_tokens": 192,
            "tools": TOOLS_OPENAI,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "If the image is red, call get_weather for Kyoto; if blue, call get_weather for Oslo."},
                ],
            }],
        })
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
        return bool(tcs and "kyoto" in str(args).lower()), f"args={args}"

    # 18. 8-way concurrent SSE Agent tool-calling stress test
    def t18():
        cities = ["Tokyo", "Berlin", "Cairo", "Lima", "Seoul", "Dublin", "Prague", "Austin"]

        def run_one(city: str) -> bool:
            r = post_openai_sse(oai, {
                "model": model, "temperature": 0.0, "max_tokens": 256,
                "tools": TOOLS_OPENAI,
                "chat_template_kwargs": {"enable_thinking": True},
                "messages": [{"role": "user", "content": f"Use get_weather to check {city}."}],
            })
            if not r["tool_calls"]:
                return False
            args = json.loads(r["tool_calls"][0]["function"]["arguments"])
            return city.lower() in str(args).lower()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            oks = list(ex.map(run_one, cities))
        return all(oks), f"valid={sum(oks)}/8"

    tests = [
        ("01_oai_tool_call", t01),
        ("02_oai_sse_think_tool", t02),
        ("03_oai_tool_roundtrip", t03),
        ("04_oai_parallel_tools", t04),
        ("05_oai_sse_parallel_tools", t05),
        ("06_oai_tool_choice_none", t06),
        ("07_oai_tool_choice_named", t07),
        ("08_oai_tool_choice_required", t08),
        ("09_hermes_array_roles", t09),
        ("10_sse_multiline_html_zh_args", t10),
        ("11_oai_json_object", t11),
        ("12_oai_json_schema", t12),
        ("13_reasoning_separation", t13),
        ("14_anthropic_tool_use", t14),
        ("15_anthropic_sse_stream", t15),
        ("16_anthropic_rt_and_none", t16),
        ("17_vision_plus_tool_call", t17),
        ("18_8way_sse_agent_stress", t18),
    ]

    print(f"=== Agent / Hermes / Anthropic 18-Case Protocol Suite ===")
    print(f"Target: {base_url} | Model: {model}\n")
    for name, fn in tests:
        check(name, fn)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSummary: {passed}/{len(results)} PASS")
    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="18-Case Agent / Hermes / Anthropic Protocol Verification Suite")
    parser.add_argument("--url", default="http://127.0.0.1:8100", help="Server base URL")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="Model name")
    parser.add_argument("--skip-vision", action="store_true", help="Skip vision+tool test")
    args = parser.parse_args()
    return run_suite(args.url, args.model, skip_vision=args.skip_vision)


if __name__ == "__main__":
    sys.exit(main())
