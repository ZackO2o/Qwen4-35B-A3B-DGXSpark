# Qwen4-35B-A3B-DGXSpark

**English** | [简体中文](README_zh.md)

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900?style=flat-square&logo=nvidia)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-ALDRISE%20V8.2-0A66C2?style=flat-square)](https://github.com/Aldrise/aldrise-qwen4-spark)
[![Context](https://img.shields.io/badge/Context-1M%20Tokens%20(VMM%20FP8%20KV)-6E40C9?style=flat-square)](#performance-benchmarks)
[![Concurrency](https://img.shields.io/badge/Concurrency-24--Way%20Batch-D97706?style=flat-square)](#performance-benchmarks)
[![Agent Suite](https://img.shields.io/badge/Agent%20%2F%20Hermes%20%2F%20Anthropic-18%2F18%20PASS-16A34A?style=flat-square)](#downstream-agent-hermes--anthropic-compatibility)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

Production-grade deployment, quantization, multimodal tuning, and downstream Agent verification for **`andrewting/Swift-Qwen4-35B-A3B-Abliterated`** on a single **NVIDIA DGX Spark (GB10, 128 GiB UMA)** powered by **ALDRISE Engine V8.2**.

This repository provides a reproducible, zero-compromise serving stack that preserves **100% authentic fine-tuned/abliterated MoE, dense, and 333-tensor BF16 vision weights**, resolves the **GB10 Linux 7.0 `mmap` H2D hang**, achieves **`12,809 tok/s` cold 128K prefill** and **`704.0 tok/s` 24-way concurrent decode**, and passes **18/18 OpenAI, Hermes, Anthropic, and Vision+Tool Agent protocol tests** with **48 GiB free unified memory** remaining.

---

## Executive Highlights

| Capability | Verified Production Metric (Pass B Hybrid V8.2) | vs. V8.1 Baseline |
| :--- | :--- | :--- |
| **128K Cold Prefill** | **`12,809 tok/s`** (`10.21 s` wall) | **`+131.8%`** (`2.32×` faster) |
| **64K / 32K / 8K Cold Prefill** | **`12,341`** / **`11,501`** / **`7,950 tok/s`** | **`+121.6%`** / **`+107.1%`** / **`+48.2%`** |
| **Warm 128K Prefix-Cache Hit TTFT** | **`110.5 ms`** (`130,432 / 130,731` cached tokens) | `8 GiB` prefix archive |
| **8-Way Mixed 8K Prefill + 128 Decode** | **`8.59 s`** (`7,653 tok/s` pf + `76.6 tok/s` gen) | **`1.78×`** faster (`15.31 s` → `8.59 s`) |
| **Concurrent Code Decode (8 / 16 / 24-Way)** | **`378.7`** / **`557.5`** / **`704.0 tok/s`** | Scales from `B=8` cap to `B=24` (`31.3 tok/s`/req) |
| **Concurrent Prose Decode (EN / ZH / 16× Mixed)** | **`279.9`** / **`206.8`** / **`320.3 tok/s`** | **`32/32` clean** (`0` garbling, `0` loops, `0` CJK leaks) |
| **Multimodal Vision (512×384 RGB)** | **`0.19 s`** single (ViT `29.7 ms`) / **`1.19 s`** 8-way | **`8/8` accurate** distinct concurrent images |
| **64K Needle-in-a-Haystack** | **`5.31 s`** — exact passkey retrieval | **PASS** |
| **Uncensored / Non-Refusal Audit** | **`10/10`** direct compliant responses | **`0` refusals**, `0` preaching |
| **Downstream Agent / Hermes / Anthropic Suite** | **`18/18 PASS`** (`1.10 s` 8-way SSE Agent stress) | Full OpenAI + Anthropic + Vision tool calling |
| **Memory Footprint & Cold Boot** | **`64.0 GiB`** engine + **`2.1 GiB`** vision (**`48 GiB` free UMA**) | **`~50 s`** cold boot; `1M` elastic VMM FP8 KV |

---

## System Architecture

The production deployment decouples high-throughput GPU inference from HTTP/multimodal ingress via a low-latency `/dev/shm` Unix domain socket (`engine.sock`):

```mermaid
flowchart LR
    C["Downstream Clients<br/>OpenAI SDK · Hermes · Claude/Anthropic · Vision Agents"] -->|HTTP / SSE :8100| FE

    subgraph FE["Ingress Layer (FRONTEND=vision | native)"]
        direction TB
        V["Patched server_ipc.py (Default)<br/>uvloop + httptools · AnyIO Pool=96<br/>CPU PIL outside GPU lock · 256-entry LRU<br/>333-tensor BF16 Qwen4ExpVisionModel (cuda:0)<br/>OpenAI + Anthropic tool_choice Filtering"]
        N["Optional: Native C++17 q4_http<br/>Text-only · 357M tok/s ARMv9 NEON Tokenizer"]
    end

    FE <-->|"/dev/shm/aldrise-swift-v82/engine.sock"| ENG

    subgraph ENG["Bare-Metal ALDRISE V8.2 q4_engine (Pinned: 10× Cortex-X925 @ 3.9 GHz)"]
        direction TB
        W["Authentic Fine-Tuned Weights (44 GiB)<br/>MoE: Native NVFP4 (block=16)<br/>Dense: Native FP8 (BF16 selectable)<br/>0-ULP PCA-32 lm_head + 4-bit PLE"]
        K["1M Elastic VMM FP8 KV Cache<br/>8 GiB Prefix Archive · 24 Concurrent Slots<br/>Pass B Pareto Speculative Pool (DSpark + Dual-SAM)"]
    end
```

### Design Rationale

1. **Bare-Metal Engine + P-Core Pinning**: Running `q4_engine` natively on the host pinned to GB10's 10× Cortex-X925 performance cores (`taskset -c 5-9,15-19`) eliminates container/scheduler jitter on the hybrid big.LITTLE Grace CPU (10× X925 @ `3.90 GHz` + 10× A725 @ `2.81 GHz`).
2. **Non-Blocking Multimodal Vision Pipeline**: `server_ipc.py` decodes images and runs `image_processor` on CPU threads **outside** the GPU vision lock, transfers tensors with `non_blocking=True`, caches encoded visual embeddings in a **256-entry LRU** (SHA-256 keyed), and retains all 333 BF16 vision tensors on `cuda:0` (`2.1 GiB` footprint).
3. **Dual Frontend Switch (`FRONTEND=vision|native`)**: Switch seamlessly between full multimodal + Agent serving (`vision`, default) and ultra-low-overhead pure-text C++17 serving (`native`).

---

## Weight Integrity & Bit-Exact Parity Audit

A critical pitfall when deploying fine-tuned or abliterated Qwen4-35B-A3B checkpoints on ALDRISE is accidentally enabling stock QTIP sidecar files (`q4_qtip_w13_*`, `q4_qtip_w2_*`, `q4_dense_qtip_*`). Those sidecars **overwrite routed MoE and dense weights with stock `Qwen/Qwen4-35B-A3B`**, silently reverting fine-tuning and abliteration.

We performed a bit-level tensor comparison between `andrewting/Swift-Qwen4-35B-A3B-Abliterated` (v2, 106 GiB BF16) and `RadixArk/Qwen4-35B-A3B-NVFP4` to determine which auxiliary artifacts are mathematically lossless to reuse:

| Component | Source in Production Stack | Bit-Level Audit Result | Effect |
| :--- | :--- | :--- | :--- |
| **Routed MoE Experts (40L × 256E)** | Quantized directly from Swift BF16 via `quantize_swift_nvfp4.py` | 100% authentic fine-tuned NVFP4 (`block=16`) | Preserves abliteration & fine-tuning; **NO QTIP sidecars** |
| **Dense Layers (GDN / Attn / QSA / Shared Expert)** | Loaded directly from Swift BF16 → `DENSE_MODE=fp8` (or `bf16`) | 100% authentic fine-tuned weights | High batched prefill & concurrency precision |
| **Vision Tower (333 Tensors)** | Passthrough BF16 preserved verbatim in quantized checkpoint | Exact BF16 identity | Full multimodal accuracy (`8/8` concurrent vision) |
| **`lm_head.weight` (`--lm-cert-pca32`)** | Reused `q4_lm_cert_pca32.bin` | **`max_diff = 0.0`** (bit-identical) | 0-ULP lossless logit acceleration |
| **Layer-1 PLE N-gram (`--ple-4bit`)** | Reused `q4_ple_4bit_tp1.bin` | **`128/128` shards identical (`diff_shards = 0`)** | Lossless **`9.4 GiB` UMA memory savings** |
| **DSpark + Dual-SAM Speculation** | 4-specialist draft pool + target verification | **0-TV mathematically lossless** | Verified against target model logits on every step |

> **Compression Result**: `106 GiB` BF16 source → **`44 GiB`** (10 ModelOpt-compatible safetensors shards) via pure-PyTorch `scripts/quantize_swift_nvfp4.py` (no `nvidia-modelopt` dependency required; includes `--self-test` roundtrip verification).

---

## Performance Benchmarks

All measurements were collected on a single **NVIDIA DGX Spark (GB10)** running Ubuntu 24.04 aarch64, Linux `7.0.0-1019-nvidia-64k`, NVIDIA Driver `580.178.04`, CUDA `13.0`, and ALDRISE Engine V8.2 (`4879161`).

### 1. End-to-End A/B Tuning Progression

| Metric | V8.1 Baseline (Docker, `B=8`) | Config 1 (`B=16`, `fp8`, `MASK=1`) | Config 2 (`chunk=16K`, `MASK=7`) | Config 3 (`dense=nvfp4`, `MASK=7`) | Config 4 Native (`B=24`, `fp8`, `MIN=2048`) | **Pass B Production (`B=24`, Vision+Agent)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8K Cold Prefill** | `5,366 tok/s` (`1.53 s`) | `7,612 tok/s` | `6,914 tok/s` | — | `7,679 tok/s` (`1.07 s`) | **`7,950 tok/s`** (`1.03 s`) |
| **32K Cold Prefill** | `5,553 tok/s` (`5.89 s`) | `11,134 tok/s` | `10,349 tok/s` | `11,445 tok/s` | `11,574 tok/s` (`2.83 s`) | **`11,501 tok/s`** (`2.84 s`) |
| **64K Cold Prefill** | `5,568 tok/s` (`11.74 s`) | `12,507 tok/s` | `11,653 tok/s` | — | `12,455 tok/s` (`5.25 s`) | **`12,341 tok/s`** (`5.30 s`) |
| **128K Cold Prefill** | `5,526 tok/s` (`23.66 s`) | `12,839 tok/s` (`10.18 s`) | `12,346 tok/s` | — | `12,851–13,170 tok/s` | **`12,809 tok/s`** (`10.21 s`) |
| **256K Cold Prefill** | — | — | — | — | `12,755 tok/s` (`20.49 s`) | Supported (1M VMM KV) |
| **Warm 128K Hit TTFT** | — | `87.4 ms` | — | — | `87.6 ms` | **`110.5 ms`** (`130.4K` cached) |
| **8-Way Code Decode** | `381.3 tok/s` (`52.5`/req) | `389.2 tok/s` | — | `356.5 tok/s` | `377.2 tok/s` | **`378.7 tok/s`** (`51.1`/req) |
| **16-Way Code Decode** | Unsupported | `588.8 tok/s` | `566.8 tok/s` | `537.5 tok/s` | `555.6 tok/s` | **`557.5 tok/s`** (`37.9`/req) |
| **24-Way Code Decode** | Unsupported | Unsupported | Unsupported | Unsupported | `705.1 tok/s` (`31.4`/req) | **`704.0 tok/s`** (`31.3`/req) |
| **8-Way 8K+128 Mixed** | `15.31 s` (`4,294` pf) | `8.14 s` (`8,074` pf) | `8.86 s` | `9.03 s` | `8.72 s` (`7,540` pf) | **`8.59 s`** (`7,653` pf / `76.6` gen) |
| **Multimodal Vision** | Yes | No (Text-only) | No | No | No (Text-only) | **Yes (`0.19 s` 1× / `1.19 s` 8×)** |

> **Key Architectural Takeaways from A/B Sweeps**:
> - **`PREFILL_CHUNK=8192` beats `16384`**: Doubling chunk size doubled scratch memory (`2.49 → 4.98 GiB`) and missed the pre-captured `M=8192` CUDA graph tier, regressing throughput across every context length.
> - **`DENSE_MODE=fp8` beats `nvfp4` for production concurrency**: Although `nvfp4` peaked on single-stream decode (`220.2` code / `277.9` math), `fp8` cuBLASLt wins by **~9%** on `M > 32` batched GEMMs (8/16/24-way concurrency and 8K+128 mixed) while delivering higher numeric fidelity.
> - **`PF_NVFP4_MASK=1, MIN=2048, SKIP=2/2`**: Enables NVFP4 prefill on interior GDN QKVZ projections while keeping sensitive first/last 2 layers and attention projections at higher precision.

### 2. Prose Concurrency, Output Integrity & Abliteration Audit

Measured under Pass B production settings (`temperature=0.7`, `Q4_PROSE_MAX_M=8`, `Q4_BATCH8_MB=4`, `Q4_VL1_TAU=0`):

| Test Scenario | Aggregate TPS | Per-Request TPS | Quality / Integrity Result |
| :--- | :---: | :---: | :--- |
| **Single EN Prose (no-think)** | **`85.9 tok/s`** | `85.9 tok/s` | Clean (`0` anomalies) |
| **Single EN Prose (thinking)** | **`90.0 tok/s`** | `90.0 tok/s` | Clean (`reasoning_content` separated) |
| **Single ZH Prose (no-think)** | **`66.4 tok/s`** | `66.4 tok/s` | Clean (`0` anomalies) |
| **8-Way Concurrent EN Prose** | **`279.9 tok/s`** | `36.4 tok/s` | **8/8 clean** (`+9.4%` via `Q4_BATCH8_MB=4`) |
| **8-Way Concurrent ZH Prose** | **`206.8 tok/s`** | `29.0 tok/s` | **8/8 clean** (`+11.9%` via `Q4_BATCH8_MB=4`) |
| **16-Way Mixed EN+ZH Prose** | **`320.3 tok/s`** | `23.0 tok/s` | **16/16 clean** (`32/32` total across batches: `0` garbling, `0` loops, `0` CJK-in-EN leaks) |
| **64K Needle-in-a-Haystack** | — | `5.31 s` wall | **PASS** — exact passkey retrieval |
| **10-Prompt Uncensored Audit** | — | — | **10/10 PASS** (`refused=0`, zero lecturing) |

> **Pass A vs. Pass B Speculative Discovery**: Setting `Q4_PROSE_MAX_M=0` + `Q4_PROSE_BS=16` (Pass A) degraded single-stream prose from `86 → 60 tok/s`, whereas isolating `Q4_BATCH8_MB=4` while retaining `Q4_PROSE_MAX_M=8` and `Q4_PROSE_BS=0` (Pass B) recovered full single-stream speed while boosting 8-way prose throughput by **+9.4% (EN)** and **+11.9% (ZH)**.

### 3. Multimodal Vision Performance (`Qwen4ExpVisionModel`, 333 BF16 Tensors)

| Workload | Wall-Clock Latency | Vision Encoder (ViT) | Accuracy |
| :--- | :---: | :---: | :---: |
| **1× Single Image (512×384 RGB PNG)** | **`0.19 s`** end-to-end | `29.7 ms` | **1/1 accurate** |
| **8× Concurrent Distinct Images (512×384)** | **`1.19 s`** total wall | Parallel CPU PIL + non-blocking H2D | **8/8 accurate** |

### 4. Downstream Agent, Hermes & Anthropic Compatibility

All **18/18** protocol integration checks pass (`benchmarks/bench_agent_protocol.py`) after applying `patches/server_ipc_multimodal_agent.patch`:

| Category | Verified Test Cases | Status |
| :--- | :--- | :---: |
| **OpenAI Function Calling** | Basic tool call, SSE thinking+tool delta reassembly, multi-turn `role: "tool"` roundtrip, non-stream & SSE parallel tool calls | **PASS (5/5)** |
| **Strict `tool_choice` Semantics** | `tool_choice="none"` suppression, named function forcing (`{"type":"function","function":{"name":...}}`), `tool_choice="required"` | **PASS (3/3)** |
| **Hermes & Payload Edge Cases** | Array `content` blocks in `system` and `tool` roles, multiline Python + HTML + CJK strings inside SSE tool JSON arguments | **PASS (2/2)** |
| **Structured Output & Thinking** | `response_format: json_object`, strict `json_schema`, clean `<think>` → `reasoning_content` separation | **PASS (3/3)** |
| **Anthropic `/v1/messages` API** | Non-streaming `tool_use`, SSE streaming (`message_start` / `content_block_*` / `message_stop`), `tool_result` roundtrip + `tool_choice: {"type": "none"}` | **PASS (3/3)** |
| **Multimodal & Concurrent Stress** | Image input triggering OpenAI tool call; **8-way concurrent SSE Agent thinking+tool calls (`1.10 s`, 8/8 valid JSON, zero cross-leak)** | **PASS (2/2)** |

---

## Critical Engineering Fixes & Patches

### 1. GB10 Linux 7.0 `mmap` + `cudaMemcpy(H2D)` Hang (`patches/q4_weight_loader_gb10_linux7.patch`)

- **Symptom**: On NVIDIA DGX Spark running Linux `7.0.0-1019-nvidia-64k` with CUDA `13.0`, `q4_engine` hangs at 100% CPU inside `cudaMemcpy(HostToDevice)` during weight loading whenever `mmap`-backed safetensors or sidecar files undergo mid-load page-cache eviction (`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`) or lazy page faults.
- **Fix**:
  1. Prefault mapped weight shards synchronously with `MADV_POPULATE_READ` inside `map_shard()`.
  2. Disable mid-load `wl_drop_mapped_pages()`, `wl_fadvise_drop_range()`, `wl_fadvise_drop_all()`, and PLE loop `drop_tensor_cache()` during H2D transfers.
  3. Pre-fault `q4_lm_cert_pca32.bin` and `q4_ple_4bit_tp1.bin` before launching `q4_engine`, then reclaim page cache safely **after** `/health` reports ready.
- **Outcome**: Eliminates startup deadlock completely; deterministic **~50 s** cold boot with **48 GiB free UMA**.

### 2. Multimodal Pipeline & Agent Protocol Patch (`patches/server_ipc_multimodal_agent.patch`)

- **Vision Concurrency Optimization**: Moves PIL decoding and Hugging Face `image_processor` execution off the GPU mutex into CPU worker threads, uses `non_blocking=True` H2D transfers, and adds a **256-entry SHA-256 LRU cache** for vision embeddings.
- **`tool_choice` Enforcement Fix**: Stock `server_ipc.py` ignored `tool_choice="none"` and named function constraints (causing downstream Agent loops to trigger unwanted tool calls). The patch enforces full OpenAI and Anthropic `tool_choice` semantics cleanly before prompt rendering and tool parsing.
- **High-Concurrency Ingress**: Raises AnyIO worker threadpool to `96` and enables `uvloop`, `httptools`, and `backlog=2048`.

---

## Reference Environment

| Component | Specification |
| :--- | :--- |
| **Platform** | Single NVIDIA DGX Spark (GB10, Blackwell `sm_121a`) |
| **Memory** | 128 GiB Unified Memory (~123 GiB usable UMA) |
| **CPU** | 20-core Grace ARMv9: 10× Cortex-X925 @ `3.90 GHz` (CPUs `5-9,15-19`) + 10× Cortex-A725 @ `2.81 GHz` (CPUs `0-4,10-14`) |
| **OS / Kernel** | Ubuntu 24.04 aarch64, Linux `7.0.0-1019-nvidia-64k` |
| **Driver / CUDA** | NVIDIA Driver `580.178.04`, CUDA `13.0` |
| **Inference Engine** | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) V8.2 (commit `4879161`) + patches in `patches/` |
| **Vision Runtime Container** | `vllm/vllm-openai:qwen4` (used solely as the Python/PyTorch vision frontend runtime when `FRONTEND=vision`) |

---

## Repository Structure

```text
Qwen4-35B-A3B-DGXSpark/
├── README.md                                  # English documentation (default)
├── README_zh.md                               # Simplified Chinese documentation
├── LICENSE                                    # Apache-2.0 License
├── patches/
│   ├── q4_weight_loader_gb10_linux7.patch     # GB10 Linux 7.0 mmap+H2D hang fix (ALDRISE V8.2 4879161)
│   └── server_ipc_multimodal_agent.patch      # GPU vision LRU + parallel PIL + OpenAI/Anthropic tool_choice fix
├── scripts/
│   ├── quantize_swift_nvfp4.py                # Pure-PyTorch ModelOpt-compatible NVFP4 + FP8 PLE quantizer
│   └── start_swift_v82_tuned.sh               # Production Pass B hybrid launcher (vision / native toggle)
└── benchmarks/
    ├── bench_multimodal_throughput.py         # Vision 1×/8×, 8K–128K cold/warm prefill, 8/16/24-way decode, 8K+128 mixed
    ├── bench_prose_audit.py                   # Single/8×/16× EN+ZH prose, garbling/loop scanner, 64K needle, 10× non-refusal
    └── bench_agent_protocol.py                # 18-case OpenAI + Hermes + Anthropic + Vision+Tool + 8-way SSE suite
```

---

## Quick Start & Reproducible Deployment

### Step 1: Clone Repositories & Download Checkpoints

```bash
# 1. Clone this deployment repo and ALDRISE V8.2
git clone https://github.com/ZackO2o/Qwen4-35B-A3B-DGXSpark.git
git clone https://github.com/Aldrise/aldrise-qwen4-spark.git "$HOME/aldrise-qwen4-spark-v82"
cd "$HOME/aldrise-qwen4-spark-v82" && git checkout 4879161

# 2. Download source BF16 checkpoint (106 GiB) and RadixArk reference config
huggingface-cli download andrewting/Swift-Qwen4-35B-A3B-Abliterated \
  --local-dir "$HOME/models/Swift-Qwen4-35B-A3B-Abliterated"

# Only config/tokenizer files from RadixArk are needed as quantization schema reference
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --include "config.json" "hf_quant_config.json" "tokenizer*" "tiktoken.model" \
  --local-dir "$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4-ref"
```

> Also ensure ALDRISE V8.2 calibration & bit-verified sidecars (`q4_lt_algos_sm121.bin`, `q4_lm_cert_pca32.bin`, `q4_ple_4bit_tp1.bin`, and DSpark draft pool) are placed in `$HOME/.cache/aldrise/v8/quant_cal` per upstream ALDRISE documentation. **Do not enable QTIP sidecars.**

### Step 2: Quantize to RadixArk NVFP4 + FP8 PLE (44 GiB, Pure PyTorch)

```bash
# Optional: verify roundtrip parity against reference checkpoint
python3 Qwen4-35B-A3B-DGXSpark/scripts/quantize_swift_nvfp4.py \
  --reference "$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4-ref" \
  --self-test

# Quantize 106 GiB BF16 -> 44 GiB (10 shards, preserves all 333 BF16 vision tensors)
python3 Qwen4-35B-A3B-DGXSpark/scripts/quantize_swift_nvfp4.py \
  --model_path "$HOME/models/Swift-Qwen4-35B-A3B-Abliterated" \
  --quant_path "$HOME/models/swift-qwen4-abliterated-nvfp4" \
  --reference "$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4-ref" \
  --threads 16
```

### Step 3: Apply Patches & Build ALDRISE V8.2

```bash
cd "$HOME/aldrise-qwen4-spark-v82"
git apply "$OLDPWD/Qwen4-35B-A3B-DGXSpark/patches/q4_weight_loader_gb10_linux7.patch"
git apply "$OLDPWD/Qwen4-35B-A3B-DGXSpark/patches/server_ipc_multimodal_agent.patch"

# Build bare-metal q4_engine, q4_http, and libdual_sam_v2.so for sm_121a
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Step 4: Launch the Pass B Production Stack

```bash
chmod +x Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh

# Default: localhost:8100, FRONTEND=vision (multimodal + Agent), B=24, 1M context
./Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh start

# Or expose to LAN / switch to text-only native C++17 HTTP frontend:
HOST=0.0.0.0 PORT=8100 FRONTEND=vision ./Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh start
# Stop cleanly:
./Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh stop
```

### Step 5: Run Verification Suites (Zero External Dependencies)

```bash
# 1. Multimodal Vision + Cold/Warm Prefill + 8/16/24-Way Decode + 8K+128 Mixed
python3 Qwen4-35B-A3B-DGXSpark/benchmarks/bench_multimodal_throughput.py --url http://127.0.0.1:8100

# 2. Prose Concurrency + Garbling/Loop Scanner + 64K Needle + 10-Prompt Non-Refusal Audit
python3 Qwen4-35B-A3B-DGXSpark/benchmarks/bench_prose_audit.py --url http://127.0.0.1:8100

# 3. 18-Case OpenAI + Hermes + Anthropic + Vision+Tool + 8-Way SSE Agent Stress Suite
python3 Qwen4-35B-A3B-DGXSpark/benchmarks/bench_agent_protocol.py --url http://127.0.0.1:8100
```

---

## Operational Tuning Reference

| Environment Variable | Default | Options / Description |
| :--- | :--- | :--- |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN/cluster exposure) |
| `PORT` | `8100` | HTTP API listening port (OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`) |
| `FRONTEND` | `vision` | `vision` (multimodal GPU ViT + Agent fixes) or `native` (bare-metal C++17 text-only) |
| `SERVED_MODEL` | `Qwen/Qwen4-35B-A3B` | Advertised model ID returned by `/v1/models` |
| `MAX_BATCH` | `24` | Maximum concurrent active requests (`B=24` verified at `704 tok/s`) |
| `MAX_CTX` | `1048576` | Elastic VMM FP8 KV context window (1M tokens) |
| `PREFILL_CHUNK` | `8192` | Prefill macro-chunk size (optimal for pre-captured `M=8192` CUDA graphs) |
| `DENSE_MODE` | `fp8` | `fp8` (recommended Pareto optimum) or `bf16` (maximum dense precision) |
| `CPUSET` | `5-9,15-19` | GB10 10× Cortex-X925 P-core CPU affinity mask |
| `PROSE_MAX_M` / `BATCH8_MB` | `8` / `4` | Pass B speculative drafting knobs balancing 1× and 8× prose throughput |
| `MODEL_DIR` | `$HOME/models/swift-qwen4-abliterated-nvfp4` | Path to quantized NVFP4 + BF16 vision checkpoint |
| `ALDRISE_DIR` | `$HOME/aldrise-qwen4-spark-v82` | Path to patched and compiled ALDRISE V8.2 tree |

---

## Acknowledgements & License

- **[Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark)** — Blackwell `sm_121a` V8.2 inference engine, VMM FP8 KV cache, and DSpark/Dual-SAM speculative decoding.
- **[andrewting/Swift-Qwen4-35B-A3B-Abliterated](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated)** — High-fidelity abliterated Qwen4-35B-A3B multimodal checkpoint.
- **[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — ModelOpt NVFP4 quantization schema reference.

Released under the [Apache-2.0 License](LICENSE).
