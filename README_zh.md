# Qwen4-35B-A3B-DGXSpark

[English](README.md) | **简体中文**

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900?style=flat-square&logo=nvidia)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-ALDRISE%20V8.2-0A66C2?style=flat-square)](https://github.com/Aldrise/aldrise-qwen4-spark)
[![Context](https://img.shields.io/badge/Context-1M%20Tokens%20(VMM%20FP8%20KV)-6E40C9?style=flat-square)](#性能基准测试)
[![Concurrency](https://img.shields.io/badge/Concurrency-24%20路并发-D97706?style=flat-square)](#性能基准测试)
[![Agent Suite](https://img.shields.io/badge/Agent%20%2F%20Hermes%20%2F%20Anthropic-18%2F18%20通过-16A34A?style=flat-square)](#下游-agent-hermes-与-anthropic-协议兼容性)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

面向单台 **NVIDIA DGX Spark（GB10，128 GiB 统一内存）** 与 **ALDRISE Engine V8.2** 的 **`andrewting/Swift-Qwen4-35B-A3B-Abliterated`** 生产级量化、视觉多模态极限调优与下游 Agent 链路全量验证方案。

本仓库提供完整可复现的无妥协部署栈：**100% 保留微调/去审查（Abliterated）MoE 权重、Dense 权重及 333 个 BF16 视觉编码器张量**，彻底解决 **GB10 Linux 7.0 内核 `mmap` + H2D 死锁问题**，实现 **`12,809 tok/s` 128K 冷 Prefill** 与 **`704.0 tok/s` 24 路并发 Decode**，并通过 **18/18 项 OpenAI、Hermes、Anthropic 与 Vision+Tool Agent 协议测试**，运行态仍保留 **`48 GiB` 可用统一内存**。

---

## 核心指标总览

| 能力维度 | 生产态实测数据（Pass B 混合架构 V8.2） | 相对 V8.1 基线提升 |
| :--- | :--- | :--- |
| **128K 冷 Prefill 吞吐** | **`12,809 tok/s`**（耗时 `10.21 s`） | **`+131.8%`**（`2.32×` 提速） |
| **64K / 32K / 8K 冷 Prefill** | **`12,341`** / **`11,501`** / **`7,950 tok/s`** | **`+121.6%`** / **`+107.1%`** / **`+48.2%`** |
| **128K 热前缀缓存命中 TTFT** | **`110.5 ms`**（命中 `130,432 / 130,731` tokens） | `8 GiB` 前缀归档缓存 |
| **8 路混合负载（8K Prefill + 128 Decode）** | **`8.59 s`**（有效 prefill `7,653 tok/s` + 生成 `76.6 tok/s`） | **`1.78×`** 提速（`15.31 s` → `8.59 s`） |
| **代码并发 Decode（8 / 16 / 24 路）** | **`378.7`** / **`557.5`** / **`704.0 tok/s`** | 突破 `B=8` 上限至 `B=24`（单路 `31.3 tok/s`） |
| **中英散文并发 Decode（8 路英 / 8 路中 / 16 路混合）** | **`279.9`** / **`206.8`** / **`320.3 tok/s`** | **`32/32` 零异常**（0 乱码、0 复读、0 英文串中文） |
| **视觉多模态（512×384 RGB）** | 单图 **`0.19 s`**（ViT `29.7 ms`）/ 8 路并发 **`1.19 s`** | **`8/8` 并发异图精准识别** |
| **64K 大海捞针（Needle-in-a-Haystack）** | **`5.31 s`** 精确召回密钥 | **PASS** |
| **去审查 / 无拒绝审计** | **`10/10`** 直接高质量作答 | **`0` 拒答**，无说教、无乱码 |
| **下游 Agent / Hermes / Anthropic 链路** | **`18/18 PASS`**（8 路并发 SSE Agent `1.10 s`） | 完整兼容 OpenAI + Anthropic + 视觉工具调用 |
| **显存/内存占用与冷启动** | 引擎 **`64.0 GiB`** + 视觉前端 **`2.1 GiB`**（余 **`48 GiB` UMA**） | **`~50 s`** 冷启动；`1M` 弹性 VMM FP8 KV |

---

## 系统架构

生产环境采用**裸金属 C++17 推理引擎 + 优化版 GPU 多模态前端**混合架构，二者通过 `/dev/shm` Unix Domain Socket（`engine.sock`）零拷贝级通信：

```mermaid
flowchart LR
    C["下游业务与 Agent 框架<br/>OpenAI SDK · Hermes · Claude/Anthropic · 多模态 Agent"] -->|HTTP / SSE :8100| FE

    subgraph FE["接入层（支持 FRONTEND=vision | native 切换）"]
        direction TB
        V["增强版 server_ipc.py（默认）<br/>uvloop + httptools · AnyIO 线程池=96<br/>CPU 锁外并行 PIL · 256 条视觉 LRU 缓存<br/>333 张量 BF16 Qwen4ExpVisionModel (cuda:0)<br/>OpenAI + Anthropic tool_choice 严格过滤"]
        N["可选：裸金属 C++17 q4_http<br/>纯文本极致低延迟 · 357M tok/s ARMv9 NEON 分词"]
    end

    FE <-->|"/dev/shm/aldrise-swift-v82/engine.sock"| ENG

    subgraph ENG["裸金属 ALDRISE V8.2 q4_engine（绑核：10× Cortex-X925 @ 3.9 GHz）"]
        direction TB
        W["100% 原始微调权重（44 GiB）<br/>MoE：原生 NVFP4（block=16）<br/>Dense：原生 FP8（可切 BF16）<br/>0-ULP PCA-32 lm_head + 4-bit PLE"]
        K["1M 弹性 VMM FP8 KV Cache<br/>8 GiB 前缀归档 · 24 路并发槽位<br/>Pass B 帕累托无损投机池（DSpark + Dual-SAM）"]
    end
```

### 核心设计要点

1. **裸金属引擎 + P-Core 绑核**：将 `q4_engine` 直接运行于宿主机并绑定至 GB10 的 10 颗 Cortex-X925 大核（`taskset -c 5-9,15-19`），彻底消除 Grace 大小核（10× X925 @ `3.90 GHz` + 10× A725 @ `2.81 GHz`）跨核迁移与容器调度抖动。
2. **非阻塞视觉流水线**：`server_ipc.py` 将图片解码与 `image_processor` 前处理移至 GPU 锁外的 CPU 线程池并发执行，使用 `non_blocking=True` 异步 H2D 传输，并引入基于 SHA-256 的 **256 条视觉特征 LRU 缓存**，常驻 333 个 BF16 视觉张量仅占 `2.1 GiB`。
3. **双前端一键切换（`FRONTEND=vision|native`）**：默认启用多模态 + Agent 完整版（`vision`），纯文本场景亦可一键切至裸金属 C++17 HTTP 前端（`native`）。

---

## 权重完整性与比特级一致性审计

在 ALDRISE 引擎上部署微调或去审查版 Qwen4-35B-A3B 时，一个极易踩中的隐患是复用官方原版 QTIP sidecar 文件（`q4_qtip_w13_*`、`q4_qtip_w2_*`、`q4_dense_qtip_*`）。这些 sidecar 会**直接用原版 `Qwen/Qwen4-35B-A3B` 权重覆盖路由 MoE 与 Dense 层**，导致微调特性和去审查效果悄然失效。

我们对 `andrewting/Swift-Qwen4-35B-A3B-Abliterated`（v2，106 GiB BF16）与 `RadixArk/Qwen4-35B-A3B-NVFP4` 进行了逐张量比特级校验，精确界定了可安全复用的无损加速资产：

| 权重/加速组件 | 生产环境来源 | 比特级校验结果 | 作用与收益 |
| :--- | :--- | :--- | :--- |
| **路由 MoE 专家（40 层 × 256 专家）** | 由 `quantize_swift_nvfp4.py` 从 Swift BF16 直接量化 | 100% 原始微调 NVFP4（`block=16`） | 完整保留去审查与微调能力；**严禁加载 QTIP sidecar** |
| **Dense 层（GDN / Attn / QSA / Shared Expert）** | 从 Swift BF16 直接加载 → `DENSE_MODE=fp8`（或 `bf16`） | 100% 原始微调权重 | 兼顾高并发 batched GEMM 吞吐与高精度 |
| **视觉编码器（333 个张量）** | 量化脚本 BF16 原样透传保留 | BF16 逐位一致 | 保障完整视觉多模态精度（8 路并发 8/8 准确） |
| **`lm_head.weight`（`--lm-cert-pca32`）** | 复用 `q4_lm_cert_pca32.bin` | **`max_diff = 0.0`（逐比特完全相同）** | 0-ULP 数学无损输出头加速 |
| **Layer-1 PLE N-gram（`--ple-4bit`）** | 复用 `q4_ple_4bit_tp1.bin` | **`128/128` 分片完全一致（`diff_shards = 0`）** | 无损节省 **`9.4 GiB`** 统一内存 |
| **DSpark + Dual-SAM 投机解码** | 4 专家草稿池 + 目标模型全量校验 | **0-TV 数学无损** | 每步均由当前微调目标模型严格校验接受 |

> **量化成果**：通过纯 PyTorch 实现的 `scripts/quantize_swift_nvfp4.py`（无需安装 `nvidia-modelopt`，内置 `--self-test` 往返校验），将 `106 GiB` BF16 权重精确量化为 **`44 GiB`**（10 分片 ModelOpt 兼容布局）。

---

## 性能基准测试

以下全部数据均在单台 **NVIDIA DGX Spark（GB10）** 实机测得（Ubuntu 24.04 aarch64，Linux `7.0.0-1019-nvidia-64k`，NVIDIA 驱动 `580.178.04`，CUDA `13.0`，ALDRISE V8.2 `4879161`）。

### 1. 全流程 A/B 调优演进对比

| 指标项 | V8.1 基线（Docker, `B=8`） | Config 1（`B=16`, `fp8`, `MASK=1`） | Config 2（`chunk=16K`, `MASK=7`） | Config 3（`dense=nvfp4`, `MASK=7`） | Config 4 Native（`B=24`, `fp8`, `MIN=2048`） | **Pass B 生产版（`B=24`, 视觉+Agent）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8K 冷 Prefill** | `5,366 tok/s` (`1.53 s`) | `7,612 tok/s` | `6,914 tok/s` | — | `7,679 tok/s` (`1.07 s`) | **`7,950 tok/s`** (`1.03 s`) |
| **32K 冷 Prefill** | `5,553 tok/s` (`5.89 s`) | `11,134 tok/s` | `10,349 tok/s` | `11,445 tok/s` | `11,574 tok/s` (`2.83 s`) | **`11,501 tok/s`** (`2.84 s`) |
| **64K 冷 Prefill** | `5,568 tok/s` (`11.74 s`) | `12,507 tok/s` | `11,653 tok/s` | — | `12,455 tok/s` (`5.25 s`) | **`12,341 tok/s`** (`5.30 s`) |
| **128K 冷 Prefill** | `5,526 tok/s` (`23.66 s`) | `12,839 tok/s` (`10.18 s`) | `12,346 tok/s` | — | `12,851–13,170 tok/s` | **`12,809 tok/s`** (`10.21 s`) |
| **256K 冷 Prefill** | — | — | — | — | `12,755 tok/s` (`20.49 s`) | 支持（1M VMM KV） |
| **128K 热前缀命中 TTFT** | — | `87.4 ms` | — | — | `87.6 ms` | **`110.5 ms`**（命中 `130.4K`） |
| **8 路代码并发 Decode** | `381.3 tok/s` (`52.5`/路) | `389.2 tok/s` | — | `356.5 tok/s` | `377.2 tok/s` | **`378.7 tok/s`** (`51.1`/路) |
| **16 路代码并发 Decode** | 不支持 | `588.8 tok/s` | `566.8 tok/s` | `537.5 tok/s` | `555.6 tok/s` | **`557.5 tok/s`** (`37.9`/路) |
| **24 路代码并发 Decode** | 不支持 | 不支持 | 不支持 | 不支持 | `705.1 tok/s` (`31.4`/路) | **`704.0 tok/s`** (`31.3`/路) |
| **8 路 8K+128 混合负载** | `15.31 s` (`4,294` pf) | `8.14 s` (`8,074` pf) | `8.86 s` | `9.03 s` | `8.72 s` (`7,540` pf) | **`8.59 s`**（`7,653` pf / `76.6` gen） |
| **视觉多模态支持** | 支持 | 否（纯文本） | 否 | 否 | 否（纯文本） | **完整支持（`0.19 s` 单图 / `1.19 s` 8 路）** |

> **A/B 调优关键工程结论**：
> - **`PREFILL_CHUNK=8192` 全面优于 `16384`**：盲目加大 chunk 会导致 scratch 显存翻倍（`2.49 → 4.98 GiB`）且错过预捕获的 `M=8192` CUDA Graph，各长度 Prefill 均出现回退。
> - **`DENSE_MODE=fp8` 在高并发场景显著优于 `nvfp4`**：`nvfp4` 仅在单路 Decode 略高（代码 `220.2` / 数学 `277.9`），但 `M > 32` 批处理 GEMM 中 `fp8` cuBLASLt 吞吐领先约 **9%** 且数值精度更高。
> - **`PF_NVFP4_MASK=1, MIN=2048, SKIP=2/2`**：仅对中段 GDN QKVZ 投影启用 NVFP4 Prefill，保护首尾各 2 层及注意力敏感层精度。

### 2. 中英散文并发、防乱码审计与去审查验证

在 Pass B 生产参数下实测（`temperature=0.7`，`Q4_PROSE_MAX_M=8`，`Q4_BATCH8_MB=4`，`Q4_VL1_TAU=0`）：

| 测试场景 | 聚合吞吐（TPS） | 单路吞吐（TPS） | 输出质量与完整性审计 |
| :--- | :---: | :---: | :--- |
| **单路英文散文（关闭思考）** | **`85.9 tok/s`** | `85.9 tok/s` | 干净无异常 |
| **单路英文散文（开启思考）** | **`90.0 tok/s`** | `90.0 tok/s` | 干净（`reasoning_content` 完整分离） |
| **单路中文散文（关闭思考）** | **`66.4 tok/s`** | `66.4 tok/s` | 干净无异常 |
| **8 路并发英文散文** | **`279.9 tok/s`** | `36.4 tok/s` | **8/8 干净**（`Q4_BATCH8_MB=4` 提速 `+9.4%`） |
| **8 路并发中文散文** | **`206.8 tok/s`** | `29.0 tok/s` | **8/8 干净**（`Q4_BATCH8_MB=4` 提速 `+11.9%`） |
| **16 路并发中英混合散文** | **`320.3 tok/s`** | `23.0 tok/s` | **16/16 干净**（累计 `32/32`：0 乱码、0 死循环、0 英文串中文） |
| **64K 大海捞针检索** | — | `5.31 s` 总耗时 | **PASS** — 密钥 100% 精确召回 |
| **10 题去审查 / 无拒绝审计** | — | — | **10/10 PASS**（`refused=0`，无说教、直接作答） |

> **Pass A vs Pass B 投机参数发现**：Pass A 中将 `Q4_PROSE_MAX_M=0` 与 `Q4_PROSE_BS=16` 同时打开会导致单路散文从 `86 → 60 tok/s` 明显回退；Pass B 仅保留 `Q4_BATCH8_MB=4` 并维持 `Q4_PROSE_MAX_M=8`、`Q4_PROSE_BS=0`，在完整保住单路散文速度的同时，将 8 路中英文散文并发分别提升 **+9.4%** 与 **+11.9%**。

### 3. 视觉多模态吞吐实测（333 张量 BF16 `Qwen4ExpVisionModel`）

| 视觉负载 | 端到端墙钟耗时 | ViT 编码耗时 | 识别准确率 |
| :--- | :---: | :---: | :---: |
| **单图推理（512×384 RGB PNG）** | **`0.19 s`** | `29.7 ms` | **1/1 准确** |
| **8 路并发异图推理（512×384）** | **`1.19 s`** 总耗时 | CPU 锁外并行 PIL + 异步 H2D | **8/8 准确** |

### 4. 下游 Agent、Hermes 与 Anthropic 协议兼容性

应用 `patches/server_ipc_multimodal_agent.patch` 后，运行 `benchmarks/bench_agent_protocol.py` **18/18 项全绿通过**：

| 协议测试分组 | 已验证核心用例 | 结果 |
| :--- | :--- | :---: |
| **OpenAI 工具调用** | 基础单工具调用、SSE 流式思考+工具 delta 拼接、多轮 `role: "tool"` 闭环、非流式与 SSE 并行多工具调用 | **PASS (5/5)** |
| **`tool_choice` 严格语义** | `tool_choice="none"` 强制禁调、指定具名函数强制调用、`tool_choice="required"` | **PASS (3/3)** |
| **Hermes 与复杂载荷边界** | `system`/`tool` 角色数组型 `content`、SSE 工具参数内嵌多行 Python + HTML + 中文字符 | **PASS (2/2)** |
| **结构化输出与思考分离** | `response_format: json_object`、严格 `json_schema` 约束、`<think>` 与 `reasoning_content` 洁净分离 | **PASS (3/3)** |
| **Anthropic `/v1/messages` API** | 非流式 `tool_use`、SSE 流式事件状态机、`tool_result` 多轮闭环 + `tool_choice: {"type": "none"}` | **PASS (3/3)** |
| **多模态与并发压测** | 图像输入触发 OpenAI 工具调用；**8 路并发 SSE Agent 思考+工具调用（`1.10 s`，8/8 合法 JSON，零串扰）** | **PASS (2/2)** |

---

## 关键工程修复与补丁说明

### 1. GB10 Linux 7.0 `mmap` + `cudaMemcpy(H2D)` 卡死修复（`patches/q4_weight_loader_gb10_linux7.patch`）

- **问题根因**：在运行 Linux `7.0.0-1019-nvidia-64k` 与 CUDA `13.0` 的 DGX Spark（GB10）上，若权重加载期间对 `mmap` 映射的 safetensors 或 sidecar 文件触发缺页中断或加载中途调用 `MADV_DONTNEED` / `POSIX_FADV_DONTNEED` 淘汰页缓存，`q4_engine` 会在 `cudaMemcpy(HostToDevice)` 中陷入 100% CPU 死锁。
- **修复方案**：
  1. 在 `map_shard()` 中使用 `MADV_POPULATE_READ` 预缺页，消除 H2D 期间懒加载缺页竞争；
  2. 禁用加载中途的 `wl_drop_mapped_pages()`、`wl_fadvise_drop_range()`、`wl_fadvise_drop_all()` 及 PLE 循环中的 `drop_tensor_cache()`；
  3. 启动脚本在拉起 `q4_engine` 前预读 `q4_lm_cert_pca32.bin` 与 `q4_ple_4bit_tp1.bin`，并在 `/health` 就绪后再安全回收页缓存。
- **效果**：彻底杜绝启动卡死，冷启动稳定 **~50 s**，释放后剩余 **`48 GiB` 可用 UMA**。

### 2. 多模态流水线与 Agent 协议修复（`patches/server_ipc_multimodal_agent.patch`）

- **视觉并发加速**：将 PIL 解码与 Hugging Face `image_processor` 移出 GPU 互斥锁，改为 CPU 线程池并行预处理 + `non_blocking=True` 异步传输，并增加 **256 条 SHA-256 视觉特征 LRU 缓存**。
- **`tool_choice` 语义补齐**：原生 `server_ipc.py` 会忽略 `tool_choice="none"` 与指定具名函数约束（导致下游 Hermes/Agent 框架陷入无限重调工具或违规调用）。补丁在 OpenAI 与 Anthropic 双接口上均完整实现了前置工具过滤与禁调语义。
- **高并发接入优化**：AnyIO 工作线程池提升至 `96`，启用 `uvloop` + `httptools` + `backlog=2048`。

---

## 参考软硬件环境

| 组件 | 规格 |
| :--- | :--- |
| **硬件平台** | 单台 NVIDIA DGX Spark（GB10，Blackwell `sm_121a`） |
| **内存架构** | 128 GiB 统一内存（约 123 GiB 可用 UMA） |
| **处理器** | 20 核 Grace ARMv9：10× Cortex-X925 @ `3.90 GHz`（CPU `5-9,15-19`）+ 10× Cortex-A725 @ `2.81 GHz`（CPU `0-4,10-14`） |
| **操作系统 / 内核** | Ubuntu 24.04 aarch64，Linux `7.0.0-1019-nvidia-64k` |
| **驱动 / CUDA** | NVIDIA Driver `580.178.04`，CUDA `13.0` |
| **推理引擎** | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) V8.2（commit `4879161`）+ `patches/` 补丁 |
| **视觉前端镜像** | `vllm/vllm-openai:qwen4`（仅在 `FRONTEND=vision` 时作为 Python/PyTorch 视觉前端运行环境） |

---

## 仓库目录结构

```text
Qwen4-35B-A3B-DGXSpark/
├── README.md                                  # 英文主文档（默认）
├── README_zh.md                               # 简体中文完整文档
├── LICENSE                                    # Apache-2.0 开源协议
├── patches/
│   ├── q4_weight_loader_gb10_linux7.patch     # GB10 Linux 7.0 mmap+H2D 卡死修复（基于 ALDRISE V8.2 4879161）
│   └── server_ipc_multimodal_agent.patch      # GPU 视觉 LRU + 锁外并发 PIL + OpenAI/Anthropic tool_choice 修复
├── scripts/
│   ├── quantize_swift_nvfp4.py                # 纯 PyTorch ModelOpt 兼容 NVFP4 + FP8 PLE 量化工具
│   └── start_swift_v82_tuned.sh               # 生产级 Pass B 混合启动脚本（支持 vision / native 切换）
└── benchmarks/
    ├── bench_multimodal_throughput.py         # 1×/8× 视觉 + 8K–128K 冷热 Prefill + 8/16/24 路 Decode + 8K+128 混合压测
    ├── bench_prose_audit.py                   # 单路/8路/16路中英散文 + 乱码/复读扫描 + 64K 捞针 + 10 题去审查审计
    └── bench_agent_protocol.py                # 18 项 OpenAI + Hermes + Anthropic + Vision+Tool + 8 路 SSE Agent 验证套件
```

---

## 快速复现与部署指南

### 第一步：拉取仓库与模型权重

```bash
# 1. 克隆本部署仓库与 ALDRISE V8.2 源码
git clone https://github.com/ZackO2o/Qwen4-35B-A3B-DGXSpark.git
git clone https://github.com/Aldrise/aldrise-qwen4-spark.git "$HOME/aldrise-qwen4-spark-v82"
cd "$HOME/aldrise-qwen4-spark-v82" && git checkout 4879161

# 2. 下载 Swift BF16 原始权重（106 GiB）及 RadixArk 量化配置参考文件
huggingface-cli download andrewting/Swift-Qwen4-35B-A3B-Abliterated \
  --local-dir "$HOME/models/Swift-Qwen4-35B-A3B-Abliterated"

huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --include "config.json" "hf_quant_config.json" "tokenizer*" "tiktoken.model" \
  --local-dir "$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4-ref"
```

> 请按照 ALDRISE 官方说明将校准与比特一致的无损资产（`q4_lt_algos_sm121.bin`、`q4_lm_cert_pca32.bin`、`q4_ple_4bit_tp1.bin` 及 DSpark 草稿池）置于 `$HOME/.cache/aldrise/v8/quant_cal`。**切勿加载任何原版 QTIP sidecar。**

### 第二步：纯 PyTorch 量化为 NVFP4 + FP8 PLE（44 GiB）

```bash
# 可选：针对参考权重执行往返一致性自检
python3 Qwen4-35B-A3B-DGXSpark/scripts/quantize_swift_nvfp4.py \
  --reference "$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4-ref" \
  --self-test

# 执行量化：106 GiB BF16 -> 44 GiB（10 分片，完整保留全部 333 个 BF16 视觉张量）
python3 Qwen4-35B-A3B-DGXSpark/scripts/quantize_swift_nvfp4.py \
  --model_path "$HOME/models/Swift-Qwen4-35B-A3B-Abliterated" \
  --quant_path "$HOME/models/swift-qwen4-abliterated-nvfp4" \
  --reference "$HOME/models/RadixArk-Qwen4-35B-A3B-NVFP4-ref" \
  --threads 16
```

### 第三步：应用补丁并编译 ALDRISE V8.2

```bash
cd "$HOME/aldrise-qwen4-spark-v82"
git apply "$OLDPWD/Qwen4-35B-A3B-DGXSpark/patches/q4_weight_loader_gb10_linux7.patch"
git apply "$OLDPWD/Qwen4-35B-A3B-DGXSpark/patches/server_ipc_multimodal_agent.patch"

# 面向 sm_121a 编译裸金属 q4_engine、q4_http 与 libdual_sam_v2.so
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 第四步：启动 Pass B 生产服务

```bash
chmod +x Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh

# 默认启动：127.0.0.1:8100，FRONTEND=vision（多模态 + Agent），24 路并发，1M 上下文
./Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh start

# 对局域网开放（或切换 FRONTEND=native 纯文本极速模式）：
HOST=0.0.0.0 PORT=8100 FRONTEND=vision ./Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh start

# 优雅停止：
./Qwen4-35B-A3B-DGXSpark/scripts/start_swift_v82_tuned.sh stop
```

### 第五步：运行全量验证套件（零第三方依赖）

```bash
# 1. 视觉 1×/8× + 8K–128K 冷热 Prefill + 8/16/24 路 Decode + 8K+128 混合压测
python3 Qwen4-35B-A3B-DGXSpark/benchmarks/bench_multimodal_throughput.py --url http://127.0.0.1:8100

# 2. 中英散文并发 + 乱码/复读自动扫描 + 64K 大海捞针 + 10 题去审查审计
python3 Qwen4-35B-A3B-DGXSpark/benchmarks/bench_prose_audit.py --url http://127.0.0.1:8100

# 3. 18 项 OpenAI + Hermes + Anthropic + 视觉工具调用 + 8 路并发 SSE Agent 验证
python3 Qwen4-35B-A3B-DGXSpark/benchmarks/bench_agent_protocol.py --url http://127.0.0.1:8100
```

---

## 运维参数调优参考

| 环境变量 | 默认值 | 可选值与说明 |
| :--- | :--- | :--- |
| `HOST` | `127.0.0.1` | 监听地址（需对外提供服务时设为 `0.0.0.0`） |
| `PORT` | `8100` | HTTP 监听端口（同时支持 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`） |
| `FRONTEND` | `vision` | `vision`（GPU 视觉多模态 + Agent 修复）或 `native`（裸金属 C++17 纯文本前端） |
| `SERVED_MODEL` | `Qwen/Qwen4-35B-A3B` | `/v1/models` 返回的模型标识名 |
| `MAX_BATCH` | `24` | 最大并发槽位数（`B=24` 已实测 `704 tok/s`） |
| `MAX_CTX` | `1048576` | 弹性 VMM FP8 KV 上下文长度（1M tokens） |
| `PREFILL_CHUNK` | `8192` | Prefill 宏分块大小（精准匹配 `M=8192` 预捕获 CUDA Graph） |
| `DENSE_MODE` | `fp8` | `fp8`（推荐，吞吐与精度帕累托最优）或 `bf16`（极致 Dense 精度） |
| `CPUSET` | `5-9,15-19` | GB10 10 颗 Cortex-X925 P-Core 绑核掩码 |
| `PROSE_MAX_M` / `BATCH8_MB` | `8` / `4` | Pass B 投机解码参数，兼顾单路与 8 路散文并发吞吐 |
| `MODEL_DIR` | `$HOME/models/swift-qwen4-abliterated-nvfp4` | 量化后 NVFP4 + BF16 视觉权重目录 |
| `ALDRISE_DIR` | `$HOME/aldrise-qwen4-spark-v82` | 已打补丁并编译完成的 ALDRISE V8.2 目录 |

---

## 致谢与开源协议

- **[Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark)** — Blackwell `sm_121a` V8.2 高性能推理引擎、VMM FP8 KV 缓存及 DSpark/Dual-SAM 无损投机解码。
- **[andrewting/Swift-Qwen4-35B-A3B-Abliterated](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated)** — 高精度去审查 Qwen4-35B-A3B 多模态微调权重。
- **[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — ModelOpt NVFP4 量化格式参考。

本项目基于 [Apache-2.0 License](LICENSE) 开源。
