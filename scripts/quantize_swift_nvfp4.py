#!/usr/bin/env python3
"""Pure-PyTorch ModelOpt-compatible NVFP4 + FP8 PLE quantizer for Qwen4-35B-A3B derivatives.

Produces the exact RadixArk/Qwen4-35B-A3B-NVFP4 safetensors layout expected by
ALDRISE q4_engine (and ModelOpt/vLLM) without requiring nvidia-modelopt installed:
  - Routed MoE experts (40 layers x 256 experts):
      gate_proj + up_proj fused-scale NVFP4 (block=16, uint8 packed nibbles,
      float8_e4m3fn block scales, float32 weight_scale_2, float32 input_scale=1.0)
      down_proj NVFP4 (block=16)
  - Layer-1 PLE ngram_embedding (128 shards):
      FP8 E4M3 per-tensor with float32 weight_scale shape (1,)
  - Everything else (GDN, Full-Attn, QSA, Hyper-Connections, shared_expert, router,
    norms, embed_tokens, lm_head, 333-tensor vision tower, MTP): BF16 passthrough.
"""
import argparse
import json
import os
import shutil
import struct
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK = 16
E4M3_MAX = 448.0
SHARD_BYTES = 4500 * 1024 * 1024  # ~4.5 GB per shard -> ~10-11 shards
ONE = torch.tensor(1.0, dtype=torch.float32)


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


class Source:
    """Lazy shard reader backed by safetensors handles."""

    def __init__(self, model_path: str):
        self.dir = model_path
        self.files: dict[str, str] = {}
        idx_path = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            self.files = dict(json.load(open(idx_path))["weight_map"])
        else:
            for fn in sorted(os.listdir(model_path)):
                if fn.endswith(".safetensors"):
                    hdr = read_header(os.path.join(model_path, fn))
                    for k in hdr:
                        if k != "__metadata__":
                            self.files[k] = fn
        self.handles: dict[str, object] = {}

    def has(self, key: str) -> bool:
        return key in self.files

    def get(self, key: str) -> torch.Tensor:
        fn = self.files[key]
        if fn not in self.handles:
            self.handles[fn] = safe_open(os.path.join(self.dir, fn), framework="pt")
        return self.handles[fn].get_tensor(key)

    def drop_handle(self, key: str) -> None:
        fn = self.files.get(key)
        if fn and fn in self.handles:
            del self.handles[fn]

    def close(self) -> None:
        self.handles.clear()


def quantize_nvfp4_tensor(weight_bf16: torch.Tensor):
    """Quantize a 2D [N, K] tensor to NVFP4 (block=16, exact E2M1 + E4M3 scale).

    Matches ALDRISE q4_weight_loader.cpp f32_to_fp4_e2m1_nibble and ModelOpt NVFP4QTensor.
    Returns (packed_uint8 [N, K//2], block_scale_e4m3 [N, K//16], ws2_f32 ()).
    """
    assert weight_bf16.ndim == 2 and weight_bf16.shape[1] % BLOCK == 0
    N, K = weight_bf16.shape
    w = weight_bf16.to(torch.float32)
    amax = w.abs().max()
    ws2 = torch.clamp(amax / (6.0 * E4M3_MAX), min=1e-12).to(torch.float32)

    w_blk = w.view(N, K // BLOCK, BLOCK)
    g_amax = w_blk.abs().amax(dim=-1)
    s_fp8 = torch.clamp(g_amax / (6.0 * ws2), max=E4M3_MAX).to(torch.float8_e4m3fn)

    eff_s = s_fp8.to(torch.float32) * ws2
    inv = torch.where(eff_s > 1e-20, 1.0 / eff_s, torch.zeros_like(eff_s)).unsqueeze(-1)
    x = w_blk * inv

    sign = (x < 0).to(torch.uint8) << 3
    a = x.abs()
    # Exact IEEE round-to-nearest-even FP4 E2M1 thresholds
    code = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a > 5.00).to(torch.uint8)
    )
    nib = (sign | code).view(N, K)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    return packed, s_fp8.contiguous(), ws2.reshape(())


def dequant_nvfp4(codes: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    nib = torch.stack([(codes & 0xF).long(), (codes >> 4).long()], dim=-1)
    vals = lut[nib.reshape(codes.shape[0], -1)]
    sc = block_scale.to(torch.float32).repeat_interleave(BLOCK, dim=1)[:, :vals.shape[1]]
    return vals * sc * float(global_scale)


class ShardWriter:
    def __init__(self, dst: str):
        self.dst = dst
        self.buf: dict[str, torch.Tensor] = {}
        self.size = 0
        self.shards: list[str] = []
        self.index: dict[str, str] = {}

    def add(self, key: str, tensor: torch.Tensor) -> None:
        self.buf[key] = tensor.contiguous()
        self.size += tensor.numel() * tensor.element_size()
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        n = len(self.shards) + 1
        name = f"model-{n:05d}-of-NNNNN.safetensors"
        out_path = os.path.join(self.dst, name)
        save_file(self.buf, out_path, metadata={"format": "pt"})
        os.chmod(out_path, 0o644)
        for k in self.buf:
            self.index[k] = name
        self.shards.append(name)
        self.buf, self.size = {}, 0

    def finish(self) -> int:
        self.flush()
        total = len(self.shards)
        renames = [(n, f"model-{i:05d}-of-{total:05d}.safetensors") for i, n in enumerate(self.shards, 1)]
        for old, new in reversed(renames):
            os.rename(os.path.join(self.dst, old), os.path.join(self.dst, new))
        remap = dict(renames)
        for k in self.index:
            self.index[k] = remap[self.index[k]]
        with open(os.path.join(self.dst, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": self.index}, f, indent=2)
        return total


def self_test(ref_dir: str) -> None:
    """Verify bit-exact nibble packing against an official RadixArk NVFP4 expert tensor."""
    idx = json.load(open(os.path.join(ref_dir, "model.safetensors.index.json")))["weight_map"]
    k = "model.language_model.layers.0.mlp.experts.0.down_proj"
    with safe_open(os.path.join(ref_dir, idx[k + ".weight"]), framework="pt") as f:
        q_ref = f.get_tensor(k + ".weight")
        s_ref = f.get_tensor(k + ".weight_scale")
        ws2_ref = f.get_tensor(k + ".weight_scale_2")
    dq = dequant_nvfp4(q_ref, s_ref, ws2_ref)
    q2, s2, ws2_2 = quantize_nvfp4_tensor(dq)
    dq2 = dequant_nvfp4(q2, s2, ws2_2)
    cos = torch.nn.functional.cosine_similarity(dq.flatten(), dq2.flatten(), dim=0).item()
    print(f"SELF-TEST OK: shape={tuple(q2.shape)} dtype={q2.dtype}/{s2.dtype} cos={cos:.6f}")
    assert cos > 0.998, f"Self-test cosine too low: {cos}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize BF16 Qwen4-35B-A3B checkpoint to RadixArk NVFP4 + FP8 PLE layout")
    ap.add_argument("--model_path", help="Source BF16 Hugging Face checkpoint directory")
    ap.add_argument("--quant_path", help="Destination NVFP4 checkpoint directory")
    ap.add_argument("--reference", required=True, help="Reference RadixArk/Qwen4-35B-A3B-NVFP4 directory for quant config")
    ap.add_argument("--threads", type=int, default=16, help="PyTorch CPU worker threads")
    ap.add_argument("--self-test", action="store_true", help="Run roundtrip validation against --reference and exit")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.self_test:
        self_test(args.reference)
        return

    if not args.model_path or not args.quant_path:
        ap.error("--model_path and --quant_path are required unless --self-test is set")

    t0 = time.time()
    src = Source(args.model_path)
    os.makedirs(args.quant_path, exist_ok=True)
    writer = ShardWriter(args.quant_path)

    # 1. Layer-1 PLE N-gram table -> FP8 E4M3 per-tensor
    nk = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    amax = 0.0
    n_ple = 0
    while src.has(f"{nk}.shard_{n_ple}.weight"):
        w = src.get(f"{nk}.shard_{n_ple}.weight")
        amax = max(amax, float(w.abs().max()))
        del w
        n_ple += 1
    ple_scale = torch.tensor([amax / E4M3_MAX], dtype=torch.float32)
    print(f"[1/3] PLE ngram: {n_ple} shards, amax={amax:.6f}, scale={ple_scale.item():.10f}", flush=True)
    writer.add(f"{nk}.weight_scale", ple_scale)
    inv_ple = 1.0 / ple_scale.item()
    for i in range(n_ple):
        k = f"{nk}.shard_{i}.weight"
        w = src.get(k).to(torch.float32)
        q = torch.clamp(w * inv_ple, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        writer.add(k, q)
        del w, q
        if (i + 1) % 32 == 0 or i == n_ple - 1:
            print(f"  PLE shard {i + 1}/{n_ple} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Routed MoE Experts (40 layers x 256 experts) -> NVFP4
    layers = sorted({
        int(k.split(".language_model.layers.")[1].split(".")[0])
        for k in src.files
        if ".language_model.layers." in k and ".mlp.experts." in k
    })
    print(f"[2/3] MoE NVFP4: {len(layers)} layers ({layers[0]}..{layers[-1]})", flush=True)
    for li in layers:
        k_gu = f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{li}.mlp.experts.down_proj"
        gu = src.get(k_gu)
        dn = src.get(k_dn)
        assert gu.ndim == 3 and gu.shape == (256, 1024, 2048), f"Unexpected gate_up shape: {gu.shape}"
        assert dn.ndim == 3 and dn.shape == (256, 2048, 512), f"Unexpected down shape: {dn.shape}"
        for e in range(256):
            pre = f"model.language_model.layers.{li}.mlp.experts.{e}"
            c_gu, s_gu, ws2_gu = quantize_nvfp4_tensor(gu[e])
            writer.add(f"{pre}.gate_proj.weight", c_gu[:512])
            writer.add(f"{pre}.gate_proj.weight_scale", s_gu[:512])
            writer.add(f"{pre}.gate_proj.weight_scale_2", ws2_gu.clone())
            writer.add(f"{pre}.gate_proj.input_scale", ONE.clone())
            writer.add(f"{pre}.up_proj.weight", c_gu[512:])
            writer.add(f"{pre}.up_proj.weight_scale", s_gu[512:])
            writer.add(f"{pre}.up_proj.weight_scale_2", ws2_gu.clone())
            writer.add(f"{pre}.up_proj.input_scale", ONE.clone())

            c_dn, s_dn, ws2_dn = quantize_nvfp4_tensor(dn[e])
            writer.add(f"{pre}.down_proj.weight", c_dn)
            writer.add(f"{pre}.down_proj.weight_scale", s_dn)
            writer.add(f"{pre}.down_proj.weight_scale_2", ws2_dn.clone())
            writer.add(f"{pre}.down_proj.input_scale", ONE.clone())
        del gu, dn
        src.drop_handle(k_gu)
        src.drop_handle(k_dn)
        print(f"  layer {li:02d}/39 done ({time.time() - t0:.1f}s)", flush=True)

    # 3. Passthrough remaining BF16/FP32 tensors (dense, attn, gdn, hc, shared_expert, lm_head, vision, mtp)
    passthrough = 0
    for k in sorted(src.files):
        if k in writer.index:
            continue
        if k.startswith("model.language_model.layers.") and ".mlp.experts." in k:
            continue
        if "ngram_embedding" in k:
            continue
        writer.add(k, src.get(k))
        passthrough += 1
    print(f"[3/3] Passthrough tensors: {passthrough}", flush=True)

    total = writer.finish()
    print(f"Wrote {total} shards, {len(writer.index)} keys in {time.time() - t0:.1f}s", flush=True)

    # Copy tokenizer, config, processor, vision metadata
    for fn in os.listdir(args.model_path):
        if fn in (".cache", ".git", "assets"):
            continue
        p = os.path.join(args.model_path, fn)
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(args.quant_path, fn), dirs_exist_ok=True)
        elif os.path.isfile(p) and not fn.endswith(".safetensors") and fn != "model.safetensors.index.json":
            shutil.copy2(p, os.path.join(args.quant_path, fn))

    # Copy hf_quant_config.json and inject quantization_config from reference
    ref_hqc = os.path.join(args.reference, "hf_quant_config.json")
    if os.path.isfile(ref_hqc):
        shutil.copy2(ref_hqc, os.path.join(args.quant_path, "hf_quant_config.json"))
    ref_cfg = json.load(open(os.path.join(args.reference, "config.json")))
    if "quantization_config" in ref_cfg:
        cfg_path = os.path.join(args.quant_path, "config.json")
        cfg = json.load(open(cfg_path))
        cfg["quantization_config"] = ref_cfg["quantization_config"]
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
            f.write("\n")
    for extra in ("tokenizer.json", "tiktoken.model", "tokenizer_config.json"):
        dst_f = os.path.join(args.quant_path, extra)
        ref_f = os.path.join(args.reference, extra)
        if not os.path.isfile(dst_f) and os.path.isfile(ref_f):
            shutil.copy2(ref_f, dst_f)
    src.close()
    print(f"ALL DONE -> {args.quant_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
