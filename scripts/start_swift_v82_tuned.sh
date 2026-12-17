#!/usr/bin/env bash
# ALDRISE V8.2 Hybrid Tuned Launcher for Swift-Qwen4-35B-A3B-Abliterated on NVIDIA DGX Spark (GB10 sm_121a)
#
# Architecture:
#   - Inference Engine : Bare-metal ALDRISE V8.2 q4_engine pinned to GB10's 10 Cortex-X925 @ 3.9 GHz P-cores (5-9,15-19)
#   - HTTP / Vision    : FRONTEND=vision (default, GPU-preloaded Qwen4ExpVisionModel + uvloop/httptools + parallel PIL)
#                        or FRONTEND=native (bare-metal C++17 q4_http, text-only 357M tok/s ARMv9 NEON tokenizer)
#   - Weight Integrity : 100% authentic fine-tuned MoE (native NVFP4) + Dense (native FP8) — NO original QTIP sidecars
#   - Verified Reuse   : Bit-identical 0-ULP PCA-32 lm_head (max_diff=0.0) + 128/128 bit-identical 4-bit PLE table
#   - Speculative      : Mathematically lossless 4-specialist DSpark pool + Dual-SAM
#   - Capacity         : 24 concurrent slots, 1,048,576-token VMM FP8 KV cache, 8 GiB prefix archive
set -euo pipefail
ulimit -l unlimited 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true

ALDRISE_DIR=${ALDRISE_DIR:-"$HOME/aldrise-qwen4-spark-v82"}
fail() { echo "ALDRISE-SWIFT-V82: $*" >&2; exit 1; }

ACTION=${1:-start}
PORT=${PORT:-8100}
HOST=${HOST:-127.0.0.1}
RUNTIME_FILE="/tmp/aldrise_swift_v82_${PORT}.pids"
HTTP_CTR="aldrise_v82_http_${PORT}"

if [[ "$ACTION" == "stop" ]]; then
  docker rm -f "$HTTP_CTR" 2>/dev/null || true
  if [[ -f "$RUNTIME_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$RUNTIME_FILE" || true
    [[ -n "${HTTP_PID:-}" ]] && kill "$HTTP_PID" 2>/dev/null || true
    [[ -n "${ENG_PID:-}" ]]  && kill "$ENG_PID" 2>/dev/null || true
    sleep 0.5
    [[ -n "${HTTP_PID:-}" ]] && kill -9 "$HTTP_PID" 2>/dev/null || true
    [[ -n "${ENG_PID:-}" ]]  && kill -9 "$ENG_PID" 2>/dev/null || true
    [[ -n "${RUNTIME_DIR:-}" && -d "${RUNTIME_DIR:-}" ]] && rm -rf "$RUNTIME_DIR" || true
    rm -f "$RUNTIME_FILE"
  fi
  exit 0
fi

FRONTEND=${FRONTEND:-vision}   # vision (multimodal, default) or native (pure text C++17)
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}
MODEL_DIR=${MODEL_DIR:-"$HOME/models/swift-qwen4-abliterated-nvfp4"}
QUANT_CAL=${QUANT_CAL:-"$HOME/.cache/aldrise/v8/quant_cal"}
SERVED_MODEL=${SERVED_MODEL:-Qwen/Qwen4-35B-A3B}
MAX_BATCH=${MAX_BATCH:-24}
MAX_CTX=${MAX_CTX:-1048576}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192}
DENSE_MODE=${DENSE_MODE:-fp8}
KV_DTYPE=${KV_DTYPE:-fp8}
PF_NVFP4_MASK=${PF_NVFP4_MASK:-1}
PF_NVFP4_MIN=${PF_NVFP4_MIN:-2048}
PF_NVFP4_SKIP_EARLY=${PF_NVFP4_SKIP_EARLY:-2}
PF_NVFP4_SKIP_LATE=${PF_NVFP4_SKIP_LATE:-2}
PF_L2_ARENA=${PF_L2_ARENA:-1}
USE_DSPARK=${USE_DSPARK:-1}
USE_PLE_4BIT=${USE_PLE_4BIT:-1}
W10_GDN_PIPE=${W10_GDN_PIPE:-1}
CPUSET=${CPUSET:-"5-9,15-19"}  # GB10 10x Cortex-X925 @ 3.9 GHz P-cores

bin="$ALDRISE_DIR/build"
[[ -x "$bin/q4_engine" && -f "$bin/libdual_sam_v2.so" ]] || fail "Missing build artifacts in $bin"
[[ -d "$MODEL_DIR" && -f "$MODEL_DIR/model.safetensors.index.json" ]] || fail "Missing model dir: $MODEL_DIR"
[[ -d "$QUANT_CAL" ]] || fail "Missing calibration/sidecar dir: $QUANT_CAL"

# Clean stop of any prior instance on this port
"$0" stop
listeners=$(ss -Hlt "sport = :$PORT")
[[ -z $listeners ]] || fail "Port $PORT is already in use"

runtime=$(mktemp -d /dev/shm/aldrise-swift-v82.XXXXXXXX)
sock="$runtime/engine.sock"
cp "$QUANT_CAL/q4_lt_algos_sm121.bin" "$runtime/"

export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

set -a
# Memory, KV, Prefix Cache & Coalescing
Q4_VMM_KV=1
Q4_RAGGED_SHORT_PF=${RAGGED_SHORT_PF:-1}
Q4_BURST_WAIT_MS=${BURST_WAIT_MS:-12}
Q4_BURST_NEXT_MS=${BURST_NEXT_MS:-4}
Q4_ARCHIVE_MAX_MB=${ARCHIVE_MAX_MB:-8192}
Q4_SKIP_MISS_ARCHIVE=1
Q4_PREFIX_SHARE_SNAPS=1
Q4_PF_POST_SNAP=1
Q4_PF_SNAP_TAIL=256
# Prose & Concurrency Speculative Tuning (Pass B Pareto optimum)
Q4_PROSE_MAX_M=${PROSE_MAX_M:-8}
Q4_PROSE_BS=${PROSE_BS:-0}
Q4_STOCH_BS=${STOCH_BS:-0}
Q4_THINK_BS=${THINK_BS:-16}
Q4_PCTREE=${PCTREE:-0}
Q4_VL1_TAU=${VL1_TAU:-0}
Q4_BATCH8_MB=${BATCH8_MB:-4}
Q4_BATCH4_MB=${BATCH4_MB:-6}
Q4_CONF_M=${CONF_M:-1}
# High-Throughput Prefill Kernels (Native NVFP4 MoE + Interior NVFP4 GDN QKVZ)
Q4_PF_PRECAPTURE=1
Q4_PF_PRECAPTURE_REBAL=1
Q4_PF_WARM=1
Q4_PREFILL_GRAPH_LAST=1
Q4_PF_SKIP_L39_TAIL=1
Q4_PF_PRUNE_HC_ACT=1
Q4_PF_PRUNE_XBUF=3
Q4_PF_I8_H=1
Q4_PF_MOE_EQ4=1
Q4_PF_L2_PIN_HN=6
Q4_PF_L2_ARENA=$PF_L2_ARENA
Q4_PF_DISAGG_MACRO=$PREFILL_CHUNK
Q4_DISAGG_MIN_M=128
Q4_DISAGG_NVFP4_PF=1
Q4_MXF4_PF_TILE=128
Q4_PF_NVFP4_MASK=$PF_NVFP4_MASK
Q4_PF_NVFP4_MIN=$PF_NVFP4_MIN
Q4_PF_NVFP4_SKIP_EARLY=$PF_NVFP4_SKIP_EARLY
Q4_PF_NVFP4_SKIP_LATE=$PF_NVFP4_SKIP_LATE
Q4_W22_ORDERED_PF=2
Q4_W22_ORDERED_QSA=1
Q4_ASYNC_PF_SH=1
Q4_ATTN_SPLIT_PV=1
Q4_BATCH_MK_MMA=1
Q4_BF16_QSA_UNION_TC=1
Q4_DEC_BF16_QSA_UNION_TC=1
Q4_DEC_HAD64_ONCE=1
Q4_HC_COMB_MR=1
Q4_HC_COMB_U4=1
Q4_HC_RING_TILE=768
Q4_QSA_BLK16_POOL=1
Q4_QSA_BLK8_POOL=1
Q4_QSA_U16=1
Q4_V58_FP8_DEC=1
Q4_WY_CHUNKS=6
Q4_WY_RING_NORM=1
Q4_WY_RING_SLAB=1
Q4_WY_SKIP_DEAD_FP8=1
Q4_WY_STREAM_QKVZ=1
# Wave 5..15 QTIP-Independent Fused Kernels
Q4_W5_HC_MR=1
Q4_W5_HC_WUP=2
Q4_W5_NORM=1
Q4_W5_WY=1
Q4_W6_HC=1
Q4_W6_I8=1
Q4_W6_QSA=2
Q4_W6_SAM=1
Q4_W7_RTE=1
Q4_W7_S2=4
Q4_W8_BA_FP8=1
Q4_W8_BEAM=1
Q4_W8_RTR=1
Q4_W8_S2=1
Q4_W8_STABLE=1
Q4_W8_TREE=1
Q4_W8_TREEWY32=1
Q4_W8_WUP=2
Q4_W9_BF16_QSA_EXACT_TC=1
Q4_W9_DRAFT_FAST=1
Q4_W9_DROP_HN=1
Q4_W9_GDN=17
Q4_W9_HC_FUSED=1
Q4_W9_INTERIOR=1
Q4_W9_LM_CERT_FAST=1
Q4_W9_MOE=3
Q4_W10_GDN=3
Q4_W10_GDN_DEC=1
Q4_W10_GDN_INPUT=1
Q4_W10_GDN_PIPE=$W10_GDN_PIPE
Q4_W10_INDEX=1
Q4_W10_S1=2
Q4_W10_S2=1
Q4_W11_HC=4
Q4_W11_HC32=1
Q4_W11_INDEX=1
Q4_W11_QSA=2
Q4_W11_ROPE=1
Q4_W11_S2=1
Q4_W11_SHARED=4096
Q4_W11_SHARED_OVERLAP=1
Q4_W11_STABLE=1
Q4_W12_DEC_HC=1
Q4_W12_GDN=2
Q4_W12_LINEAR_ATTN=1
Q4_W12_LINEAR_HC=1
Q4_W12_LINEAR_SHARED=1
Q4_W12_LM_WIDE=1
Q4_W13_PLE=1
Q4_W13_RTE=3
Q4_W13_TAIL=1
Q4_W14_GDN=2
Q4_W14_INDEX=1
Q4_W14_ROPE=1
Q4_W15_SHARED=1
# Certified 0-ULP PCA-32 LM Head (verified bit-identical lm_head)
Q4_LM_CERT_FP8=1
Q4_LM_CERT_FUSED=1
Q4_LM_CERT_PATH_ONLY=1
Q4_LM_CERT_RAD_MULT=1.05
Q4_LM_CERT_STRICT_FULL=1
# V8.2 GPU-Fused DSpark Shortlist & Beam Tree
Q4_W82_FUSED_SHORTLIST=1
Q4_DSPARK_CODE_VSUB=98304
Q4_DSPARK_DYN_SWAP=1
Q4_DSPARK_POOL_LOG=1
Q4_DSPARK_SHORTLIST=256
Q4_DSPARK_THINK_VSUB=98304
Q4_V8_BEAM_KERNEL=1
Q4_V8_BEAM_TREE=1
Q4_V8_WY_MASK=31
# Explicitly disable QTIP-only features
Q4_QTIP_SHARED=0
Q4_TOP12_EQ4=0
Q4_RC20_FP8_QSA=0
Q4_W11_LEAF_PRUNE=0
Q4_W16_WIDE=0
set +a

eng_args=(
  --model "$MODEL_DIR" --cache-dir "$runtime" --tp 1 --threads 10
  --max-ctx "$MAX_CTX" --max-batch "$MAX_BATCH" --prefill-chunk "$PREFILL_CHUNK"
  --dense-mode "$DENSE_MODE" --gdn-treewy --disagg-nvfp4-prefill
  --moe-decode-topk 8 --prefix-cache --kv-dtype "$KV_DTYPE"
  --lm-cert-pca32 "$QUANT_CAL/q4_lm_cert_pca32.bin"
  --judge-max-bridges 0 --l2-pin --cuda-graph --rsm standard
  --no-auto-0tv --temp 0
  --ipc-sock "$sock"
)
if [[ "$USE_PLE_4BIT" == "1" ]]; then
  eng_args+=(--ple-4bit "$QUANT_CAL/q4_ple_4bit_tp1.bin")
fi
if [[ "$USE_DSPARK" == "1" ]]; then
  cpp="$QUANT_CAL/aldrise_q4_dspark24_v20_deep_98k_q3"
  web="$QUANT_CAL/aldrise_q4_dspark24_v20_webpy_98k_q3"
  text="$QUANT_CAL/aldrise_q4_dspark24_v20_think_98k_q3"
  go="$QUANT_CAL/aldrise_q4_dspark24_v20_go_98k_q3"
  eng_args+=(
    --dspark16-3bit --dspark-bs 24 --tree-mode dtfork --v8-tree-fill 1 --draft-temp-cap 0.55
    --dspark16-dir "$cpp" --dspark-2pass 0
    --dspark-pool "cpp=$cpp,web=$web,py=$web,prose=$text,go=$go" --tree-m 16
    --sam-lib "$bin/libdual_sam_v2.so" --sam-bypass-m 160 --sam-min-match 9
    --template-sam-corpus "$QUANT_CAL/q4_slot_sam_corpus_v4_clean.ssam3"
    --sam-graft-min-match 3 --template-sam-bypass-run 10 --template-sam-bypass-m 24
  )
fi

# GB10 Linux 7.0 cold-boot safety: prefault mmap-loaded sidecars before cudaMemcpy(H2D)
cat "$QUANT_CAL/q4_lm_cert_pca32.bin" "$QUANT_CAL/q4_ple_4bit_tp1.bin" >/dev/null 2>&1 || true

nohup taskset -c "$CPUSET" "$bin/q4_engine" "${eng_args[@]}" \
  </dev/null >"$runtime/engine.log" 2>&1 &
ENG_PID=$!

for ((n=0; n<600; n++)); do
  kill -0 "$ENG_PID" 2>/dev/null || { tail -n 50 "$runtime/engine.log" >&2; rm -rf "$runtime"; fail "q4_engine exited"; }
  [[ -S "$sock" ]] && break
  sleep 0.5
done
[[ -S "$sock" ]] || { kill "$ENG_PID" 2>/dev/null || true; fail "q4_engine socket timeout"; }

HTTP_PID=""
if [[ "$FRONTEND" == "vision" ]]; then
  docker run -d --name "$HTTP_CTR" \
    --pull=never --network host --ipc host --gpus all --init \
    --cpuset-cpus "$CPUSET" --ulimit nofile=65536:65536 \
    -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e Q4_REQUIRE_VISION_GPU=1 -e Q4_PRELOAD_VISION=1 \
    -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib \
    -v "$MODEL_DIR:/hf:ro" -v "$runtime:$runtime" -v "$ALDRISE_DIR/server:/server:ro" \
    --entrypoint "" "$IMAGE" python3 -Bu /server/server_ipc.py \
    --ipc-sock "$sock" --tokenizer /hf --preload-vision --max-ctx "$MAX_CTX" \
    --served-model-name "$SERVED_MODEL" --default-rsm standard --max-batch "$MAX_BATCH" \
    --host "$HOST" --port "$PORT" >/dev/null
else
  nohup taskset -c "$CPUSET" "$bin/q4_http" \
    --ipc-sock "$sock" --tokenizer "$MODEL_DIR" --max-ctx "$MAX_CTX" \
    --served-model-name "$SERVED_MODEL" --default-rsm standard --max-batch "$MAX_BATCH" \
    --host "$HOST" --port "$PORT" \
    </dev/null >"$runtime/http.log" 2>&1 &
  HTTP_PID=$!
fi

cat > "$RUNTIME_FILE" <<PIDEOF
ENG_PID=$ENG_PID
HTTP_PID=$HTTP_PID
RUNTIME_DIR=$runtime
FRONTEND=$FRONTEND
PIDEOF

probe=$HOST; [[ $HOST == 0.0.0.0 ]] && probe=127.0.0.1
for ((n=0; n<180; n++)); do
  kill -0 "$ENG_PID" 2>/dev/null || { tail -n 40 "$runtime/engine.log" >&2; fail "q4_engine exited"; }
  if [[ "$FRONTEND" == "vision" ]]; then
    [[ $(docker inspect -f '{{.State.Running}}' "$HTTP_CTR" 2>/dev/null || echo false) == true ]] || { docker logs --tail 40 "$HTTP_CTR" >&2; fail "vision http exited"; }
  else
    kill -0 "$HTTP_PID" 2>/dev/null || { tail -n 40 "$runtime/http.log" >&2; fail "q4_http exited"; }
  fi
  if curl --noproxy '*' -fsS --max-time 3 "http://$probe:$PORT/health" 2>/dev/null; then
    echo
    # Evict read-only weight file pages from Linux page cache to reclaim UMA headroom on GB10
    python3 -IB - "$MODEL_DIR" "$QUANT_CAL" <<'PY' || true
import glob, os, sys
targets = sorted(glob.glob(os.path.join(sys.argv[1], "model-*.safetensors")))
for name in ["q4_ple_4bit_tp1.bin", "q4_lm_cert_pca32.bin", "q4_lt_algos_sm121.bin", "q4_slot_sam_corpus_v4_clean.ssam3"]:
    targets.append(os.path.join(sys.argv[2], name))
for fp in targets:
    if os.path.isfile(fp):
        try:
            fd = os.open(fp, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
print(f"Evicted page cache for {len(targets)} files")
PY
    echo "ALDRISE-SWIFT-V82 ($FRONTEND) ready at http://$probe:$PORT/v1 (batch=$MAX_BATCH ctx=$MAX_CTX chunk=$PREFILL_CHUNK dense=$DENSE_MODE)"
    exit 0
  fi
  sleep 0.5
done
fail "HTTP readiness timeout"
