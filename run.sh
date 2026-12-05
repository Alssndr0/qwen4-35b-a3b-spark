#!/usr/bin/env bash
# Qwen4-35B-A3B (RadixArk NVFP4) + DFlash2 on ONE DGX Spark, on SGLang: fetch and check the models, then serve an
# OpenAI-compatible API.
#   ./run.sh                     fetch (first run), check, boot, wait until healthy
#   PREPARE_ONLY=1 ./run.sh      fetch and check only; touches no container
#   DRY_RUN=1 ./run.sh           print the docker command; downloads and changes nothing
#   PORT=8000 HOST=127.0.0.1     where the API listens (HOST=0.0.0.0 exposes it on your network)
#   TARGET_DIR=/path DRAFT_DIR=/path   use model copies you already have (same revisions; checked by sha256)
# Needs: docker with the NVIDIA runtime, about 85 GB of disk (45 GB models, 38 GB image), and no other GPU job.
set -euo pipefail
cd "$(dirname "$0")"
K="$(pwd)"

TARGET_REPO=RadixArk/Qwen4-35B-A3B-NVFP4
TARGET_REV=7d83fac3c8f038eebf69d6373e332853fb5001a7      # the revisions measured
DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
IMAGE=lmsysorg/sglang:qwen4-arm64-ee7b5f2@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
NAME="${NAME:-qwen4-35b-a3b}"
SERVED="${SERVED:-qwen4-35b-a3b}"
TARGET_DIR="${TARGET_DIR:-$K/models/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$K/models/Qwen4-35B-A3B-Dflash2}"
mkdir -p models cache/root-cache cache/triton cache/tilelang cache/inductor

# The environment and server flags, exactly as benchmarked (see PATCHES.md for what each switch does).
ENVS=(
  -e SGLANG_DFLASH_HOT_TOKENS=/draftvocab/hot49152_mix.pt
  -e SGLANG_CAMPAIGN_QSA_GATHER=1
  -e SGLANG_CAMPAIGN_DRAFT_FP8=1
  -e 'SGLANG_CAMPAIGN_W8_DENSE=^(?!.*(visual|mtp)).*\.(linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)|self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)|mlp\.shared_expert\.(gate_up_proj|down_proj)|ple\.(key_proj|value_proj)|indexer\.index_qk_proj)$'
  -e SGLANG_CAMPAIGN_W8_FORMAT=int8
  -e SGLANG_CAMPAIGN_W8_LMHEAD=1
  -e SGLANG_CAMPAIGN_HC_W8=1
  -e SGLANG_CAMPAIGN_PUBLISH_EARLY=1
  -e SGLANG_CAMPAIGN_SWA_FAST_PLAN=1
  -e SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES=3
  -e SGLANG_CAMPAIGN_GDN_VERIFY_WARPS=2
  -e SGLANG_CAMPAIGN_HC_CHAIN=1
  -e SGLANG_CAMPAIGN_GEMV_SPLIT_CTAS=0
  -e SGLANG_CAMPAIGN_VL1_TAU=0.11
  -e SGLANG_CAMPAIGN_DRAFT_FC=fp8
  -e SGLANG_CAMPAIGN_DRAFT_FC_MAX_ROWS=64
  -e SGLANG_CAMPAIGN_EG1_GRAPH_B=1
  -e SGLANG_CAMPAIGN_FAST_ALIGN=1
  -e SGLANG_CAMPAIGN_GDN_DEFER_FOLD=1
  -e SGLANG_CAMPAIGN_MOE_WS=1
  -e SGLANG_CAMPAIGN_MS1=1
  -e SGLANG_CAMPAIGN_SMP2=1
  -e SGLANG_CAMPAIGN_SPARSE_VERIFY=1
  -e SGLANG_CAMPAIGN_VL3_MODEL=/vl3/vl3_models.pt
  -e SGLANG_CAMPAIGN_W8_PLAIN=1
)
ARGS=(
  --trust-remote-code
  --tp-size 1
  --mem-fraction-static 0.6
  --max-running-requests 16
  --context-length 131072
  --random-seed 42
  --kv-cache-dtype bf16
  --speculative-algorithm DFLASH
  --speculative-dflash-block-size 8
  --speculative-draft-kv-cache-dtype bf16
  --speculative-use-block-verification
  --reasoning-parser qwen4
  --tool-call-parser qwen4
  --enable-metrics
  --enable-cache-report
  --enable-linear-replayssm-spec
  --hybrid-cache-checkpoints-level 3
  --linear-replayssm-cache-len 32
)

# The changed SGLang files (files/sglang/...) mounted over the image's copies, read-only, plus two data files.
MOUNTS=()
while IFS= read -r f; do
  MOUNTS+=(-v "$K/$f:/sgl-workspace/sglang/python/${f#files/}:ro")
done < <(cd "$K" && find files/sglang -name '*.py' | LC_ALL=C sort)

CMD=(docker run -d --name "$NAME" --gpus all --ipc=host --shm-size 16g --entrypoint python3 -p "$HOST:$PORT:8000"
  -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 "${ENVS[@]}"
  -v "$TARGET_DIR:/models/qwen4:ro" -v "$DRAFT_DIR:/models/dflash2:ro"
  -v "$K/cache/root-cache:/root/.cache" -v "$K/cache/triton:/root/.triton" -v "$K/cache/tilelang:/root/.tilelang"
  -v "$K/cache/inductor:/tmp/torchinductor_root"
  -v "$K/files/data:/draftvocab:ro" -v "$K/files/data/vl3_models.pt:/vl3/vl3_models.pt:ro"
  "${MOUNTS[@]}"
  "$IMAGE" -m sglang.launch_server --model-path /models/qwen4 --speculative-draft-model-path /models/dflash2
  --host 0.0.0.0 --port 8000 --served-model-name "$SERVED" "${ARGS[@]}")
if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi

hf_get() {  # repo revision directory
  docker run --rm -e HF_TOKEN -v "$(dirname "$3"):/dl" --entrypoint python3 "$IMAGE" -c "
from huggingface_hub import snapshot_download; import subprocess
snapshot_download('$1', revision='$2', local_dir='/dl/$(basename "$3")')
subprocess.run(['chown', '-R', '$(id -u):$(id -g)', '/dl/$(basename "$3")'], check=False)"
}
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "· pulling the SGLang image (38 GB)"; docker pull -q "$IMAGE" >/dev/null; }
check() {  # sha256 of every model file against assets.sha256
  local ok=1
  while read -r sum path; do
    case "$path" in
      Qwen4-35B-A3B-NVFP4/*) f="$TARGET_DIR/${path#Qwen4-35B-A3B-NVFP4/}" ;;
      Qwen4-35B-A3B-Dflash2/*) f="$DRAFT_DIR/${path#Qwen4-35B-A3B-Dflash2/}" ;;
    esac
    [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "✗ $path missing or different"; ok=0; }
  done < "$K/assets.sha256"
  [ $ok = 1 ]
}
STAMP="$K/models/.sha256-ok-$(echo "$TARGET_DIR $DRAFT_DIR" | sha256sum | cut -c1-12)"
if [ ! -f "$STAMP" ]; then
  [ -f "$TARGET_DIR/config.json" ] || { echo "· fetching $TARGET_REPO at the measured revision (44 GB, resumable)"; hf_get "$TARGET_REPO" "$TARGET_REV" "$TARGET_DIR"; }
  [ -f "$DRAFT_DIR/config.json" ] || { echo "· fetching $DRAFT_REPO at the measured revision (0.8 GB)"; hf_get "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR"; }
  echo "· checking sha256 (a few minutes)"
  check || { echo "✗ checksum mismatch: delete the bad files and rerun"; exit 1; }
  touch "$STAMP"
fi
[ -z "${PREPARE_ONLY:-}" ] || { echo "· prepared"; exit 0; }

docker rm -f "$NAME" >/dev/null 2>&1 || true
# On the Spark the page cache does not count as free GPU memory, so a full cache would shrink the KV pool.
sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || echo "· could not drop the page cache (no passwordless sudo): if boot fails or the KV pool is small, run: sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'"
"${CMD[@]}" >/dev/null
echo "· booting, about 4 minutes on a warm cache (the first boot compiles kernels for longer); ./view.sh follows the log"
for _ in $(seq 1 360); do
  if ! docker ps -q --filter "name=^$NAME\$" | grep -q .; then
    echo "✗ the server exited during boot. Last lines:"; docker logs --tail 40 "$NAME" 2>&1; exit 1
  fi
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "✓ serving $SERVED at http://$HOST:$PORT/v1"; exit 0
  fi
  sleep 5
done
echo "✗ not healthy after 30 minutes; ./view.sh shows the log"; exit 1
