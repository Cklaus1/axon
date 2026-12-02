#!/usr/bin/env bash
# Deploy inclusionAI/Realtime-Venus (Omni 9B or Audio 9B) with Fusen <delegate>
# Bridge integration on:
#   - megapc-wsl: NVIDIA GeForce RTX 5090 (32 GB VRAM)
#   - GCP g4-standard-48: NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)
#
# HARD SAFETY GUARANTEE:
#   This script NEVER stops, kills, or restarts Op's protected services
#   (vllm, ollama, chatterbox, whisper-sidecar). If any protected service is
#   active or free VRAM is insufficient, deployment halts safely unless
#   --acknowledge-vram-conflict is explicitly provided.

set -euo pipefail

MODEL_VARIANT="omni"
PRECISION="bf16"
FUSEN_BRIDGE="http://100.83.207.2:18497"
VENUS_HOST="0.0.0.0"
VENUS_PORT="18500"
VENV_DIR="${HOME}/.venvs/realtime-venus"
CACHE_DIR="${HF_HOME:-${HOME}/.cache/huggingface}"
WORKDIR="${HOME}/realtime-venus"
DRY_RUN=0
CHECK_VRAM_ONLY=0
ACK_VRAM_CONFLICT=0

PROTECTED_SERVICES=("vllm" "ollama" "chatterbox" "whisper-sidecar")

usage() {
  cat <<'EOF'
Usage: venus_rtx5090_deploy.sh [OPTIONS]

Deploy inclusionAI/Realtime-Venus (9B) wired to the Axon Fusen <delegate> Bridge (:18497).

Options:
  --model omni|audio              Model variant (default: omni)
                                    omni  -> inclusionAI/Realtime-Venus-Omni (9B, audio+video)
                                    audio -> inclusionAI/Realtime-Venus-Audio (9B, audio-only)
  --precision bf16|fp8            Weight precision (default: bf16)
                                    bf16  -> ~19-22 GB VRAM (recommended on RTX PRO 6000 96 GB,
                                             or dedicated RTX 5090 32 GB)
                                    fp8   -> ~10-12 GB VRAM (recommended when sharing RTX 5090)
  --fusen-bridge URL              Venus->Fusen bridge URL
                                    (default: http://100.83.207.2:18497)
  --host ADDR                     Bind address for Realtime-Venus server (default: 0.0.0.0)
  --port PORT                     Listen port for Realtime-Venus server (default: 18500)
  --venv DIR                      Python venv path (default: ~/.venvs/realtime-venus)
  --cache-dir DIR                 HuggingFace cache dir (default: ~/.cache/huggingface)
  --workdir DIR                   Working directory for Realtime-Venus checkout/config
                                    (default: ~/realtime-venus)
  --check-vram                    Inspect GPU VRAM & Op's protected services, print budget
                                    report, and exit without installing or starting anything
  --dry-run                       Validate environment, VRAM, protected services, and bridge
                                    connectivity; print exact deployment commands only
  --acknowledge-vram-conflict     Acknowledge active protected services / tight VRAM on RTX 5090
                                    (NOTE: still NEVER stops or touches Op's services)
  -h, --help                      Show this help message

VRAM Budgets:
  Precision   Min VRAM   Recommended   RTX 5090 (32 GB)             GCP RTX PRO 6000 (96 GB)
  ---------   --------   -----------   --------------------------   ------------------------
  bf16        19 GB      22 GB         Dedicated GPU recommended    0 conflicts (~74 GB free)
  fp8         10 GB      12 GB         Can coexist if >=12 GB free  0 conflicts (~84 GB free)

Examples:
  ./venus_rtx5090_deploy.sh --check-vram
  ./venus_rtx5090_deploy.sh --model omni --precision fp8 --fusen-bridge http://100.83.207.2:18497 --dry-run
  ./venus_rtx5090_deploy.sh --model omni --precision bf16 --fusen-bridge http://100.83.207.2:18497
EOF
}

log()  { printf '[venus-deploy] %s\n' "$*"; }
warn() { printf '[venus-deploy][WARN] %s\n' "$*" >&2; }
err()  { printf '[venus-deploy][ERROR] %s\n' "$*" >&2; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || { err "--model requires an argument (omni|audio)"; exit 2; }
      MODEL_VARIANT="$2"
      shift 2
      ;;
    --precision)
      [[ $# -ge 2 ]] || { err "--precision requires an argument (bf16|fp8)"; exit 2; }
      PRECISION="$2"
      shift 2
      ;;
    --fusen-bridge)
      [[ $# -ge 2 ]] || { err "--fusen-bridge requires a URL"; exit 2; }
      FUSEN_BRIDGE="$2"
      shift 2
      ;;
    --host)
      [[ $# -ge 2 ]] || { err "--host requires an address"; exit 2; }
      VENUS_HOST="$2"
      shift 2
      ;;
    --port)
      [[ $# -ge 2 ]] || { err "--port requires a port number"; exit 2; }
      VENUS_PORT="$2"
      shift 2
      ;;
    --venv)
      [[ $# -ge 2 ]] || { err "--venv requires a path"; exit 2; }
      VENV_DIR="$2"
      shift 2
      ;;
    --cache-dir)
      [[ $# -ge 2 ]] || { err "--cache-dir requires a path"; exit 2; }
      CACHE_DIR="$2"
      shift 2
      ;;
    --workdir)
      [[ $# -ge 2 ]] || { err "--workdir requires a path"; exit 2; }
      WORKDIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --check-vram)
      CHECK_VRAM_ONLY=1
      shift
      ;;
    --acknowledge-vram-conflict)
      ACK_VRAM_CONFLICT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      err "Unknown argument: $1"
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODEL_VARIANT" in
  omni)
    HF_MODEL_ID="inclusionAI/Realtime-Venus-Omni"
    MODEL_DESC="Realtime-Venus-Omni (9B full-duplex audio+video)"
    ;;
  audio)
    HF_MODEL_ID="inclusionAI/Realtime-Venus-Audio"
    MODEL_DESC="Realtime-Venus-Audio (9B full-duplex audio)"
    ;;
  *)
    err "Invalid --model '${MODEL_VARIANT}'. Must be 'omni' or 'audio'."
    exit 2
    ;;
esac

case "$PRECISION" in
  bf16)
    REQUIRED_MIN_MIB=19456   # ~19 GB
    REQUIRED_REC_MIB=22528   # ~22 GB
    PRECISION_LABEL="BF16 (~19-22 GB VRAM)"
    DTYPE_ARG="bfloat16"
    QUANT_ARG="none"
    ;;
  fp8)
    REQUIRED_MIN_MIB=10240   # ~10 GB
    REQUIRED_REC_MIB=12288   # ~12 GB
    PRECISION_LABEL="FP8 (~10-12 GB VRAM)"
    DTYPE_ARG="bfloat16"
    QUANT_ARG="fp8"
    ;;
  *)
    err "Invalid --precision '${PRECISION}'. Must be 'bf16' or 'fp8'."
    exit 2
    ;;
esac

# ---------------------------------------------------------------------------
# 1. Inspect GPU & Free VRAM (read-only)
# ---------------------------------------------------------------------------
GPU_DETECTED=0
GPU_NAME="unknown"
GPU_TOTAL_MIB=0
GPU_USED_MIB=0
GPU_FREE_MIB=0
GPU_PROFILE="unknown"
BEST_GPU_IDX="0"

inspect_gpus() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "nvidia-smi not found on this host (no local NVIDIA GPU detected)."
    return 0
  fi

  local csv
  csv="$(nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -z "$csv" ]]; then
    warn "nvidia-smi returned no GPU rows."
    return 0
  fi

  GPU_DETECTED=1
  log "Detected NVIDIA GPUs:"
  local line idx name total used free
  while IFS=',' read -r idx name total used free; do
    idx="$(echo "$idx" | xargs)"
    name="$(echo "$name" | xargs)"
    total="$(echo "$total" | xargs)"
    used="$(echo "$used" | xargs)"
    free="$(echo "$free" | xargs)"
    printf '  GPU %s: %s | total=%s MiB | used=%s MiB | free=%s MiB\n' \
      "$idx" "$name" "$total" "$used" "$free"

    if [[ "$free" =~ ^[0-9]+$ ]] && (( free > GPU_FREE_MIB )); then
      BEST_GPU_IDX="$idx"
      GPU_NAME="$name"
      GPU_TOTAL_MIB="$total"
      GPU_USED_MIB="$used"
      GPU_FREE_MIB="$free"
    fi
  done <<< "$csv"

  if [[ "$GPU_NAME" == *"6000"* ]] || (( GPU_TOTAL_MIB >= 80000 )); then
    GPU_PROFILE="rtx-pro-6000-96gb"
  elif [[ "$GPU_NAME" == *"5090"* ]] || (( GPU_TOTAL_MIB >= 30000 && GPU_TOTAL_MIB < 40000 )); then
    GPU_PROFILE="rtx-5090-32gb"
  else
    GPU_PROFILE="other-gpu"
  fi
}

# ---------------------------------------------------------------------------
# 2. Detect Op's Protected Services (read-only; NEVER stops or restarts them)
# ---------------------------------------------------------------------------
ACTIVE_PROTECTED=()

detect_protected_services() {
  local svc
  for svc in "${PROTECTED_SERVICES[@]}"; do
    local found=0
    if command -v pgrep >/dev/null 2>&1; then
      if pgrep -fi "(^|/|\s)${svc}(\s|$|-)" >/dev/null 2>&1; then
        found=1
      fi
    else
      if ps aux 2>/dev/null | grep -iE "(^|/|[[:space:]])${svc}([[:space:]]|$|-)" | grep -v grep >/dev/null 2>&1; then
        found=1
      fi
    fi

    if (( found == 0 )) && command -v systemctl >/dev/null 2>&1; then
      if systemctl is-active --quiet "${svc}.service" 2>/dev/null; then
        found=1
      fi
    fi

    if (( found == 1 )); then
      ACTIVE_PROTECTED+=("$svc")
    fi
  done
}

# ---------------------------------------------------------------------------
# 3. Evaluate Safety Guard & VRAM Budget
# ---------------------------------------------------------------------------
inspect_gpus
detect_protected_services

log "Target model:      ${MODEL_DESC} (${HF_MODEL_ID})"
log "Target precision:  ${PRECISION_LABEL}"
log "Fusen bridge URL:  ${FUSEN_BRIDGE}"
log "Required VRAM:     min=${REQUIRED_MIN_MIB} MiB (~$((REQUIRED_MIN_MIB/1024)) GB), rec=${REQUIRED_REC_MIB} MiB (~$((REQUIRED_REC_MIB/1024)) GB)"

if (( GPU_DETECTED == 1 )); then
  log "Best candidate:    GPU ${BEST_GPU_IDX} (${GPU_NAME}, profile=${GPU_PROFILE}, free=${GPU_FREE_MIB} MiB / total=${GPU_TOTAL_MIB} MiB)"
fi

if (( ${#ACTIVE_PROTECTED[@]} > 0 )); then
  warn "Op's protected services detected running: ${ACTIVE_PROTECTED[*]}"
  warn "HARD SAFETY RULE: This script will NEVER stop, kill, or restart these services."
else
  log "Protected services check: none of (${PROTECTED_SERVICES[*]}) currently running on this host."
fi

VRAM_CONFLICT=0
CONFLICT_REASONS=()

if (( GPU_DETECTED == 1 )); then
  if (( GPU_FREE_MIB < REQUIRED_MIN_MIB )); then
    VRAM_CONFLICT=1
    CONFLICT_REASONS+=("Free VRAM (${GPU_FREE_MIB} MiB) is below minimum required (${REQUIRED_MIN_MIB} MiB) for ${PRECISION}.")
  fi
fi

if (( ${#ACTIVE_PROTECTED[@]} > 0 )); then
  VRAM_CONFLICT=1
  CONFLICT_REASONS+=("Protected Op voice/LLM services are active on this host (${ACTIVE_PROTECTED[*]}).")
fi

# Print explicit recommendations
if [[ "$GPU_PROFILE" == "rtx-pro-6000-96gb" ]]; then
  log "Recommendation:    RTX PRO 6000 (96 GB) detected -> BF16 (~19-22 GB) or FP8 (~10-12 GB) fits with 0 VRAM conflicts (ideal on GCP RTX PRO 6000)."
elif [[ "$GPU_PROFILE" == "rtx-5090-32gb" ]]; then
  log "Recommendation:    RTX 5090 (32 GB) detected -> BF16 needs ~19-22 GB (dedicated), FP8 needs ~10-12 GB."
  log "                   For zero conflicts with Op's services on megapc-wsl, use GCP RTX PRO 6000 (96 GB) via gcp_rtx6000_join.sh."
else
  log "VRAM guidance:     RTX 5090 (32 GB) -> ~19-22 GB BF16 / ~10-12 GB FP8; GCP RTX PRO 6000 (96 GB) -> 0 conflicts."
fi

# Check Fusen delegate bridge health (read-only)
check_bridge_health() {
  if ! command -v curl >/dev/null 2>&1; then
    warn "curl not found; skipping live check of ${FUSEN_BRIDGE}/healthz"
    return 0
  fi
  local resp
  if resp="$(curl -fsS --max-time 3 "${FUSEN_BRIDGE%/}/healthz" 2>/dev/null)"; then
    log "Fusen delegate bridge healthy: ${FUSEN_BRIDGE%/}/healthz -> ${resp}"
  else
    warn "Fusen delegate bridge not reachable at ${FUSEN_BRIDGE%/}/healthz (start axon-venus-delegate.service on gpumaster :18497)."
  fi
}

check_bridge_health

if (( CHECK_VRAM_ONLY == 1 )); then
  if (( VRAM_CONFLICT == 1 )); then
    warn "VRAM/service conflict summary:"
    for r in "${CONFLICT_REASONS[@]}"; do
      warn "  - $r"
    done
    log "Check complete (--check-vram): conflict detected; no changes were made."
    exit 0
  fi
  log "Check complete (--check-vram): VRAM and safety checks passed."
  exit 0
fi

# Enforce Hard Safety Guard before any install/launch
if (( VRAM_CONFLICT == 1 )) && (( ACK_VRAM_CONFLICT == 0 )); then
  err "SAFETY GUARD REFUSED DEPLOYMENT (no services were touched):"
  for r in "${CONFLICT_REASONS[@]}"; do
    err "  - $r"
  done
  err "Safe alternatives:"
  err "  1. Retry with --precision fp8 (~10-12 GB VRAM) if >=12 GB is free on RTX 5090."
  err "  2. Deploy on GCP RTX PRO 6000 (96 GB VRAM, 0 conflicts with megapc-wsl): ./gcp_rtx6000_join.sh create-vm"
  err "  3. If you explicitly accept shared-VRAM risk (without stopping Op's services), re-run with --acknowledge-vram-conflict."
  if (( DRY_RUN == 1 )); then
    warn "Dry-run mode: would have exited non-zero here without --acknowledge-vram-conflict."
  else
    exit 3
  fi
fi

# ---------------------------------------------------------------------------
# 4. Deployment & Launch Plan
# ---------------------------------------------------------------------------
run_cmd() {
  if (( DRY_RUN == 1 )); then
    printf '[dry-run] %s\n' "$*"
  else
    log "Running: $*"
    eval "$@"
  fi
}

ENV_FILE="${WORKDIR}/venus_fusen.env"
LAUNCH_SCRIPT="${WORKDIR}/launch_venus_server.sh"

log "Preparing Realtime-Venus deployment in ${WORKDIR}..."
run_cmd "mkdir -p \"${WORKDIR}\" \"${CACHE_DIR}\""

if (( DRY_RUN == 1 )); then
  printf '[dry-run] Create virtualenv at %s and install PyTorch (CUDA 12.8 / Blackwell sm_120) + transformers + accelerate + websockets + soundfile + huggingface_hub\n' "${VENV_DIR}"
  printf '[dry-run] Write environment file %s:\n' "${ENV_FILE}"
  cat <<EOF
  CUDA_VISIBLE_DEVICES=${BEST_GPU_IDX}
  HF_HOME=${CACHE_DIR}
  VENUS_MODEL_ID=${HF_MODEL_ID}
  VENUS_MODEL_VARIANT=${MODEL_VARIANT}
  VENUS_PRECISION=${PRECISION}
  VENUS_DTYPE=${DTYPE_ARG}
  VENUS_QUANTIZATION=${QUANT_ARG}
  VENUS_HOST=${VENUS_HOST}
  VENUS_PORT=${VENUS_PORT}
  VENUS_DELEGATE_ENABLED=1
  VENUS_FUSEN_BRIDGE_URL=${FUSEN_BRIDGE}
EOF
  printf '[dry-run] Download model weights via huggingface-cli download %s --cache-dir %s\n' "${HF_MODEL_ID}" "${CACHE_DIR}"
  printf '[dry-run] Launch Realtime-Venus server on http://%s:%s wired to %s\n' "${VENUS_HOST}" "${VENUS_PORT}" "${FUSEN_BRIDGE}"
  log "Dry-run complete. No system changes were made."
  exit 0
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip wheel setuptools
# Blackwell (RTX 5090 / RTX PRO 6000, sm_120) requires PyTorch >= 2.7 with CUDA 12.8
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install --upgrade "transformers>=4.51.0" accelerate huggingface_hub safetensors websockets aiohttp soundfile einops

if [[ "${PRECISION}" == "fp8" ]]; then
  pip install --upgrade torchao || warn "torchao unavailable; falling back to transformers native fp8 loader."
fi

cat > "${ENV_FILE}" <<EOF
export CUDA_VISIBLE_DEVICES="${BEST_GPU_IDX}"
export HF_HOME="${CACHE_DIR}"
export VENUS_MODEL_ID="${HF_MODEL_ID}"
export VENUS_MODEL_VARIANT="${MODEL_VARIANT}"
export VENUS_PRECISION="${PRECISION}"
export VENUS_DTYPE="${DTYPE_ARG}"
export VENUS_QUANTIZATION="${QUANT_ARG}"
export VENUS_HOST="${VENUS_HOST}"
export VENUS_PORT="${VENUS_PORT}"
export VENUS_DELEGATE_ENABLED="1"
export VENUS_FUSEN_BRIDGE_URL="${FUSEN_BRIDGE}"
EOF

log "Prefetching ${HF_MODEL_ID} into ${CACHE_DIR}..."
huggingface-cli download "${HF_MODEL_ID}" --cache-dir "${CACHE_DIR}"

cat > "${LAUNCH_SCRIPT}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/venus_fusen.env"
# shellcheck disable=SC1091
source "${VENUS_VENV_DIR:-${HOME}/.venvs/realtime-venus}/bin/activate"

echo "[realtime-venus] Starting ${VENUS_MODEL_ID} (${VENUS_PRECISION}) on ${VENUS_HOST}:${VENUS_PORT}"
echo "[realtime-venus] Delegating <delegate> tags asynchronously to ${VENUS_FUSEN_BRIDGE_URL}"

if [[ -d "${SCRIPT_DIR}/Realtime-Venus" && -f "${SCRIPT_DIR}/Realtime-Venus/server.py" ]]; then
  exec python3 "${SCRIPT_DIR}/Realtime-Venus/server.py" \
    --model-path "${VENUS_MODEL_ID}" \
    --host "${VENUS_HOST}" \
    --port "${VENUS_PORT}" \
    --dtype "${VENUS_DTYPE}"
else
  echo "[realtime-venus] Clone the official Realtime-Venus runtime into ${SCRIPT_DIR}/Realtime-Venus"
  echo "[realtime-venus] or wire your WebRTC/WebSocket runner to POST ${VENUS_FUSEN_BRIDGE_URL}/v1/venus/stream_parse"
  exit 0
fi
EOF
chmod +x "${LAUNCH_SCRIPT}"

log "Deployment artifacts prepared:"
log "  Env file:      ${ENV_FILE}"
log "  Launch script: ${LAUNCH_SCRIPT}"
log "  Bridge URL:    ${FUSEN_BRIDGE}"
log "Done. Start with: ${LAUNCH_SCRIPT}"
