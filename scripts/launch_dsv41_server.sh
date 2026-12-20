#!/usr/bin/env bash
# Unified Production & Evaluation Server Launcher for DeepSeek-V4.1-Flash on 8x NVIDIA CMP 170HX.
#
# Supports:
#   - Quantization flavors (`--quant-flavor`):
#       * `hyb6mx`     : 1017 hybrid 6x native MXFP4 + 34x FITQ-3.0bpw SyAv (cb=5) + exact FP8 (~3.19 bpw)
#       * `fitq`       : 1017 hybrid 40x FITQ-3.0bpw SyAv (cb=5) + exact FP8 (~3.00 bpw)
#       * `exl3`       : 1017 hybrid 40x EXL3-2.9bpw (cb=2) + exact FP8 (~2.90 bpw)
#       * `mxfp4-1214` : Official 1214 40x native MXFP4 + FP8 + SSD Engram (~4.25 bpw, 2.41M KV @ 131K)
#   - Serving modes (explicitly choose `--stock` OR `--adapter-dir <path>`):
#       * `--stock`                         : Unmodified base weights (PP=20,20, APC on, zero plugin overhead)
#       * `--adapter-dir <dir> --t1-only`   : Single-pass T=1 SFT/Step-RPO (e.g. DeepSeek-V4.1-Flash-1017-RE)
#                                             with zero-overhead BF16 weight folding (`DSV41_LOOP_T1_FOLD=1`),
#                                             PP=20,20, full CUDA graphs, and prefix caching enabled
#       * `--adapter-dir <dir> --depth <T>` : Recurrent loop serving (T=1..3, PP=24,16), plus optional
#                                             `--dynamic-loop` per-request T=0..3 OpenAI protocol control
#   - 1214 zero-copy overlays:
#       * `--s4b-drafter` / `--stock-drafter` : Toggle S4b unified DSpark drafter overlay (default: enabled)
#       * `--ou-overlay`  / `--piecrust`      : Toggle OpenUncensored FP8 weight overlay
#   - Kernel dispatch:
#       * `--deepinfer-graft` / `--no-deepinfer-graft` : Toggle SM-count-agnostic (70-108 SM) DeepInfer-SM80
#                                                        v0.2 prefill graft (`VLLM_DEEPINFER_GRAFT=1|0`, default 0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_ROOT="${RECIPE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

ACTION="start"
ADAPTER_DIR=""
STOCK_MODE=0
DEPTH=""
OMEGA="0.0"
ADAPTIVE_K_JSON=""
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
CONTAINER="${CONTAINER_NAME:-dsv41-server}"
MODELS_ROOT="${MODELS_ROOT:-${RECIPE_ROOT}/models}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv41-flash}"
MAX_LEN="${MAX_LEN:-131072}"
MAX_SEQS="${MAX_SEQS:-32}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
VLLM_CMP_GPU_UTIL="${VLLM_CMP_GPU_UTIL:-0.90}"
PP_SPLIT=""
LORA_DTYPE="${LORA_DTYPE:-bf16}"
CUDAGRAPH="${CUDAGRAPH:-1}"
DSPARK="${DSPARK:-1}"
BOUNDED_REPLAY="${BOUNDED_REPLAY:-1}"
TRITON_OPS="${TRITON_OPS:-1}"
TURBO="${TURBO:-1}"
SPLITKV="${SPLITKV:-1}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_POWER_CHECK="${SKIP_POWER_CHECK:-0}"
VERIFY_LOG_FILE=""
QUANT_FLAVOR="${QUANT_FLAVOR:-hyb6mx}"
S4B_DRAFTER="${S4B_DRAFTER:-1}"
OU_OVERLAY="${OU_OVERLAY:-0}"
DYNAMIC_LOOP="${DYNAMIC_LOOP:-0}"
DEFAULT_LOOP_DEPTH=""
EFFORT_AUTO="${EFFORT_AUTO:-0}"
T1_ONLY="${T1_ONLY:-0}"
T1_FOLD="${T1_FOLD:-1}"
DEEPINFER_GRAFT="${VLLM_DEEPINFER_GRAFT:-0}"

# Locked safety invariant: never fold coda weights into shared base blocks during multi-pass loop serving
LOCKED_FOLD_CODA=0

IMAGE="${IMAGE:-ghcr.io/morrowmake/vllm-cmp170hx@sha256:32ae8b0e91a6264ba5cd20978d1a44460a8a5a2464641f377987414aa35071e2}"
FITQ_SHARDS_HOST="${FITQ_SHARDS_HOST:-/mnt/nvme_data/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw}"
NVME_MODELS_1214="${NVME_MODELS_1214:-/mnt/nvme_data/models_1214}"
MXFP4_1214_HOST="${MXFP4_1214_HOST:-${NVME_MODELS_1214}/DeepSeek-V4.1-Flash-1214}"
LOG_DIR="${LOG_DIR:-${RECIPE_ROOT}/logs}"
CACHE_DIR="${CACHE_DIR:-${RECIPE_ROOT}/cache}"

usage() {
    cat <<EOF
Usage: $0 (--adapter-dir <path> [--t1-only | --depth {1,2,3|auto}] | --stock) [options]
       $0 (stop|status) [--name <container>] [--port <port>]

Required mode (choose exactly one for start / --dry-run):
  --adapter-dir <path>         Explicit SFT / loop adapter directory (dynamically mounted read-only)
  --stock                      Launch unmodified stock base model (no dsv41_loop plugin)

Adapter execution mode (when --adapter-dir is set):
  --t1-only                    Single-pass T=1 serving mode (PP=20,20, APC on, zero-overhead BF16 weight fold)
  --no-t1-fold                 Disable BF16 weight folding in --t1-only mode (keep runtime BF16 LoRA hooks)
  --depth <1|2|3|auto>         Recurrent loop pass depth T (required if not --t1-only; auto reads loop.json)
  --dynamic-loop               Enable OpenAI-protocol per-request depth control (T=0..3 via model suffix / effort / header)
  --default-depth <0|1|2|3|4>  Default loop depth when --dynamic-loop is active (default: --depth)
  --effort-auto                Map standard reasoning_effort (none->1, low/med->2, high->3, xhigh/max->4)

Quantization & overlays:
  --quant-flavor <flavor>      hyb6mx | fitq | exl3 | mxfp4-1214 (default: ${QUANT_FLAVOR})
  --s4b-drafter                Use S4b unified DSpark drafter view on mxfp4-1214 (default: enabled)
  --stock-drafter              Use stock 1214 MTP drafter view on mxfp4-1214
  --ou-overlay                 Use OpenUncensored FP8 overlay view on mxfp4-1214
  --piecrust                   Disable OpenUncensored overlay (default)
  --deepinfer-graft            Enable DeepInfer-SM80 v0.2 kernel graft (VLLM_DEEPINFER_GRAFT=1; +4.4% 40K prefill)
  --no-deepinfer-graft         Disable DeepInfer-SM80 kernel graft (VLLM_DEEPINFER_GRAFT=0; max decode tok/s, default)
  --graft <0|1>                Explicitly set VLLM_DEEPINFER_GRAFT to 0 or 1

Server & path options:
  --recipe-root <dir>          Serving recipe checkout root (default: ${RECIPE_ROOT})
  --models-root <dir>          1017 models root directory (default: ${MODELS_ROOT})
  --port <int>                 Host listen port (default: ${PORT})
  --host <addr>                Host bind address (default: ${HOST})
  --name <str>                 Docker container name (default: ${CONTAINER})
  --served-model-name <str>    OpenAI served model ID (default: ${SERVED_MODEL_NAME})
  --max-len <int>              --max-model-len context window (default: ${MAX_LEN})
  --max-seqs <int>             MAX_SEQS concurrent sequences (default: ${MAX_SEQS})
  --gpu-util <float>           VLLM_CMP_GPU_UTIL (default: ${VLLM_CMP_GPU_UTIL})
  --pp-split <csv>             VLLM_PP_LAYER_PARTITION (default: 20,20 for stock/t1-only, 24,16 for loop)
  --omega <float>              LoopCD-Hidden contrast strength (default: ${OMEGA})
  --adaptive-k-json <val|file> Optional DSpark adaptive_k JSON string or file path
  --lora-dtype <bf16|fp32>     DSV41_LOOP_LORA_DTYPE (default: ${LORA_DTYPE})
  --no-cudagraph               Run with --enforce-eager
  --no-dspark                  Disable DSpark MTP speculative decoding
  --skip-power-check           Skip host GPU power-pool limit check
  --dry-run                    Print resolved environment, mounts, and docker command without launching
  --verify-log <file>          Run startup log safety assertions against an existing log file
  stop | status                Stop container or check container & /health status
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --adapter-dir) ADAPTER_DIR="$2"; shift 2 ;;
        --stock) STOCK_MODE=1; shift ;;
        --depth) DEPTH="$2"; shift 2 ;;
        --omega) OMEGA="$2"; shift 2 ;;
        --adaptive-k-json) ADAPTIVE_K_JSON="$2"; shift 2 ;;
        --recipe-root) RECIPE_ROOT="$2"; shift 2 ;;
        --models-root|--models) MODELS_ROOT="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --name) CONTAINER="$2"; shift 2 ;;
        --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
        --max-len) MAX_LEN="$2"; shift 2 ;;
        --max-seqs) MAX_SEQS="$2"; shift 2 ;;
        --gpu-util) VLLM_CMP_GPU_UTIL="$2"; shift 2 ;;
        --pp-split) PP_SPLIT="$2"; shift 2 ;;
        --lora-dtype) LORA_DTYPE="$2"; shift 2 ;;
        --cudagraph) CUDAGRAPH="$2"; shift 2 ;;
        --no-cudagraph) CUDAGRAPH=0; shift ;;
        --dspark) DSPARK="$2"; shift 2 ;;
        --no-dspark) DSPARK=0; shift ;;
        --bounded-replay) BOUNDED_REPLAY="$2"; shift 2 ;;
        --quant-flavor) QUANT_FLAVOR="$2"; shift 2 ;;
        --s4b-drafter) S4B_DRAFTER=1; shift ;;
        --stock-drafter) S4B_DRAFTER=0; shift ;;
        --ou-overlay) OU_OVERLAY=1; shift ;;
        --piecrust) OU_OVERLAY=0; shift ;;
        --deepinfer-graft) DEEPINFER_GRAFT=1; shift ;;
        --no-deepinfer-graft|--no-graft) DEEPINFER_GRAFT=0; shift ;;
        --graft) DEEPINFER_GRAFT="$2"; shift 2 ;;
        --dynamic-loop) DYNAMIC_LOOP=1; shift ;;
        --default-depth) DEFAULT_LOOP_DEPTH="$2"; shift 2 ;;
        --effort-auto) EFFORT_AUTO=1; shift ;;
        --t1-only) T1_ONLY=1; shift ;;
        --no-t1-fold) T1_FOLD=0; shift ;;
        --skip-power-check) SKIP_POWER_CHECK=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --verify-log) VERIFY_LOG_FILE="$2"; shift 2 ;;
        stop|--stop) ACTION="stop"; shift ;;
        status|--status) ACTION="status"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[dsv41-launch] ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

stop_ctr() {
    if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
        echo "[dsv41-launch] Stopping/removing ${CONTAINER}..."
        docker stop -t 15 "${CONTAINER}" >/dev/null 2>&1 || true
        docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
    else
        echo "[dsv41-launch] ${CONTAINER} is not running."
    fi
}

status_ctr() {
    docker ps -a --filter "name=^/${CONTAINER}$" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "[dsv41-launch] http://127.0.0.1:${PORT}/health -> HEALTHY (200)"
    else
        echo "[dsv41-launch] http://127.0.0.1:${PORT}/health -> OFFLINE"
    fi
}

if [[ "${ACTION}" == "stop" ]]; then
    stop_ctr
    exit 0
fi
if [[ "${ACTION}" == "status" ]]; then
    status_ctr
    exit 0
fi

case "${QUANT_FLAVOR}" in
    hyb6mx|fitq|exl3|mxfp4-1214) ;;
    *) echo "[dsv41-launch] ERROR: --quant-flavor must be one of {hyb6mx,fitq,exl3,mxfp4-1214} (got '${QUANT_FLAVOR}')." >&2; exit 2 ;;
esac

case "${DEEPINFER_GRAFT}" in
    0|1) ;;
    *) echo "[dsv41-launch] ERROR: --graft / VLLM_DEEPINFER_GRAFT must be 0 or 1 (got '${DEEPINFER_GRAFT}')." >&2; exit 2 ;;
esac

if [[ "${STOCK_MODE}" == "1" && -n "${ADAPTER_DIR}" ]]; then
    echo "[dsv41-launch] ERROR: --stock and --adapter-dir are mutually exclusive." >&2
    exit 2
fi
if [[ "${STOCK_MODE}" == "0" && -z "${ADAPTER_DIR}" ]]; then
    echo "[dsv41-launch] ERROR: Must pass explicit --adapter-dir <path> (or --stock for stock base model)." >&2
    usage >&2
    exit 2
fi
if [[ "${STOCK_MODE}" == "1" && "${T1_ONLY}" == "1" ]]; then
    echo "[dsv41-launch] ERROR: --stock and --t1-only are mutually exclusive." >&2
    exit 2
fi
if [[ "${T1_ONLY}" == "1" && "${DYNAMIC_LOOP}" == "1" ]]; then
    echo "[dsv41-launch] ERROR: --t1-only cannot be combined with --dynamic-loop." >&2
    exit 2
fi
if [[ "${STOCK_MODE}" == "0" ]]; then
    if [[ "${T1_ONLY}" == "1" && -z "${DEPTH}" ]]; then
        DEPTH="1"
    fi
    if [[ -z "${DEPTH}" ]]; then
        echo "[dsv41-launch] ERROR: --depth {1,2,3|auto} (or --t1-only) is required when --adapter-dir is specified." >&2
        exit 2
    fi
    if [[ "${DEPTH}" == "auto" ]]; then
        if [[ -f "${ADAPTER_DIR%/}/loop.json" ]]; then
            DEPTH="$(python3 -c 'import json,sys; print(max(1, min(3, int(json.load(open(sys.argv[1])).get("passes", 3)))))' "${ADAPTER_DIR%/}/loop.json")"
        else
            DEPTH="3"
        fi
    fi
    case "${DEPTH}" in
        1|2|3) ;;
        *) echo "[dsv41-launch] ERROR: --depth must be 1, 2, 3, or auto (got '${DEPTH}')." >&2; exit 2 ;;
    esac
    if [[ "${T1_ONLY}" == "1" && "${DEPTH}" != "1" ]]; then
        echo "[dsv41-launch] ERROR: --t1-only requires --depth 1 (got '${DEPTH}')." >&2
        exit 2
    fi
fi

is_omega_zero() {
    awk -v w="${1}" 'BEGIN { exit !(w + 0.0 == 0.0) }'
}

if [[ "${T1_ONLY}" == "1" ]] && ! is_omega_zero "${OMEGA}"; then
    echo "[dsv41-launch] ERROR: --t1-only requires --omega 0.0 (got '${OMEGA}')." >&2
    exit 2
fi

ADAPTIVE_K_VAL=""
if [[ -n "${ADAPTIVE_K_JSON}" ]]; then
    if [[ -f "${ADAPTIVE_K_JSON}" ]]; then
        ADAPTIVE_K_VAL="$(tr -d '\r\n' < "${ADAPTIVE_K_JSON}")"
    else
        ADAPTIVE_K_VAL="${ADAPTIVE_K_JSON}"
    fi
fi

ADAPTER_ABS=""
if [[ "${STOCK_MODE}" == "0" ]]; then
    if [[ "${ADAPTER_DIR}" = /* ]]; then
        ADAPTER_ABS="${ADAPTER_DIR%/}"
    else
        ADAPTER_ABS="$(pwd)/${ADAPTER_DIR%/}"
    fi
    if [[ -d "${ADAPTER_ABS}" ]]; then
        ADAPTER_ABS="$(cd "${ADAPTER_ABS}" && pwd)"
    elif [[ "${DRY_RUN}" != "1" && -z "${VERIFY_LOG_FILE}" ]]; then
        echo "[dsv41-launch] ERROR: Adapter directory does not exist: ${ADAPTER_ABS}" >&2
        exit 2
    fi
fi

verify_startup_logs() {
    local log_file="$1"
    if [[ ! -f "${log_file}" ]]; then
        echo "[dsv41-launch] LOG ASSERT FAIL: missing log file ${log_file}" >&2
        return 1
    fi
    if [[ "${QUANT_FLAVOR}" == "mxfp4-1214" ]]; then
        if ! grep -Fq "DeepSeek-V4.1-Flash-1214" "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: DeepSeek-V4.1-Flash-1214 model path missing in ${log_file}!" >&2
            return 1
        fi
    elif [[ "${QUANT_FLAVOR}" == "fitq" || "${QUANT_FLAVOR}" == "hyb6mx" ]]; then
        if ! grep -Fq "FITQ 1.0 SyAv (codebook 5) SM80 MoE operators loaded" "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: FITQ codebook-5 SM80 kernel load banner missing in ${log_file}!" >&2
            return 1
        fi
    fi
    if [[ "${STOCK_MODE}" == "1" ]]; then
        if grep -q 'dsv41_loop: bound weights' "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: stock mode unexpectedly loaded dsv41_loop!" >&2
            return 1
        fi
        echo "[dsv41-launch] LOG ASSERT PASS: pure stock mode (${QUANT_FLAVOR}, zero dsv41_loop plugin)."
        return 0
    fi

    if ! grep -Fq "${ADAPTER_ABS}" "${log_file}"; then
        echo "[dsv41-launch] LOG ASSERT FAIL: exact adapter path '${ADAPTER_ABS}' not found in ${log_file}!" >&2
        return 1
    fi
    if [[ "${T1_ONLY}" == "1" ]]; then
        if ! grep -q 't1_only=True' "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: expected t1_only=True in ${log_file}!" >&2
            return 1
        fi
        if ! grep -qE 'depth=1([[:space:]\)]|$)' "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: expected depth=1 in ${log_file}!" >&2
            return 1
        fi
        if ! grep -q 'cd_omega=0.000' "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: expected cd_omega=0.000 in ${log_file}!" >&2
            return 1
        fi
        if [[ "${T1_FOLD}" == "1" ]]; then
            if ! grep -qE 't1_folded=[1-9][0-9]*/' "${log_file}"; then
                echo "[dsv41-launch] LOG ASSERT FAIL: expected non-zero t1_folded in ${log_file}!" >&2
                return 1
            fi
        else
            if ! grep -q 'fold_t1=False' "${log_file}" || ! grep -q 't1_folded=0/' "${log_file}"; then
                echo "[dsv41-launch] LOG ASSERT FAIL: expected fold_t1=False and t1_folded=0/ in ${log_file}!" >&2
                return 1
            fi
        fi
        echo "[dsv41-launch] LOG ASSERT PASS: t1_only=True, adapter=${ADAPTER_ABS}, depth=1, fold_t1=${T1_FOLD}, cd_omega=0.000 verified!"
        return 0
    fi
    if ! grep -qE 'DSV41_LOOP_FOLD_CODA=0|fold_coda=False|coda_folded=0/' "${log_file}"; then
        echo "[dsv41-launch] LOG ASSERT FAIL: could not confirm DSV41_LOOP_FOLD_CODA=0 in ${log_file}!" >&2
        return 1
    fi
    if grep -qE 'coda_folded=[1-9][0-9]*/' "${log_file}"; then
        echo "[dsv41-launch] LOG ASSERT FAIL: non-zero coda_folded detected in ${log_file}!" >&2
        return 1
    fi
    if is_omega_zero "${OMEGA}"; then
        if ! grep -qE 'cd_omega=0(\.0+)?([[:space:]\)]|$)' "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: expected cd_omega=0 in ${log_file} for --omega ${OMEGA}!" >&2
            return 1
        fi
        if grep -qE 'cd_omega=(0\.[0-9]*[1-9]|[1-9])' "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: non-zero cd_omega found in ${log_file} despite --omega ${OMEGA}!" >&2
            return 1
        fi
    else
        local omega_fmt
        omega_fmt="$(awk -v w="${OMEGA}" 'BEGIN { printf "%.3f", w + 0.0 }')"
        if ! grep -Fq "cd_omega=${omega_fmt}" "${log_file}"; then
            echo "[dsv41-launch] LOG ASSERT FAIL: expected cd_omega=${omega_fmt} in ${log_file}!" >&2
            return 1
        fi
    fi
    if ! grep -qE "depth=${DEPTH}([[:space:]\)]|$)|DSV41_LOOP_DEPTH=${DEPTH}([[:space:]]|$)" "${log_file}"; then
        echo "[dsv41-launch] LOG ASSERT FAIL: expected depth=${DEPTH} in ${log_file}!" >&2
        return 1
    fi
    echo "[dsv41-launch] LOG ASSERT PASS: adapter=${ADAPTER_ABS}, depth=${DEPTH}, cd_omega=${OMEGA}, fold_coda=0 verified!"
    return 0
}

if [[ -n "${VERIFY_LOG_FILE}" ]]; then
    verify_startup_logs "${VERIFY_LOG_FILE}"
    exit $?
fi

if [[ -z "${PP_SPLIT}" ]]; then
    if [[ "${STOCK_MODE}" == "1" || "${T1_ONLY}" == "1" ]]; then
        PP_SPLIT="20,20"
    else
        PP_SPLIT="24,16"
    fi
fi

check_power_pool() {
    if [[ "${SKIP_POWER_CHECK}" == "1" ]]; then
        return 0
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "[dsv41-launch] ERROR: nvidia-smi not found." >&2
        exit 1
    fi
    local total_w=0
    local n_gpu=0
    while IFS= read -r cap; do
        local cap_int="${cap%.*}"
        total_w=$(( total_w + ${cap_int:-999} ))
        n_gpu=$(( n_gpu + 1 ))
    done < <(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits)
    local base_w="${GPU_POOL_BASE_W:-200}"
    if [[ -x /usr/local/bin/gpu-boot-pl ]]; then
        base_w="$(/usr/local/bin/gpu-boot-pl)"
    fi
    local max_pool=$(( n_gpu * base_w + 16 ))
    if [[ "${total_w}" -gt "${max_pool}" ]]; then
        echo "[dsv41-launch] SAFETY ABORT: aggregate GPU power limit ${total_w}W exceeds ${max_pool}W (${n_gpu}x${base_w}W pool; pass --skip-power-check or set GPU_POOL_BASE_W to override)!" >&2
        exit 1
    fi
    echo "[dsv41-launch] Power pool check OK: ${total_w}W across ${n_gpu} GPUs (<= ${max_pool}W)."
}

build_patch_mounts() {
    PATCH_MOUNTS=()
    local base_dir="$1"
    local part f
    for part in plugin engine; do
        [[ -d "${base_dir}/patches/${part}" ]] || continue
        while IFS= read -r f; do
            PATCH_MOUNTS+=(-v "${base_dir}/patches/${part}/${f}:/opt/assembly/${part}/${f}:ro")
        done < <(cd "${base_dir}/patches/${part}" && find . -name '*.py' -type f | sed 's|^\./||' | LC_ALL=C sort)
    done
    if [[ -f "${base_dir}/patches/native/hiacc/_exl3_hiacc.abi3.so" ]]; then
        PATCH_MOUNTS+=(-v "${base_dir}/patches/native/hiacc/_exl3_hiacc.abi3.so:/opt/assembly/native/_exl3_hiacc.abi3.so:ro")
    fi
    if [[ ( "${QUANT_FLAVOR}" == "fitq" || "${QUANT_FLAVOR}" == "hyb6mx" ) && -f "${base_dir}/patches/native/fitq/_exl3_fitq.abi3.so" ]]; then
        PATCH_MOUNTS+=(-v "${base_dir}/patches/native/fitq/_exl3_fitq.abi3.so:/opt/assembly/native/_exl3_fitq.abi3.so:ro")
    fi
    if [[ "${DEEPINFER_GRAFT}" == "1" ]]; then
        local _di_so
        for _di_so in _dsv4_moe_C.abi3.so _dsv41_dense_mxfp8.so _dsv41_r2_C.abi3.so; do
            if [[ -f "${base_dir}/patches/native/deepinfer/${_di_so}" ]]; then
                PATCH_MOUNTS+=(-v "${base_dir}/patches/native/deepinfer/${_di_so}:/opt/assembly/native/${_di_so}:ro")
            fi
        done
    fi
}

API_KEY_VAL=""
if [[ -n "${API_KEY:-}" ]]; then
    API_KEY_VAL="${API_KEY}"
elif [[ -f "${RECIPE_ROOT}/.env" ]]; then
    API_KEY_VAL="$(grep '^API_KEY=' "${RECIPE_ROOT}/.env" | head -n1 | cut -d= -f2- | tr -d "\"'" || true)"
fi

EXTRA="--max-model-len ${MAX_LEN}"
if [[ "${QUANT_FLAVOR}" == "mxfp4-1214" ]]; then
    EXTRA="${EXTRA} --load-format auto"
fi
if [[ "${STOCK_MODE}" == "1" ]]; then
    EXTRA="${EXTRA} --enable-prefix-caching"
elif [[ "${T1_ONLY}" == "1" ]]; then
    EXTRA="${EXTRA} --enable-prefix-caching"
    if [[ "${BOUNDED_REPLAY}" == "0" ]]; then
        EXTRA="${EXTRA} --no-swa-bounded-replay"
    fi
    if [[ "${CUDAGRAPH}" == "0" ]]; then
        EXTRA="${EXTRA} --enforce-eager"
    elif [[ "${T1_FOLD}" == "0" ]]; then
        if [[ "${DSPARK}" == "1" ]]; then
            EXTRA="${EXTRA} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,3,4,5,6,7,8,9,10,12,14,15,16,18,20,21,22,24,25,26,27,28,30,32,33,35,36,39,40,42,44,45,48,52,54,56,60,64,72,80,96]}"
        else
            EXTRA="${EXTRA} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,4,8,16]}"
        fi
    fi
else
    if [[ "${DYNAMIC_LOOP}" == "1" ]]; then
        # Per-depth APC cache_salt (`dsv41_t<T>`) isolates KV & pass SWA caches safely across depths
        EXTRA="${EXTRA} --enable-prefix-caching"
    fi
    if [[ "${BOUNDED_REPLAY}" == "0" ]]; then
        EXTRA="${EXTRA} --no-swa-bounded-replay"
    fi
    if [[ "${CUDAGRAPH}" == "1" ]]; then
        if [[ "${DSPARK}" == "1" ]]; then
            EXTRA="${EXTRA} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,3,4,5,6,7,8,9,10,12,14,15,16,18,20,21,22,24,25,26,27,28,30,32,33,35,36,39,40,42,44,45,48,52,54,56,60,64,72,80,96]}"
        else
            EXTRA="${EXTRA} --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,4,8,16]}"
        fi
    else
        EXTRA="${EXTRA} --enforce-eager"
    fi
fi
if [[ "${DSPARK}" == "0" ]]; then
    EXTRA="${EXTRA} --speculative-config None"
fi

ENV_FILE="$(mktemp /tmp/dsv41-server-env.XXXXXX)"
trap 'rm -f "${ENV_FILE}"' EXIT
chmod 600 "${ENV_FILE}"

if [[ "${QUANT_FLAVOR}" == "mxfp4-1214" ]]; then
    HYBRID_MODEL_PATH="/models/DeepSeek-V4.1-Flash-1214-serve"
elif [[ "${QUANT_FLAVOR}" == "hyb6mx" ]]; then
    HYBRID_MODEL_PATH="/models/DeepSeek-V4.1-Flash-1017-hybrid-hyb6mx-34t3-fp8"
elif [[ "${QUANT_FLAVOR}" == "fitq" ]]; then
    HYBRID_MODEL_PATH="/models/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8"
else
    HYBRID_MODEL_PATH="/models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8"
fi

cat > "${ENV_FILE}" <<EOF
LAYOUT=tp4pp2
HOST=0.0.0.0
PORT=8000
BOOT_CHECK=0
READY_TIMEOUT=${READY_TIMEOUT}
PYTHONDONTWRITEBYTECODE=1
RECIPE_CACHE_ROOT=/cache
TMPDIR=/cache/tmp
HOME=/cache
USER=$(id -un)
LOGNAME=$(id -un)
SERVED_MODEL_NAME=${SERVED_MODEL_NAME}
MAX_SEQS=${MAX_SEQS}
MAX_BATCHED=${MAX_BATCHED}
VLLM_CMP_GPU_UTIL=${VLLM_CMP_GPU_UTIL}
P2P=force
VLLM_ENGRAM_PLACEMENT=auto
VLLM_PP_LAYER_PARTITION=${PP_SPLIT}
VLLM_SM80_PREFILL_REDUCE_OVERLAP=${TURBO}
VLLM_SM80_TUNING_FILE=/opt/assembly/plugin/vllm_sm80/tuning/nvidia-cmp-170hx.toml
VLLM_DEEPSEEK_V41_SWA_META_BATCH=${TURBO}
VLLM_DEEPSEEK_V41_ATTN_PIPELINE=${TURBO}
VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM=${TURBO}
VLLM_DEEPSEEK_V41_SPLITKV_DECODE=${SPLITKV}
VLLM_DEEPINFER_GRAFT=${DEEPINFER_GRAFT}
VLLM_HYBRID_MODEL_PATH=${HYBRID_MODEL_PATH}
DSV41_LOOP_FOLD_CODA=${LOCKED_FOLD_CODA}
DSV41_LOOP_CD_OMEGA=${OMEGA}
EXTRA_ARGS=${EXTRA}
EOF

if [[ "${STOCK_MODE}" == "0" ]]; then
    cat >> "${ENV_FILE}" <<EOF
PYTHONPATH=/opt/dsv41-loop
DSV41_LOOP_DIR=${ADAPTER_ABS}
DSV41_LOOP_DEPTH=${DEPTH}
DSV41_LOOP_ZERO=0
DSV41_LOOP_CD_REF=prev
DSV41_LOOP_ALLOW_CUDAGRAPH=${CUDAGRAPH}
DSV41_LOOP_ALLOW_BOUNDED_REPLAY=${BOUNDED_REPLAY}
DSV41_LOOP_LORA_DTYPE=${LORA_DTYPE}
DSV41_LOOP_TRITON_OPS=${TRITON_OPS}
DSV41_LOOP_DYNAMIC_DEPTH=${DYNAMIC_LOOP}
DSV41_LOOP_EFFORT_AUTO=${EFFORT_AUTO}
DSV41_LOOP_T1_ONLY=${T1_ONLY}
DSV41_LOOP_T1_FOLD=${T1_FOLD}
EOF
    if [[ -n "${DEFAULT_LOOP_DEPTH}" ]]; then
        echo "DSV41_LOOP_DEFAULT_DEPTH=${DEFAULT_LOOP_DEPTH}" >> "${ENV_FILE}"
    fi
fi

if [[ -z "${ADAPTIVE_K_VAL}" && "${STOCK_MODE}" == "0" && "${T1_ONLY}" == "1" ]]; then
    ADAPTIVE_K_VAL='{"by_load":[5,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3],"draft_by_load":true,"log_interval":20000,"accept":{"depths":[1,2,3,4,5],"step_cost":[6.8,0.52],"step_cost_single":[11.9,1.14],"max_rows":96,"tail_from":5,"tail_prior":0.7,"tail_forget":0.995,"tail_dwell":3}}'
elif [[ -z "${ADAPTIVE_K_VAL}" && "${STOCK_MODE}" == "0" ]]; then
    # Depth-calibrated PP=24,16 step_cost [base_ms, per_row_ms] for T=1..4 (PP1 runs 12*T+4 layers):
    case "${DEPTH}" in
        1) ADAPTIVE_K_VAL='{"by_load":[5,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3],"draft_by_load":true,"log_interval":20000,"accept":{"depths":[1,2,3,4,5],"step_cost":[7.4,0.51],"step_cost_single":[12.2,1.00],"max_rows":96,"tail_from":5,"tail_prior":0.6,"tail_forget":0.995,"tail_dwell":3}}' ;;
        2) ADAPTIVE_K_VAL='{"by_load":[5,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3],"draft_by_load":true,"log_interval":20000,"accept":{"depths":[1,2,3,4,5],"step_cost":[10.2,0.54],"step_cost_single":[15.0,1.05],"max_rows":96,"tail_from":5,"tail_prior":0.6,"tail_forget":0.995,"tail_dwell":3}}' ;;
        3) ADAPTIVE_K_VAL='{"by_load":[5,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3],"draft_by_load":true,"log_interval":20000,"accept":{"depths":[1,2,3,4,5],"step_cost":[13.6,0.58],"step_cost_single":[18.8,1.12],"max_rows":96,"tail_from":5,"tail_prior":0.6,"tail_forget":0.995,"tail_dwell":3}}' ;;
        4) ADAPTIVE_K_VAL='{"by_load":[5,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3],"draft_by_load":true,"log_interval":20000,"accept":{"depths":[1,2,3,4,5],"step_cost":[17.0,0.62],"step_cost_single":[22.6,1.18],"max_rows":96,"tail_from":5,"tail_prior":0.6,"tail_forget":0.995,"tail_dwell":3}}' ;;
    esac
fi
if [[ -n "${ADAPTIVE_K_VAL}" ]]; then
    echo "DSV41_LOOP_ADAPTIVE_K=${ADAPTIVE_K_VAL}" >> "${ENV_FILE}"
fi
if [[ -n "${API_KEY_VAL}" ]]; then
    echo "API_KEY=${API_KEY_VAL}" >> "${ENV_FILE}"
fi

if [[ "${QUANT_FLAVOR}" == "mxfp4-1214" ]]; then
    MXFP4_1214_SERVE_DIR="${MXFP4_1214_HOST}-serve"
    if [[ "${OU_OVERLAY}" == "1" && "${S4B_DRAFTER}" == "1" ]]; then
        if [[ -d "${MXFP4_1214_HOST}-serve-ou-s4b" || "${DRY_RUN}" == "1" ]]; then
            MXFP4_1214_SERVE_DIR="${MXFP4_1214_HOST}-serve-ou-s4b"
        fi
    elif [[ "${OU_OVERLAY}" == "1" ]]; then
        if [[ -d "${MXFP4_1214_HOST}-serve-ou" || "${DRY_RUN}" == "1" ]]; then
            MXFP4_1214_SERVE_DIR="${MXFP4_1214_HOST}-serve-ou"
        fi
    elif [[ "${S4B_DRAFTER}" == "1" ]]; then
        if [[ -d "${MXFP4_1214_HOST}-serve-s4b" || "${DRY_RUN}" == "1" ]]; then
            MXFP4_1214_SERVE_DIR="${MXFP4_1214_HOST}-serve-s4b"
        fi
    fi
    MODEL_MOUNTS=(
        -v "${MXFP4_1214_HOST}:/models/DeepSeek-V4.1-Flash-1214:ro"
        -v "${MXFP4_1214_SERVE_DIR}:/models/DeepSeek-V4.1-Flash-1214-serve:ro"
        -v "${MXFP4_1214_HOST}:/models/DeepSeek-V4.1-Flash-1017-engram:ro"
    )
elif [[ "${QUANT_FLAVOR}" == "hyb6mx" ]]; then
    MODEL_MOUNTS=(
        -v "${FITQ_SHARDS_HOST}:/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017:/models/DeepSeek-V4.1-Flash-1017-engram:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-hybrid-hyb6mx-34t3-fp8:/models/DeepSeek-V4.1-Flash-1017-hybrid-hyb6mx-34t3-fp8:ro"
    )
elif [[ "${QUANT_FLAVOR}" == "fitq" ]]; then
    MODEL_MOUNTS=(
        -v "${FITQ_SHARDS_HOST}:/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017:/models/DeepSeek-V4.1-Flash-1017-engram:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8:/models/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8:ro"
    )
else
    MODEL_MOUNTS=(
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017:/models/DeepSeek-V4.1-Flash-1017-engram:ro"
        -v "${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8:/models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8:ro"
    )
fi

build_patch_mounts "${RECIPE_ROOT}"
if [[ "${STOCK_MODE}" == "1" ]]; then
    SERVE_MOUNT="${RECIPE_ROOT}/serve.sh:/opt/recipe/serve.sh:ro"
    LOOP_MOUNTS=()
    ENTRY_WRAPPER='echo "[dsv41-launch] mode=stock quant=${VLLM_HYBRID_MODEL_PATH} graft=${VLLM_DEEPINFER_GRAFT:-0}" && exec /bin/bash /recipe/entry.sh'
else
    SERVE_MOUNT="${RECIPE_ROOT}/serve-loop.sh:/opt/recipe/serve.sh:ro"
    LOOP_MOUNTS=(
        -v "${RECIPE_ROOT}/vllm_loop:/opt/dsv41-loop:ro"
        -v "${ADAPTER_ABS}:${ADAPTER_ABS}:ro"
    )
    ENTRY_WRAPPER='echo "[dsv41-launch] mode=loop quant=${VLLM_HYBRID_MODEL_PATH} graft=${VLLM_DEEPINFER_GRAFT:-0} DSV41_LOOP_DIR=${DSV41_LOOP_DIR} DSV41_LOOP_DEPTH=${DSV41_LOOP_DEPTH} DSV41_LOOP_T1_ONLY=${DSV41_LOOP_T1_ONLY:-0} DSV41_LOOP_T1_FOLD=${DSV41_LOOP_T1_FOLD:-0} DSV41_LOOP_DYNAMIC_DEPTH=${DSV41_LOOP_DYNAMIC_DEPTH:-0} DSV41_LOOP_CD_OMEGA=${DSV41_LOOP_CD_OMEGA} DSV41_LOOP_FOLD_CODA=${DSV41_LOOP_FOLD_CODA}" && exec /bin/bash /recipe/entry.sh'
fi

DOCKER_CMD=(
    docker run -d --name "${CONTAINER}"
    --user "$(id -u):$(id -g)" --workdir /cache
    --gpus all --shm-size 16g
    -p "${HOST}:${PORT}:8000"
    --env-file "${ENV_FILE}"
    -v "${RECIPE_ROOT}/docker/entry.sh:/recipe/entry.sh:ro"
    -v "${RECIPE_ROOT}/boot_check.py:/recipe/boot_check.py:ro"
    -v "${RECIPE_ROOT}/p2p_check.py:/recipe/p2p_check.py:ro"
    -v "${RECIPE_ROOT}/p2p_check.sh:/recipe/p2p_check.sh:ro"
    -v "${RECIPE_ROOT}/p2p_probe.cu:/recipe/p2p_probe.cu:ro"
    -v "${RECIPE_ROOT}/engram_placement.sh:/recipe/engram_placement.sh:ro"
    -v "${SERVE_MOUNT}"
    "${LOOP_MOUNTS[@]}"
    "${MODEL_MOUNTS[@]}"
    "${PATCH_MOUNTS[@]}"
    -v "${CACHE_DIR}:/cache"
    --entrypoint /bin/bash "${IMAGE}" -c "${ENTRY_WRAPPER}"
)

echo "================================================================================"
echo "[DSV41-CMP170HX LAUNCHER] 8x NVIDIA CMP 170HX Unified Serving Stack"
echo "================================================================================"
echo "  DRY_RUN          : ${DRY_RUN}"
echo "  RECIPE_ROOT      : ${RECIPE_ROOT}"
echo "  CONTAINER        : ${CONTAINER}"
echo "  QUANT_FLAVOR     : ${QUANT_FLAVOR}"
if [[ "${QUANT_FLAVOR}" == "mxfp4-1214" ]]; then
    echo "  1214_SERVE_VIEW  : ${MXFP4_1214_SERVE_DIR} (s4b=${S4B_DRAFTER}, ou=${OU_OVERLAY})"
else
    echo "  MODELS_ROOT      : ${MODELS_ROOT}"
fi
echo "  DEEPINFER_GRAFT  : ${DEEPINFER_GRAFT}"
echo "  MODE             : $( [[ "${STOCK_MODE}" == "1" ]] && echo "stock (no loop plugin)" || ( [[ "${T1_ONLY}" == "1" ]] && echo "single-pass T=1 BF16-fold (t1_fold=${T1_FOLD})" || echo "recurrent loop (dynamic_loop=${DYNAMIC_LOOP})" ) )"
echo "  ADAPTER_DIR      : ${ADAPTER_ABS:-<stock>}"
echo "  DEPTH            : ${DEPTH:-<stock>}"
echo "  PP_SPLIT         : ${PP_SPLIT} (max_len=${MAX_LEN}, max_seqs=${MAX_SEQS})"
echo "  ENDPOINT         : http://${HOST}:${PORT}/v1 (model=${SERVED_MODEL_NAME})"
echo "--------------------------------------------------------------------------------"
echo "  ENV FILE (API_KEY redacted):"
sed 's/^API_KEY=.*/API_KEY=<redacted>/' "${ENV_FILE}" | sed 's/^/    /'
echo "--------------------------------------------------------------------------------"
echo "  DOCKER COMMAND:"
printf '    '
printf '%q ' "${DOCKER_CMD[@]}"
printf '\n'
echo "================================================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dsv41-launch] DRY_RUN=1 complete (zero containers launched)."
    exit 0
fi

mkdir -p "${CACHE_DIR}" "${LOG_DIR}"
check_power_pool

busy="$(docker ps --format '{{.Names}}' | grep -E '^(dsv41-|kimi|glm)' | grep -vx "${CONTAINER}" || true)"
if [[ -n "${busy}" ]]; then
    echo "[dsv41-launch] ERROR: GPUs busy by another active container: ${busy}" >&2
    echo "[dsv41-launch] Stop it explicitly before launching ${CONTAINER}." >&2
    exit 1
fi

stop_ctr
LOG_FILE="${LOG_DIR}/${CONTAINER}_$(date +%Y%m%d_%H%M%S).log"

echo "[dsv41-launch] Starting ${CONTAINER} on ${HOST}:${PORT}..."
"${DOCKER_CMD[@]}" >/dev/null

echo "[dsv41-launch] Waiting for http://127.0.0.1:${PORT}/health (HTTP 200)..."
START_TS="$(date +%s)"
while true; do
    if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
        echo "[dsv41-launch] ERROR: ${CONTAINER} exited before becoming healthy! Last 80 log lines:" >&2
        docker logs "${CONTAINER}" 2>&1 | tail -n 80 >&2
        exit 1
    fi
    http_code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORT}/health" || echo "000")"
    if [[ "${http_code}" == "200" ]]; then
        ELAPSED=$(( $(date +%s) - START_TS ))
        echo "[dsv41-launch] ${CONTAINER} returned /health HTTP 200 in ${ELAPSED}s!"
        break
    fi
    if (( $(date +%s) - START_TS > READY_TIMEOUT )); then
        echo "[dsv41-launch] ERROR: timed out after ${READY_TIMEOUT}s waiting for /health 200." >&2
        docker logs "${CONTAINER}" 2>&1 | tail -n 80 >&2
        exit 1
    fi
    sleep 2
done

docker logs "${CONTAINER}" > "${LOG_FILE}" 2>&1 || true
echo "[dsv41-launch] Saved startup logs to ${LOG_FILE}; running strict log assertions..."
if ! verify_startup_logs "${LOG_FILE}"; then
    echo "[dsv41-launch] FATAL: Startup log verification FAILED! Stopping misconfigured container ${CONTAINER}." >&2
    stop_ctr
    exit 1
fi

echo "[dsv41-launch] READY: http://${HOST}:${PORT}/v1 (container=${CONTAINER}, log=${LOG_FILE})"
