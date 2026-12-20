#!/bin/bash
# Generated at release time from the model's settings launch (the container runtime; tools
# release/checklist.py generate-serve). The release checklist regenerates it and refuses any
# difference: do not edit. The caller gives LAYOUT, and may give PORT, HOST and
# CUDA_VISIBLE_DEVICES; every other inherited name but process plumbing is cleared.
# DRY=1 prints the environment and the command and exits before exec.
# The recipe start may also give VLLM_*, NCCL_*, EXTRA_ARGS, TMP, TEMP, the user inputs API_KEY, EXTRA_ARGS, HOST, MAX_BATCHED, MAX_SEQS, PORT, SERVED_MODEL_NAME and the locations CUDA_CACHE_PATH, FLASHINFER_WORKSPACE_BASE, HF_HOME, HOME, TILELANG_CACHE_DIR, TILELANG_TMP_DIR, TMPDIR, TORCHINDUCTOR_CACHE_DIR, TORCH_EXTENSIONS_DIR, TRITON_CACHE_DIR, VLLM_CACHE_ROOT, XDG_CACHE_HOME.
set -euo pipefail
[ $# -eq 0 ] || { echo "the reference launcher takes no arguments: $*" >&2; exit 2; }
layout=${LAYOUT:?the caller names the layout}
port=${PORT:-}
host=${HOST:-}
cvd_set=${CUDA_VISIBLE_DEVICES+1}
cvd=${CUDA_VISIBLE_DEVICES:-}
dry=${DRY:-${DRY_RUN:-0}}
for _name in $(compgen -e); do
  case "$_name" in VLLM_*|NCCL_*|DSV41_LOOP_*|PYTHONPATH|EXTRA_ARGS|TMP|TEMP|CUDA_CACHE_PATH|FLASHINFER_WORKSPACE_BASE|HF_HOME|HOME|TILELANG_CACHE_DIR|TILELANG_TMP_DIR|TMPDIR|TORCHINDUCTOR_CACHE_DIR|TORCH_EXTENSIONS_DIR|TRITON_CACHE_DIR|VLLM_CACHE_ROOT|XDG_CACHE_HOME|API_KEY|HOST|MAX_BATCHED|MAX_SEQS|PORT|SERVED_MODEL_NAME) ;; *) unset "$_name" 2>/dev/null || true ;; esac
done
[[ -z "${MAX_BATCHED:-}" || "$MAX_BATCHED" =~ ^[0-9]+$ ]] || { echo "MAX_BATCHED=$MAX_BATCHED: not an integer" >&2; exit 2; }
[[ -z "${MAX_SEQS:-}" || "$MAX_SEQS" =~ ^[0-9]+$ ]] || { echo "MAX_SEQS=$MAX_SEQS: not an integer" >&2; exit 2; }
[[ -z "${PORT:-}" || "$PORT" =~ ^[0-9]+$ ]] || { echo "PORT=$PORT: not an integer" >&2; exit 2; }
case "$layout" in
  tp8|tp4pp2|tp2pp4)
    # 8-card fork: one serving copy over all eight cards. The v4.1 KV-sharing groups are layers
    # 2-7, 8-13, 14-19 and 20-39. A stage starts at a group's kv source (0, 1, 2, 8, 14, 20), or,
    # with the fork's kv-source replica (patches/), at an index source inside one (24, 28, 32, 36).
    # VLLM_PP_LAYER_PARTITION overrides the split below.
    case "$layout" in
      # tp8 splits each expert's 18 H128 blocks 3/3/2/2/2/2/2/2 (widest chunk 384). Per-expert chunk
      # rotation needs the mixed-width MoE operators, which exist for (hidden, widest) = (5120, 640)
      # only (the 4-card 5/5/4/4 split), so tp8 keeps the per-layer rotation instead.
      tp8) tp=8 pp=1; export VLLM_EXL3_MOE_EXPERT_ROTATION=${VLLM_EXL3_MOE_EXPERT_ROTATION-0}
        adaptive_k='{"by_load":[7,5,5,5,5,5,5,5,1,2,3,4,5],"draft_by_load":true}' ;;
      # tp4pp2: one stage per PCIe switch, so that the tensor-parallel all-reduces (several per
      # layer) stay inside a switch and only the stage hand-off crosses to the other one. The
      # order comes from the caller: start.sh sets CUDA_VISIBLE_DEVICES from the PCIe topology
      # (tools/card_order.py); without it the cards are taken in PCI bus order.
      # Draft width (patches/: scheduler.py, adaptive_k.py): by_load is indexed by a micro-batch's
      # requests and caps the depth at 48 rows per micro-batch (the fused attention's bound); below
      # the cap each micro-batch verifies the depth that maximises its expected tokens per modelled
      # step time (accept.step_cost: ms base + ms per row, measured on this machine with
      # bench/k_cost.sh). Drafts 6 and 7 have a rate of their own per request (accept.tail_from):
      # after a full round code accepts them ~95% of the time and JSON ~15% (5.1 of 7 accepted
      # against 4.97 of 5), which one per-draft rate cannot tell apart. 32 sequences by default:
      # two micro-batches of up to sixteen requests, which run 2 drafts deep; the extra graph
      # sizes are their row counts.
      tp4pp2) tp=4 pp=2 seqs=32 graphs_extra=,22,26,27,33,39,44,45,52,54,56,60,64,72,80,96
        adaptive_k=${DSV41_LOOP_ADAPTIVE_K:-'{"by_load":[5,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3],"draft_by_load":true,"log_interval":20000,"accept":{"depths":[1,2,3,4,5],"step_cost":[8.9,0.51],"step_cost_single":[13.1,1.00],"max_rows":96,"tail_from":5,"tail_prior":0.6,"tail_forget":0.995,"tail_dwell":3}}'}
        export VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION-20,20}
        # Prefill (README-8card.md, "Prefill"; each off with an empty value or 0):
        # - the routed experts' prefill kernel with one FP16 operand (patches/native/hiacc; the
        #   image's kernel when the library has not been built): +11% prefill;
        # - 32 threads per card for the Engram rows the row cache misses (the image reads with 8):
        #   +13% on text the server has not seen;
        # - the prefill sums' copies in an order in which no two land on one card at once: +1.5%.
        if [ -f /opt/assembly/native/_exl3_hiacc.abi3.so ]; then
          export VLLM_CMP_MOE_PREFILL_HIACC=${VLLM_CMP_MOE_PREFILL_HIACC-/opt/assembly/native/_exl3_hiacc.abi3.so}
        fi
        if [ -f /opt/assembly/native/_exl3_fitq.abi3.so ]; then
          export VLLM_CMP_MOE_FITQ_LIB=${VLLM_CMP_MOE_FITQ_LIB-/opt/assembly/native/_exl3_fitq.abi3.so}
        fi
        # DeepInfer-SM80 v0.2 kernel graft (toggle with VLLM_DEEPINFER_GRAFT=1|0; default 0 for max decode tok/s, 1 for +4.4% 40K cold prefill):
        export VLLM_DEEPINFER_GRAFT=${VLLM_DEEPINFER_GRAFT-0}
        if [ "${VLLM_DEEPINFER_GRAFT}" != "0" ]; then
          if [ -f /opt/assembly/native/_dsv4_moe_C.abi3.so ]; then
            export VLLM_DSV4_MXFP4_DECODE_LIB=${VLLM_DSV4_MXFP4_DECODE_LIB-/opt/assembly/native/_dsv4_moe_C.abi3.so}
            export VLLM_DSV4_MXFP4_DECODE=${VLLM_DSV4_MXFP4_DECODE-1}
            export VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=${VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS-192}
            export VLLM_DSV4_MXFP4_DQ=${VLLM_DSV4_MXFP4_DQ-3}
            export VLLM_DSV4_MXFP4_FUSED_ACT=${VLLM_DSV4_MXFP4_FUSED_ACT-1}
            export VLLM_DSV4_MXFP4_BM16_MIN_TOKENS=${VLLM_DSV4_MXFP4_BM16_MIN_TOKENS-32}
            export VLLM_DSV41_MOE_PREFILL_SPLIT=${VLLM_DSV41_MOE_PREFILL_SPLIT-1}
          fi
          if [ -f /opt/assembly/native/_dsv41_dense_mxfp8.so ]; then
            export VLLM_DSV41_DENSE_MXFP8_LIB=${VLLM_DSV41_DENSE_MXFP8_LIB-/opt/assembly/native/_dsv41_dense_mxfp8.so}
            export VLLM_DSV41_DENSE_MXFP8=${VLLM_DSV41_DENSE_MXFP8-1}
            export VLLM_DSV41_DENSE_MXFP8_DECODE=${VLLM_DSV41_DENSE_MXFP8_DECODE-1}
            export VLLM_DSV41_DENSE_KSPLIT_NOBAR=${VLLM_DSV41_DENSE_KSPLIT_NOBAR-1}
            export VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=${VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD-0}
          fi
          if [ -f /opt/assembly/native/_dsv41_r2_C.abi3.so ]; then
            export VLLM_DSV41_R2_LIB=${VLLM_DSV41_R2_LIB-/opt/assembly/native/_dsv41_r2_C.abi3.so}
            export VLLM_DSV41_WOA_CPP=${VLLM_DSV41_WOA_CPP-1}
          fi
        fi
        export VLLM_CMP_ENGRAM_READ_THREADS=${VLLM_CMP_ENGRAM_READ_THREADS-32}
        export VLLM_CMP_CE_TOKENS=${VLLM_CMP_CE_TOKENS-1} ;;
      # tp2pp4: 8 + 12 + 12 + 8. The last stage starts at index source 32 and replicates layer 20's
      # attention; it also carries the head and the DSpark drafter. Each expert splits 9/9 (no
      # rotation needed).
      # 16 sequences by default: four micro-batches of four (32 rows at 7 drafts, inside the graphs).
      # Draft width: 5 (by_load is indexed by a micro-batch's requests under PP; 7 does not pay,
      # see tp4pp2).
      tp2pp4) tp=2 pp=4 seqs=16
        adaptive_k='{"by_load":[5],"draft_by_load":true}'
        export VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION-8,12,12,8}
        export VLLM_EXL3_MOE_EXPERT_ROTATION=${VLLM_EXL3_MOE_EXPERT_ROTATION-0}
        # 32 heads per card: the fused decode attention serves them (patches/), the attention
        # pipeline faulted (Xid 43 on both cards of a stage while capturing, 2026-11-19).
        export VLLM_DEEPSEEK_V41_ATTN_PIPELINE=${VLLM_DEEPSEEK_V41_ATTN_PIPELINE-0} ;;
    esac
    # The adaptive verify depth's row mask lives on the drafter's stage and its host width rule
    # refuses pipeline parallelism (a micro-batch decodes part of the running requests): the
    # pipeline layouts verify at the drafted width.
    [ "$pp" = 1 ] || export VLLM_DSPARK_ADAPTIVE_DEPTH=${VLLM_DSPARK_ADAPTIVE_DEPTH-}
    # The DSpark depth hint indexes its widths by the requests the server holds, not by a
    # micro-batch's: the pipeline layouts pick the width in adaptive_k alone.
    [ "$pp" = 1 ] || export VLLM_DSPARK_DEPTH_HINT=${VLLM_DSPARK_DEPTH_HINT-}
    # PP decode spreading: each step takes at most ceil(decoding / pp) decodes, so the pp
    # micro-batches in flight share them. Off (the image default), the first step after the results
    # return takes them all: one oversized micro-batch (past the CUDA graph sizes, eager) and pp - 1
    # nearly empty ones (tp2pp4 at 16 users: every third step eager, 304 tok/s).
    [ "$pp" = 1 ] || export VLLM_PP_SPREAD_DECODES=${VLLM_PP_SPREAD_DECODES-1}
    export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-/cache/.nv/ComputeCache}
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_HOME=/usr/local/cuda
    export CUDA_VERSION=13.3.1
    export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-/cache}
    export HF_HOME=${HF_HOME:-/cache/huggingface}
    export HOME=${HOME:-/cache}
    export LC_CTYPE=C.UTF-8
    export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
    export LIBRARY_PATH=/usr/local/cuda/lib64/stubs
    export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL-SYS}
    export NCCL_VERSION=${NCCL_VERSION-2.30.7-1}
    export NVARCH=x86_64
    export NVIDIA_PRODUCT_NAME=CUDA
    export NV_CUDA_CUDART_DEV_VERSION=13.3.29-1
    export NV_CUDA_CUDART_VERSION=13.3.29-1
    export NV_CUDA_LIB_VERSION=13.3.1-1
    export NV_CUDA_NSIGHT_COMPUTE_DEV_PACKAGE=cuda-nsight-compute-13-3=13.3.1-1
    export NV_CUDA_NSIGHT_COMPUTE_VERSION=13.3.1-1
    export NV_LIBCUBLAS_DEV_PACKAGE=libcublas-dev-13-3=13.6.0.2-1
    export NV_LIBCUBLAS_DEV_PACKAGE_NAME=libcublas-dev-13-3
    export NV_LIBCUBLAS_DEV_VERSION=13.6.0.2-1
    export NV_LIBCUBLAS_PACKAGE=libcublas-13-3=13.6.0.2-1
    export NV_LIBCUBLAS_PACKAGE_NAME=libcublas-13-3
    export NV_LIBCUBLAS_VERSION=13.6.0.2-1
    export NV_LIBCUSPARSE_DEV_VERSION=12.8.2.51-1
    export NV_LIBCUSPARSE_VERSION=12.8.2.51-1
    export NV_LIBNCCL_DEV_PACKAGE=libnccl-dev=2.30.7-1+cuda13.3
    export NV_LIBNCCL_DEV_PACKAGE_NAME=libnccl-dev
    export NV_LIBNCCL_DEV_PACKAGE_VERSION=2.30.7-1
    export NV_LIBNCCL_PACKAGE=libnccl2=2.30.7-1+cuda13.3
    export NV_LIBNCCL_PACKAGE_NAME=libnccl2
    export NV_LIBNCCL_PACKAGE_VERSION=2.30.7-1
    export NV_LIBNPP_DEV_PACKAGE=libnpp-dev-13-3=13.1.2.81-1
    export NV_LIBNPP_DEV_VERSION=13.1.2.81-1
    export NV_LIBNPP_PACKAGE=libnpp-13-3=13.1.2.81-1
    export NV_LIBNPP_VERSION=13.1.2.81-1
    export NV_NVML_DEV_VERSION=13.3.29-1
    export NV_NVTX_VERSION=13.3.29-1
    export PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONNOUSERSITE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
    export TILELANG_CACHE_DIR=${TILELANG_CACHE_DIR:-/cache/.tilelang/cache}
    export TILELANG_TMP_DIR=${TILELANG_TMP_DIR:-/cache/.tilelang/cache/tmp}
    export TMPDIR=${TMPDIR:-/cache/tmp}
    export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/cache/torchinductor}
    export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/cache/.cache/torch_extensions}
    export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/cache/.triton/cache}
    export VIRTUAL_ENV=/opt/venv
    export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT-/cache/.cache/vllm}
    export VLLM_CUDAGRAPH_ESTIMATE_SPLIT=${VLLM_CUDAGRAPH_ESTIMATE_SPLIT-1}
    export VLLM_CUSTOM_ALLREDUCE_ALGO=${VLLM_CUSTOM_ALLREDUCE_ALGO-2stage}
    export VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=${VLLM_CUSTOM_ALLREDUCE_PCIE_P2P-1}
    export VLLM_DEEPSEEK_V41_ATTN_PIPELINE=${VLLM_DEEPSEEK_V41_ATTN_PIPELINE-1}
    export VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED=${VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED-1}
    export VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER=${VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER-1}
    export VLLM_DEEPSEEK_V41_ENGRAM_WKV_REPLICATED_PREFILL=${VLLM_DEEPSEEK_V41_ENGRAM_WKV_REPLICATED_PREFILL-1}
    export VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE=${VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE-1}
    export VLLM_DEEPSEEK_V41_FUSED_MHC=${VLLM_DEEPSEEK_V41_FUSED_MHC-1}
    export VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH=${VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH-1}
    export VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2=${VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2-1}
    export VLLM_DEEPSEEK_V41_FUSED_ROUTE=${VLLM_DEEPSEEK_V41_FUSED_ROUTE-1}
    export VLLM_DEEPSEEK_V41_GATE_GEMV=${VLLM_DEEPSEEK_V41_GATE_GEMV-1}
    export VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM=${VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM-1}
    export VLLM_DEEPSEEK_V41_MOE_PREFILL_TC=${VLLM_DEEPSEEK_V41_MOE_PREFILL_TC-1}
    export VLLM_DEEPSEEK_V41_ROUTER_MMA=${VLLM_DEEPSEEK_V41_ROUTER_MMA-1}
    export VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH=${VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH-1}
    export VLLM_DEEPSEEK_V41_SWA_META_BATCH=${VLLM_DEEPSEEK_V41_SWA_META_BATCH-1}
    export VLLM_DEEPSEEK_V41_WO_A_GROUPED_GEMM=${VLLM_DEEPSEEK_V41_WO_A_GROUPED_GEMM-1}
    export VLLM_DSPARK_ADAPTIVE_DEPTH=${VLLM_DSPARK_ADAPTIVE_DEPTH-/opt/assembly/plugin/vllm_sm80/models/deepseek_v41/dspark_depth_policy.json}
    export VLLM_DSPARK_DEPTH_HINT=${VLLM_DSPARK_DEPTH_HINT-'full=7,5;base=5,5'}
    export VLLM_DSPARK_PER_K_WIDTH=${VLLM_DSPARK_PER_K_WIDTH-1}
    export VLLM_ENGRAM_PLACEMENT=${VLLM_ENGRAM_PLACEMENT-ram}
    export VLLM_ENGRAM_ROW_CACHE_GIB=${VLLM_ENGRAM_ROW_CACHE_GIB-0}
    export VLLM_EXL3_EXPERTS_CONTIGUOUS=${VLLM_EXL3_EXPERTS_CONTIGUOUS-1}
    export VLLM_EXL3_FAST_LOAD=${VLLM_EXL3_FAST_LOAD-1}
    export VLLM_EXL3_HYBRID=${VLLM_EXL3_HYBRID-1}
    export VLLM_EXL3_MOE_EXPERT_ROTATION=${VLLM_EXL3_MOE_EXPERT_ROTATION-1}
    export VLLM_EXL3_MOE_PREFILL_UNCHUNKED=${VLLM_EXL3_MOE_PREFILL_UNCHUNKED-1}
    export VLLM_EXL3_MOE_V2=${VLLM_EXL3_MOE_V2-1}
    export VLLM_EXL3_MOE_V2_DRAFT=${VLLM_EXL3_MOE_V2_DRAFT-1}
    export VLLM_EXL3_MOE_V2_FOLD=${VLLM_EXL3_MOE_V2_FOLD-1}
    export VLLM_EXL3_MOE_V2_RING=${VLLM_EXL3_MOE_V2_RING-1}
    export VLLM_FAIR_PREFILL_SHORT_BYPASS=${VLLM_FAIR_PREFILL_SHORT_BYPASS-1}
    export VLLM_SM80_ALLREDUCE=${VLLM_SM80_ALLREDUCE-1}
    export VLLM_SM80_ALLREDUCE_COMPRESS=${VLLM_SM80_ALLREDUCE_COMPRESS-1}
    export VLLM_SM80_TUNING_FILE=${VLLM_SM80_TUNING_FILE-/opt/assembly/plugin/vllm_sm80/tuning/nvidia-cmp-170hx.toml}
    export VLLM_SM80_ALLREDUCE_ROUND_ONCE=${VLLM_SM80_ALLREDUCE_ROUND_ONCE-1}
    export VLLM_SM80_PREFILL_REDUCE_OVERLAP=${VLLM_SM80_PREFILL_REDUCE_OVERLAP-1}
    export VLLM_SM80_SHARD_ARGMAX=${VLLM_SM80_SHARD_ARGMAX-1}
    export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB-128}
    export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH-1}
    export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/cache/.cache}
    if [ -n "${API_KEY+1}" ]; then export VLLM_API_KEY="$API_KEY"; fi
    if [ -n "$cvd_set" ]; then export CUDA_VISIBLE_DEVICES="$cvd"; else export CUDA_VISIBLE_DEVICES=${cvd_default:-0,1,2,3,4,5,6,7}; fi
    argv=(/opt/venv/bin/vllm \
      serve \
      "${VLLM_HYBRID_MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8}" \
      --host "${host:-0.0.0.0}" \
      --served-model-name "${SERVED_MODEL_NAME:-dsv41-flash}" \
      --max-model-len 262144 \
      --gpu-memory-utilization "${VLLM_CMP_GPU_UTIL:-0.95}" \
      --max-num-seqs "${MAX_SEQS:-${seqs:-8}}" \
      --max-num-batched-tokens "${MAX_BATCHED:-2048}" \
      --port "${port:-8001}" \
      --hf-overrides '{"engram_table_dir":"/models/DeepSeek-V4.1-Flash-1017-engram"}' \
      --load-format exl3 \
      --mm-encoder-tp-mode data \
      --kv-cache-dtype bfloat16 \
      --reasoning-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --tool-call-parser deepseek_v41 \
      --override-generation-config '{"temperature":1.0,"top_p":1.0}' \
      --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[2,3,4,5,6,8,9,10,12,14,15,16,18,20,21,24,25,28,30,32,35,36,40,42,48${graphs_extra:-}]}" \
      --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"adaptive_k\":$adaptive_k,\"enable_adaptive_verification\":false}" \
      --prefill-chunk-with-decodes "${VLLM_PREFILL_CHUNK_WITH_DECODES:-2048}" \
      --exclude-tools-when-tool-choice-none \
      --tensor-parallel-size "$tp" \
      --pipeline-parallel-size "$pp")
    # tp2pp4: whole experts on each card of a stage's pair (expert parallel size 2), the
    # matrices the moe_out_v2 kernels serve; split 9/9 they would take the generic moe_out.
    if [ "$layout" = tp2pp4 ]; then argv+=(--enable-expert-parallel); fi
    # Sampled requests (temperature above 0: the server's default is 1.0) need the whole logits
    # row. Stock, every card of the last stage gathers every row's full vocabulary and samples all
    # of them; batch-sharded, each card gets and samples only the rows it owns (a quarter of them
    # under TP 4). Measured 2026-11-19 on tp4pp2 with seeded requests (bench/loads.py), sampled
    # tok/s: 1 user 201 -> 205 (code), 4 users 457 -> 484 and 552 -> 588 (code, JSON), 16 users
    # 733 -> 799 and 663 -> 732 (code, essay). Greedy steps do not gather at all
    # (VLLM_SM80_SHARD_ARGMAX) and are unchanged. tp2pp4 and tp8 keep the stock sampler: it was
    # not measured or checked there.
    if [ "$layout" = tp4pp2 ]; then argv+=(--enable-batch-sharded-sampling); fi
    if [ -n "${EXTRA_ARGS:-}" ]; then read -ra _extra <<< "$EXTRA_ARGS"; argv+=("${_extra[@]}"); fi
    unset API_KEY EXTRA_ARGS HOST MAX_BATCHED MAX_SEQS PORT SERVED_MODEL_NAME
    if [ "$dry" = 1 ]; then
      echo "reference serve.sh: DRY=1, not starting the server; environment and command follow" >&2
      env | sort
      printf -v _line '%q ' "${argv[@]}"
      echo "DRY_RUN_ARGV_SHELL=${_line% }"
      exit 0
    fi
    # dsv41-loop-exp overrides: Tier 1 turbo switches (all default 1, override via env)
    export VLLM_SM80_PREFILL_REDUCE_OVERLAP=${VLLM_SM80_PREFILL_REDUCE_OVERLAP:-1}
    export VLLM_DEEPSEEK_V41_SWA_META_BATCH=${VLLM_DEEPSEEK_V41_SWA_META_BATCH:-1}
    export VLLM_DEEPSEEK_V41_ATTN_PIPELINE=${VLLM_DEEPSEEK_V41_ATTN_PIPELINE:-1}
    export VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM=${VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM:-1}
    export VLLM_DEEPSEEK_V41_SPLITKV_DECODE=${VLLM_DEEPSEEK_V41_SPLITKV_DECODE:-1}
    exec "${argv[@]}"
    ;;
  *) echo "layout $layout: not a layout of this recipe" >&2; exit 2 ;;
esac
