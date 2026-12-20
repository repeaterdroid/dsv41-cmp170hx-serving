# `dsv41-loop`: Native `vLLM` Plugin for Looped `DeepSeek-V4.1-Flash-1017`

Zero-fork `vLLM` general plugin (`vllm.general_plugins`) enabling recurrent depth (`T = 1..8+` over 12 core layers `L24–35`, coda `L36–39`) and `LoopCD-Hidden` contrast decoding on full-precision `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`MXFP4` MoE + `FP8` MLA KV cache) across:
- **Blackwell Server (`SM100` / `SM120`):** `4× RTX PRO 6000 Blackwell` (`96 GB × 4`) / `4× B200` (`180 GB × 4`) via `FlashInfer SM120`
- **Hopper (`SM90`):** `4× H100 NVL` (`94 GB × 4`), `4× H200` (`141 GB × 4`), or `8× H100` (`80 GB × 8`, `TP=8`) via `FlashMLA` *(note: `4× 80 GB H100` OOMs by ~`240 MiB` at `TP=4` because `SM90` dequantizes `MXFP8` attention weights to `BF16` at load)*
- **Merged NVIDIA DGX Sparks (`SM121` `aarch64` GB10):** `4×` or `8× 128 GB` unified LPDDR5x nodes over `200 GbE` QSFP + Ray

---

## Quickest Way: 1-Command CUDA Installer & Launcher

Inside an active Python `venv` with **`vLLM >= 0.34.1rc1`** (`uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_cuda.sh | bash
```

This downloads the lightweight `R5-A@300` adapter + `vllm_loop` bundle (`~250 MB`, zero macOS binaries), registers `dsv41_loop` via `--no-deps` without touching your `torch`/`vllm` wheels, reuses any cached `deepseek-ai/DeepSeek-V4.1-Flash-1017` Hugging Face snapshot (`0 GB` re-downloaded), configures `CUDA_HOME` / `libcudart.so` for `FlashInfer` / `DeepGEMM` JIT, and writes `~/.local/bin/dsv41-vllm-serve`.

---

## Manual Install & `vllm serve` Command

```bash
# 1. Download R5-A@300 adapter (~250 MB archive) & register plugin:
mkdir -p ~/.dsv41-loop
curl -fL https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-adapter-r5a-000300.tar.gz | tar xz -C ~/.dsv41-loop
pip install --no-build-isolation --no-deps -e ./vllm_loop

# 2. Serve on 4x >=94 GB GPUs (or set --tensor-parallel-size 8 on 8x 80 GB H100s):
DSV41_LOOP_DIR=~/.dsv41-loop/adapters/r5a-000300 \
DSV41_LOOP_DEPTH=2 \
DSV41_LOOP_CD_OMEGA=0.0 \
vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --tensor-parallel-size 4 \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 36864 \
  --enforce-eager \
  --no-swa-bounded-replay \
  --trust-remote-code
```

### Mandatory Flag & Multi-Node Ray Notes
1. **`--enforce-eager` & `--no-swa-bounded-replay`:** Required whenever `DSV41_LOOP_DEPTH > 1` so per-pass `128`-token sliding-window KV caches (`L24–35`) stay isolated across recurrent passes (`dsv41_loop` fails fast at worker init if either flag is omitted).
2. **Host RAM vs. Disk Offload for Engram Tables:** `DeepSeek-V4.1` has two Engram lookup layers (`1` & `14`) totaling **`47.2 GiB/rank` (`188.8 GiB` total across `TP=4`)** when `--engram-config '{"cpu_offload":true}'`. On nodes with `< 230 GiB` host RAM (including `128 GB` unified-memory DGX Sparks at `TP=4`), pass `--engram-config '{"disk_offload":true}' --gpu-memory-utilization 0.80` instead (automatic in `install_cuda.sh` and [`tools/friend_eval/run_friend_eval`](../tools/friend_eval/run_friend_eval)).
3. **Multi-Node Ray Env Propagation:** Always set `VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="DSV41_LOOP_,CUDA_,NCCL_,GLOO_,TP_,PYTORCH_,TORCH_,FLASHINFER_"` so every remote Ray worker receives `DSV41_LOOP_*` and binds the adapter (verify `dsv41_loop: bound weights on tp_rank=` appears `TP` times in server logs).
