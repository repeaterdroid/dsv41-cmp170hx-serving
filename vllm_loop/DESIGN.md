# DeepSeek-V4.1 Recurrent Loop Plugin for vLLM (`dsv41_loop`)

## 1. Goal & Scope
Run our trained stem-layout recurrent-depth loop adapters (`exl3-mlx-dsv41-loop-v1` / `sushi-dsv41-loop-v1`, e.g. `R4-B'@100`, `R4-B'@200`, `R5-A`) inside stock upstream `vLLM` serving `deepseek-ai/DeepSeek-V4.1-Flash-1017` across 3 evaluation arms:
1. `no loop` (`DSV41_LOOP_DEPTH=1`): bitwise stock base (`prelude 0..23 -> core 24..35 (pass 0, no LoRA) -> coda 36..39 (no LoRA)`).
2. `loop=2` (`DSV41_LOOP_DEPTH=2`, `DSV41_LOOP_CD_OMEGA=0`): `pass 0` (stock) -> `WorkspaceEntry` -> `pass 1` (`core 24..35` with `core_lora` + isolated per-pass 128-token SWA KV cache) -> `coda 36..39` with `coda_lora`.
3. `loop=2, loopcd=on` (`DSV41_LOOP_DEPTH=2`, `DSV41_LOOP_CD_OMEGA=0.3`, `DSV41_LOOP_CD_REF=prev`): identical to `loop=2`, plus `LoopCD-Hidden` contrast applied to the 4-stream hidden state `s_{T-1}` vs `s_{T-2}` right before layer `36`.
*(Optional ablation: `DSV41_LOOP_ANCHOR_ONLY=1` feeds `(anchor_h, anchor_h)` into `WorkspaceEntry` to isolate pure cross-pass recurrent state gain from LoRA capacity.)*

## 2. Architecture Grounded in Upstream vLLM (`deepseek_v41` + `inkling2`)

### 2.1 Why DeepSeek-V4.1 Loops Cleanly in vLLM
- Layers `0..20` own the global compressed MLA KV cache (`is_kv_source=True`) and indexer K cache (`owns_k=True`).
- Layers `21..39` (`core = 24..35`, `coda = 36..39`) are ratio-1 consumers (`is_kv_source=False`, `compress_ratio=1`): they only *read* layer `20`'s compressed KV cache and `index_k_cache`.
- Each layer `24..35` only *writes* to its own 128-token local sliding-window cache (`self.swa_cache_layer: DeepseekV4SWACache`) and ephemeral `topk_indices_buffer` on index-source layers (`24, 28, 32, 36`).

### 2.2 Per-Pass 128-Token SWA KV Cache Isolation (Inkling 2 Mini Pattern)
Modeled directly on upstream `vllm/models/inkling2/nvidia/attention.py` (`Inkling2AttentionPassCache`):
- During `DeepseekV4Attention.__init__`, for every core layer `l in [core_start, core_end)` when `DSV41_LOOP_DEPTH > 1`, allocate `self.pass_swa_caches = nn.ModuleList([DeepseekV4SWACache(..., prefix=f"{prefix}.swa_cache.pass{p}", bounded_replay=False) for p in range(1, max_passes)])`.
- Each `DeepseekV4SWACache` auto-registers in `compilation_config.static_forward_context`, so vLLM's V1 KV cache manager allocates and maintains independent paged 128-token SWA blocks and metadata (`attn_metadata[f"{prefix}.swa_cache.pass{p}"]`) for each pass (~0.8 MB per concurrent sequence for 12 layers × 128 tokens × 528 B).
- On pass `p`, layer `l` binds `attn.swa_cache_layer = attn._base_swa_cache_layer if p == 0 else attn.pass_swa_caches[p - 1]` inside a `try/finally` block, guaranteeing pass `1` never clobbers pass `0`'s 128-token SWA window.
- Index-source layers (`24, 28, 32`) re-run `self.indexer` on pass `p >= 1` using pass `p`'s refined `qr` and overwrite the ephemeral `topk_indices_buffer`, matching `exl3_mlx/loop.py` and `sushi`.

### 2.3 Delayed `mhc_shifted_post_pre` Materialization at Loop Boundaries
Upstream `DeepseekV4DecoderLayer.forward` delays each layer's FFN `mhc_post` into the *next* layer's fused `mhc_shifted_post_pre`. At the loop entry (`23 -> 24`) and loop exit (`35 -> entry` / `35 -> 36`):
1. Disable `defer_finalize` on boundary layers (`core_start - 1` and `core_end - 1`) so `x` returned from those layers is always a materialized `torch.Tensor` (never `MoEOutput`).
2. Materialize the 4-stream hyper-connection state `h: [T, hc_mult=4, D=5120]` (`bf16`):
   - If `fuse_mhc_all_reduce` is enabled on the layer, apply `boundary_all_reduce(x)` first.
   - Compute `h = mhc_post_tilelang(x, residual, post_mix, res_mix)`.
3. Carry `pre_mix = ffn_pre` explicitly:
   - `anchor_h, anchor_pre = h_23, ffn_pre_23`
   - Every core pass `p` enters layer `core_start` (`24`) with `(x=h_in, residual=None, pre_mix=anchor_pre)` — taking `DeepseekV4DecoderLayer.forward`'s native `residual is None` 3D-stream branch (`residual = x; mhc_pre(..., pre_mix=pre_mix)`).
   - After final pass `T - 1`, coda enters layer `core_end` (`36`) with `(x=s_final, residual=None, pre_mix=s_pre_{T-1})`.

### 2.4 Exact Math Parity (`exl3_mlx/loop.py` & `sushi`)
- **`WorkspaceEntry`** (`fp32` inside, rounded once to `anchor.dtype`, `eps = 1e-6`):
  - `ns = sf / rms(sf)`, `na = af / rms(af)`
  - `s_hat = ns * (rms(af) / rms(ns))`
  - `delta = (cat([ns, na], -1) @ A) @ B`
  - `out = af + tanh(gs) * (s_hat - af) + gm * delta`
  - Short-circuit: if `gs == 0` and `gm == 0` everywhere, return `anchor` bitwise.
  - Pass clamp: `slot = min(p, trained_passes - 1)`.
- **`LoopCD-Hidden`** (`fp32` inside, rounded once to `final.dtype`):
  - Applied iff `T >= 2` and `omega != 0.0`, after `s_{T-1}` before layer `36`.
  - `ref = s_{T-2}` (`"prev"`) or `s_0` (`"first"`).
  - `pushed = mf + omega * (mf - rf)`; `out = pushed * (rms(mf) / rms(pushed))`.
- **Stem LoRA (8 sites per adapted layer `24..39`, `scale = alpha / rank = 2.0`):**
  - Core (`24..35`): active ONLY on passes `p >= 1`.
  - Coda (`36..39`): active ONLY when `T > 1` (or `control=True`).
  - All LoRA deltas computed in `fp32`: `delta = (scale * ((x.float() @ A) @ B)).to(out.dtype)`.
  - TP Sharding:
    - `wq_a` (`[5120, r] -> [r, 1280]`) & `wkv` (`[5120, r] -> [r, 512]`): replicated (`fused_wqa_wkv`).
    - `wq_b` (`[1280, r] -> [r, 32768]`): `ColumnParallelLinear` -> slice `B` along output dim `[tp_rank*P : (tp_rank+1)*P]`; disable `_can_fuse_query_quant` on adapted layers so `qr` stays BF16.
    - `wo_a.g0..g7` (`[8, 4096, r] -> [8, r, 1024]`): `ColumnParallelLinear` sharded by `n_local_groups = 8 // tp_size`; set `wo_a.requires_unquantized_input = True` (disables fused SM100 `wo_a` and RopeQuant); compute BF16 `x_groups = wo_a.grouped_input(...)` and add per-local-group LoRA delta onto `z` before `wo_b`.
    - `wo_b` (`[8192, r] -> [r, 5120]`): `RowParallelLinear` -> slice `A` along input dim `[tp_rank*P : (tp_rank+1)*P]`; all-reduce delta iff `wo_b.reduce_results` is True (otherwise add directly to rank-local partial sum).
    - `shared_experts.{w1, w3, w2}`: disable `has_fused_shared_experts` on adapted layers; zero-pad `w1.B`, `w3.B`, and `w2.A` along intermediate axis (`2304 -> tp_size * inter_local`, e.g. `2560` at `TP=4` for block-FP8 128-alignment) before TP slicing; all-reduce `w2` delta iff `down_proj.reduce_results` is True.

### 2.5 Explicitly Guarded / Disabled Bypass Paths
When `dsv41_loop` is enabled (`DSV41_LOOP_DEPTH > 1` or `DSV41_LOOP_DIR` set):
1. `specialized_decode = None` (prevents CUTE/Ampere decode executor from bypassing `DeepseekV4Model.forward`).
2. `swa_bounded_replay = False` / `decoder_replay_layers = None` (prevents replay wrapper from bypassing loop).
3. `use_sequence_parallel = False` (matches `Inkling2LoopModel.seq_parallel_paths = False`).
4. `--enforce-eager` and `--no-swa-bounded-replay` required on CLI (so EngineCore, Scheduler, and all Workers agree on SWA KV layout and no CUDA graph freezes per-pass SWA pointers).
5. `accepts_unnormed_unroped_query` asserted `False` on adapted layers; `_select_dsv4_attn_cls` overrides `DeepseekV4MegaAttnAttention` / `DeepseekV41HopperAttention` -> `DeepseekV4FlashMLAAttention` (while SM120 keeps `DeepseekV4FlashInferSM120Attention`).

### 2.6 Empirical Hardware Physics & Evaluation Runner (`vLLM 0.34.1rc1`)
1. **Quantization transfer gate (`1.75-bpw` STQ adapter on FP8/MXFP4 base):** Adapters such as `R4-B'@100` and `R4-B'@200` were trained against `1.75-bpw` STQ activations, whereas `R5-A` is trained directly on official `MXFP4/MXFP8` weights. [`scripts/run_vllm_fullres_eval.sh`](scripts/run_vllm_fullres_eval.sh) always runs **Gate 0** first (`T=1 == T=2` with zeroed gates/LoRA across 3 greedy prompts) before launching full LiveCodeBench evaluations.
2. **Verified CUDA Memory Breakdown (`>= 94 GB/GPU` Strictly Required for TP=4):**
   - Verified live on `vLLM 0.34.1rc1` (`8/8` CUDA plugin parity tests passing; `476 GiB` / `84` safetensors shards downloaded in `173.7s` via `hf_xet`).
   - `--engram-config '{"cpu_offload":true}'` pins **`47.20 GiB/rank` (`188.8 GiB` across 4 ranks across Engram layers `1` & `14`)** of Engram tables to host RAM (`>= 230 GiB` container cgroup RAM recommended; otherwise use `'{"disk_offload":true}'`).
   - **Why `4× H100 80GB` (`79.18 GiB/GPU`) OOMs while `4× >=94 GB` fits cleanly:** On Hopper `SM90` (`H100`), upstream `vLLM` dequantizes `DeepSeek-V4.1`'s `MXFP8` attention/shared linear layers to `BF16` at load (`MXFP8` lacks native `SM90` tensor-core support), yielding **`74.93 GiB/GPU` of loaded weights + `2.80 GiB/GPU` NCCL buffers = `78.08 GiB/GPU`** before `mxfp4` MoE weight repack (overflowing `79.18 GiB` by ~`240 MiB`; `UVAOffloader` `--cpu-offload-gb` skips quantized `mxfp4` tensors, offloading only `0.23 GiB`).
   - **Supported TP=4 targets:** `4× RTX PRO 6000` Blackwell (`96 GB × 4 = 384 GB` VRAM, native `SM120` `MXFP8/MXFP4` FlashInfer) or `4× H100 NVL` (`94 GB × 4 = 376 GB` VRAM, `~15.9 GiB/GPU` KV headroom even after `MXFP8 -> BF16` load dequantization) with `--kv-cache-dtype fp8_ds_mla`, `--max-model-len 32768`, `--max-num-seqs 14`, `--enforce-eager`, and `--no-swa-bounded-replay`.
3. **Single-Batch Straggler Optimization (`lcb_all33.txt`):** Running `smoke4` (`4`), `lcb_v6_20` (`20`), and `R13` (`13`) as three sequential batches pays the `30,000`-token hard-problem straggler floor `3×` per arm. [`scripts/run_vllm_fullres_eval.sh`](scripts/run_vllm_fullres_eval.sh) runs all **`33` unique deduplicated IDs** ([`../bench/lcb_all33.txt`](../bench/lcb_all33.txt), ordered with `smoke4` first) in a single `--concurrency 12` batch and slices exact per-subset Pass@1, token, wall-time, and `tok/s` metrics afterward.
