# `dsv41-cmp170hx-serving` — Unified `8× NVIDIA CMP 170HX` Serving Stack for `DeepSeek-V4.1-Flash` (`1017-RE` & `1214` Native MXFP4)

Production `vLLM` + SM80 CUDA serving stack for running full-scale **`DeepSeek-V4.1-Flash`** (`1017-RE` Agentic SFT/Step-RPO, `1017` `hyb6mx-34t3` / `FITQ-3.0bpw` / `EXL3-2.9bpw`, and official `1214` `40×` Native `MXFP4` + `S4b` DSpark Drafter) at **`131,072`-token context** on a **single PCIe-only `8× NVIDIA CMP 170HX` node** (`GA100` `SM80`, `8 GB HBM2e × 8 = 64 GB` total VRAM, zero NVLink).

- **`294.4 tok/s` (`c = 1`) / `892.2 tok/s` (`c = 8`) at just `180 W/card` (`1,440 W` total)** on official `40×` Native `MXFP4` `DeepSeek-V4.1-Flash-1214` + zero-VRAM `S4b` DSpark drafter (`957.2 tok/s` @ `200 W/card`), with **`2.41M` `FP8` MLA KV tokens** (`18.4×` full `131K` concurrency).
- **`257.5 tok/s` (`c = 1`) / `874.1 tok/s` (`c = 8`) / `1,457.1 tok/s` (`c = 16`)** on **`DeepSeek-V4.1-Flash-1017-RE`** (`hyb6mx-34t3` `3.19 bpw`) via **zero-overhead `T = 1` `BF16` weight folding** (`DSV41_LOOP_T1_FOLD=1`), delivering **Opus 5.5 / Gemini 4 Hydrogen parity on Full `Cusp-52` (`47/52 = 90.4%`, `RE-32 90.6%`)** and **`58/120` `v0.4` (`18/30 = 60.0%` `Console-Shader-Bench`, `+23.3 pp` vs Stock)** with **0.0% serving latency penalty** vs stock weights.
- **`3,726.9 tok/s` cold uncached `40K` prefill (`+4.4%`)** with the optional SM-count-agnostic (`70–108 SM`) **`Deepinfer-SM80` v0.2** CUDA kernel graft (`--deepinfer-graft`).

---

## Ecosystem & Companion Repositories

| Component | Repository / Artifact | Release / Version |
| :--- | :--- | :--- |
| **Model Weights & Card (`1017-RE`)** | [`Gnasherrr/DeepSeek-V4.1-Flash-1017-RE`](https://huggingface.co/Gnasherrr/DeepSeek-V4.1-Flash-1017-RE) | Hugging Face Weights |
| **SFT / Step-RPO Recipe & 17-Suite Evaluation** | [`repeaterdroid/dsv41-flash-re`](https://github.com/repeaterdroid/dsv41-flash-re) | [`v1.0-1017-re`](https://github.com/repeaterdroid/dsv41-flash-re/releases/tag/v1.0-1017-re) |
| **`8× CMP 170HX` Unified Serving Stack** *(this repo)* | [`repeaterdroid/dsv41-cmp170hx-serving`](https://github.com/repeaterdroid/dsv41-cmp170hx-serving) | [`v1.0.0`](https://github.com/repeaterdroid/dsv41-cmp170hx-serving/releases/tag/v1.0.0) |
| **Agentic Reverse-Engineering & Shader Benchmark** | [`repeaterdroid/frontier-re-agent-bench`](https://github.com/repeaterdroid/frontier-re-agent-bench) | [`v0.4`](https://github.com/repeaterdroid/frontier-re-agent-bench/releases/tag/v0.4) |
| **Host Dynamic GPU Power-Pool Daemon** | [`repeaterdroid/gpu-power-pool`](https://github.com/repeaterdroid/gpu-power-pool) | Companion Hardware Tool |
| **CMP 170HX `1,728 MHz` HBM2e Timings Remapper** | [`repeaterdroid/cmp170hx-hbm-vhbm-timings-remapper`](https://github.com/repeaterdroid/cmp170hx-hbm-vhbm-timings-remapper) | Companion Hardware Tool |

*(For our earlier recurrent-depth looping research across `L24–35`, see [`repeaterdroid/dsv41-loop-rft`](https://github.com/repeaterdroid/dsv41-loop-rft).)*

---

## System Architecture (`TP=4 × PP=2` across `8× CMP 170HX`)

Each NVIDIA CMP 170HX provides an Ampere `GA100` (`SM80`) die with **`8 GB` of `1,728 MHz` HBM2e** (`~1.6 TB/s` memory bandwidth per card, **`~12.8 TB/s` aggregate HBM2e bandwidth** across 8 cards) over a PCIe-only bus without NVLink. Fitting a total ~`680 GiB` MoE + Engram checkpoint into `64 GB` of aggregate HBM2e with `131K` context and high-concurrency speculative decoding relies on five coordinated subsystems:

```mermaid
flowchart LR
    Client["OpenAI API Client / Agent Harness (:8000 /v1)"] --> Router["vLLM Engine Core + dsv41_loop Plugin"]

    subgraph Stage0["PP Stage 0 — TP=4 (GPUs 0..3, 32 GB HBM2e)"]
        direction TB
        S0L["Layers L00..L19 (PP=20,20 Single-Pass) or L00..L23 (PP=24,16 Loop)"]
        S0AR["PCIe Gen4 Copy-Engine (CE) Ring All-Reduce (4 Ranks)"]
        S0KV["FP8 MLA + SWA KV Pool (fp8_ds_mla, 2.41M Tokens @ 131K)"]
        S0L --- S0AR --- S0KV
    end

    subgraph Stage1["PP Stage 1 — TP=4 (GPUs 4..7, 32 GB HBM2e)"]
        direction TB
        S1L["Layers L20..L39 + BF16-Folded 1017-RE SFT (or Recurrent L24..35 + Coda L36..39)"]
        S1MTP["3-Layer MTP DSpark Drafter (mtp.0..2 / S4b Overlay, Adaptive K<=5..7)"]
        S1HEAD["Unquantized BF16 ParallelLMHead + Exact Rejection Sampling"]
        S1L --> S1MTP --> S1HEAD
    end

    subgraph NVMe["Host NVMe SSD / Optional Host RAM"]
        Engram["188.8 GiB Engram Lookup Tables (L01 & L14, 32 os.pread Threads/Rank + Row Cache)"]
    end

    Router --> Stage0
    Stage0 -- "PCIe P2P Activation Hand-off" --> Stage1
    Engram -- "Async os.pread / Pinned Host Cache" --> Stage0
    Stage1 --> Client
```

### Key Engineering Innovations in This Stack
1. **Zero-Overhead `T = 1` `BF16` Weight Folding (`--t1-only`, `DSV41_LOOP_T1_FOLD=1`):** Folds rank-64 `L24–39` SFT + Step-RPO weights (`DeepSeek-V4.1-Flash-1017-RE`) directly into `BF16` dense projections at worker initialization, keeping `PP=20,20`, full CUDA graphs, automatic prefix caching (APC), and DSpark active with **zero runtime LoRA hooks and zero latency overhead**.
2. **Official `1214` `40×` Native `MXFP4` Enablement (`--quant-flavor mxfp4-1214`):**
   - Guards unquantized `BF16` `compressor` (`fused_wkv_wgate`), `indexer` (`wk`), and `lm_head` modules in `patches/plugin/vllm_sm80/models/deepseek_v41/{sm80_attention.py,sm80_model.py}` against `ModelOptLinearMethod` quantization dispatch when `--load-format auto` loads official `1214` checkpoints.
   - `tools/assemble_1214_serve_view.py` constructs a zero-copy symlink/hardlink view stripping the 4 host-SSD Engram keys (`layers.{1,14}.engram.embed.{weight,scale}`) from `model.safetensors.index.json` while keeping `188.8 GiB` Engram shards streamed via `os.pread`, freeing **`2.41M` `FP8` KV tokens** across `64 GB` HBM2e.
3. **Zero-VRAM `S4b` Unified DSpark Drafter & `OU` Overlays (`--s4b-drafter`, `--ou-overlay`):** Verified SHA256 + header-checked hardlink overlays replacing `2,386` `mtp.0..2` tensors (`overlay-s4b-drafter.safetensors`, `+0 MiB` extra VRAM) for **`+4.5 pp` `c=8` draft acceptance (`60.5% → 65.1%`)**.
4. **Hybrid `hyb6mx-34t3` (`3.19 bpw`) & `FITQ 1.0 SyAv` (`Codebook = 5`) SM80 Kernels:** Combines `6` prose/reasoning-critical native `4.25 bpw` MXFP4 layers (`L09, L24, L25, L26, L28, L29`) with `34` `3.00 bpw` `FITQ 1.0 SyAv` layers (`_exl3_fitq.abi3.so`) and exact `FP8`/`BF16` attention/shared experts.
5. **SM-Count-Agnostic (`70–108 SM`) `Deepinfer-SM80` v0.2 Kernel Graft (`--deepinfer-graft`):** Runtime-toggleable (`VLLM_DEEPINFER_GRAFT=0|1`) Stream-K / Split-K dense MXFP8, split MoE prefill, and C++ Split-K `wo_a` kernels supporting heterogeneous `70-SM` / `76-SM` / `80-SM` CMP 170HX bins and `108-SM` A100s without recompilation.

---

## Throughput, Speculative Decoding & Power-Efficiency Benchmarks

### 1. DSpark Throughput & Draft Acceptance Length (`tau`)

Measured on `8× CMP 170HX` (`TP=4 × PP=2`, `PP=20,20`, `131K` context, `1,728 MHz` HBM2e, host-SSD Engram; raw summaries in [`bench/results/dspark_throughput_summary.md`](bench/results/dspark_throughput_summary.md)):

| Serving Arm | Quantization Flavor | Power Limit (`8×` Pool) | `c = 1` (`tok/s` · `tau`) | `c = 4` (`tok/s` · `tau`) | `c = 8` (`tok/s` · `tau`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1017-RE` (R3 SFT, `BF16`-folded)** | `hyb6mx-34t3` (`~3.19 bpw`) | `200 W/card` (`1,600 W`) | `257.5` · `3.67` | `617.9` · `3.59` | `874.1` · `3.31` |
| **`Stock 1017` (Base)** | `hyb6mx-34t3` (`~3.19 bpw`) | `200 W/card` (`1,600 W`) | `257.1` · `3.67` | `632.7` · `3.64` | `855.8` · `3.22` |
| **`1214` MXFP4 + `S4b` Drafter** | Official `40×` MXFP4 (`~4.25 bpw`) | **`180 W/card` (`1,440 W`)** | **`294.4`** · **`3.88`** | `677.5` · **`3.85`** | `892.2` · **`3.51`** |
| **`1214` MXFP4 + Stock Drafter** | Official `40×` MXFP4 (`~4.25 bpw`) | `200 W/card` (`1,600 W`) | `294.9` · `3.91` | **`718.5`** · `3.86` | **`957.2`** · `3.41` |

### 2. `GRAFT=0` (Default) vs `GRAFT=1` (`--deepinfer-graft`) Prefill & Decode A/B

Measured via [`bench/bench_deepinfer_graft_ab.py`](bench/bench_deepinfer_graft_ab.py) on `1017-RE` (`hyb6mx-34t3`, `200 W/card`; full data in [`bench/results/deepinfer_graft_ab_warm.md`](bench/results/deepinfer_graft_ab_warm.md)):

| Workload | `GRAFT=0` (Default) | `GRAFT=1` (`--deepinfer-graft`) | Ratio / Delta | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Prefill `16K`** (`23,874` tok, uncached) | `3,683.2 tok/s` (`6.48 s` TTFT) | **`3,692.5 tok/s`** (`6.47 s` TTFT) | `1.00x` (`+0.3%`) | Tie |
| **Cold Prefill `40K`** (`59,622` tok, uncached) | `3,570.3 tok/s` (`16.70 s` TTFT) | **`3,726.9 tok/s`** (`16.00 s` TTFT) | **`1.04x` (`+4.4%`)** | **`GRAFT=1`** |
| **Decode `code` `C = 1 / 4 / 8 / 16`** | **`210.1`** / `626.2` / **`968.9`** / **`1,363.0 tok/s`** | `185.1` / **`634.9`** / `929.9` / `1,329.8 tok/s` | `0.88x` .. `1.01x` | **`GRAFT=0`** |
| **Decode `prose` `C = 1 / 4 / 8 / 16`** | **`220.9` / `654.9` / `1,016.9` / `1,457.1 tok/s`** | `211.2` / `651.3` / `963.2` / `1,434.8 tok/s` | `0.95x` .. `0.99x` | **`GRAFT=0`** |

> [!TIP]
> Keep the default **`GRAFT=0`** for interactive coding agents and concurrent decode workloads (up to **`1,457.1 tok/s`**). Pass **`--deepinfer-graft`** (`VLLM_DEEPINFER_GRAFT=1`) for prefill-heavy long-context ingestion (`+4.4%` at `40K` cold tokens).

### 3. Power Envelope & Hardware Tuning (`160 W` / `180 W` / `200 W`)

We pair this serving stack with two host-level utilities:
1. **[`repeaterdroid/cmp170hx-hbm-vhbm-timings-remapper`](https://github.com/repeaterdroid/cmp170hx-hbm-vhbm-timings-remapper):** Unlocks full **`1,728 MHz` HBM2e** memory clocks and tightened timings on CMP 170HX cards across all power limits (`160–200 W`), maximizing memory-bandwidth-bound MoE & MLA decode speed.
2. **[`repeaterdroid/gpu-power-pool`](https://github.com/repeaterdroid/gpu-power-pool):** Enforces a node-wide power budget (`/etc/gpu-power-limit.conf`, queried automatically by `scripts/launch_dsv41_server.sh` via `/usr/local/bin/gpu-boot-pl`) to prevent multi-GPU transient spikes from tripping single-rail PSU OCP/OPP:

| Per-Card Cap | 8-Card Node Pool | HBM2e Clock | Decode Scaling | GPU Core Temps | Operational Guidance |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`160 W`** | `1,280 W` | `1,728 MHz` | `~0.88×` | `31–42 °C` | Safe on `1,600 W` (240 V) single-PSU servers |
| **`180 W`** *(Recommended)* | **`1,440 W`** | **`1,728 MHz`** | **`~0.93×`** | **`34–46 °C`** | **24/7 production default (`BASE_W=180`)** — `0` Xids, `0` ECC errors, high PSU transient margin |
| **`200 W`** | `1,600 W` | `1,728 MHz` | `1.00×` | `38–52 °C` | Requires `>= 2,000 W` / dual-PSU power delivery |

### 4. Quantization Flavors & Quality Reference (`8× CMP 170HX`)

| `--quant-flavor` | Checkpoint Layout | Avg Routed `bpw` | Highlight Benchmarks *(full 17-suite report in [`dsv41-flash-re`](https://github.com/repeaterdroid/dsv41-flash-re))* |
| :--- | :--- | :---: | :--- |
| **`hyb6mx`** *(1017 Default)* | `6×` Native MXFP4 (`L09,24..26,28,29`) + `34×` FITQ `3.0 bpw` + exact FP8 | **`3.19 bpw`** | **`1017-RE`:** **`47/52 (90.4%)` Full `Cusp-52`** (ties Opus 5.5), **`58/120` `v0.4`** (**`18/30` `CSB`**, `+23.3 pp` vs Stock), `65.0%` `v0.3`, **`67.4%` `TB2`**, **`100%` `AIME 2025`**, **`100%` `RULER 128K`** |
| **`mxfp4-1214`** *(1214 Default)* | Official `40×` Native MXFP4 + FP8 + `S4b` / `OU` zero-copy overlays | **`4.25 bpw`** | **`1214` Base:** **`60/120 (50.0%)` `v0.4`** (**`19/30` `CSB`**, `10/12` RDNA2), **`93.7%` `LCB v6 Full`** (`95.0%` `all33`), **`100%` `AIME 2025`**, **`100%` `RULER 16K–128K`**, `91.4%` `GSM8K`, `2.41M` KV tokens |
| **`fitq`** | `40×` FITQ 1.0 SyAv (`Codebook = 5`, `3.00 bpw`) + exact FP8 | `3.00 bpw` | Maximum KV headroom on `1017` checkpoints with custom SM80 `_exl3_fitq.abi3.so` kernels |
| **`exl3`** | `40×` EXL3 (`Codebook = 2`, `2.90 bpw`) + exact FP8 | `2.90 bpw` | Upstream baseline hybrid format (`./start.sh` / `docker compose up`) |

---

## Quickstarts

### Prerequisites
- Linux x86_64 host with **`8× NVIDIA CMP 170HX`** (`GA100`, NVIDIA driver `>= 550`), Docker + NVIDIA Container Toolkit, and an NVMe SSD with `~700 GiB` free for checkpoints (`188.8 GiB` Engram tables stream directly from NVMe via `os.pread`, or auto-pin in RAM on `>= 256 GiB` hosts).
- Clone this repository:
  ```bash
  git clone https://github.com/repeaterdroid/dsv41-cmp170hx-serving.git
  cd dsv41-cmp170hx-serving
  ```

---

### Quickstart A — `DeepSeek-V4.1-Flash-1017-RE` on `hyb6mx-34t3` (Zero-Overhead `T=1` `BF16` Folding)

1. **Assemble the zero-copy `hyb6mx-34t3` (`3.19 bpw`) checkpoint** (combines official `1017` FP8/Engram + `6×` MXFP4 layers, `FITQ-3.0bpw` shards, and `EXL3` `mtp.0..2` drafter shards using container-path symlinks only):
   ```bash
   export MODELS_ROOT=/mnt/nvme_data/dsv41_1017_models
   export FITQ_SHARDS_HOST=/mnt/nvme_data/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw

   # Build 40x FITQ reference view, then upgrade 6 sensitive prose/reasoning layers to native MXFP4:
   python3 tools/assemble_hybrid_fitq_fp8.py
   python3 tools/assemble_hybrid_hyb6mx_34t3.py
   ```

2. **Download the `DeepSeek-V4.1-Flash-1017-RE` single-pass `BF16`-foldable weights** (from [`Gnasherrr/DeepSeek-V4.1-Flash-1017-RE`](https://huggingface.co/Gnasherrr/DeepSeek-V4.1-Flash-1017-RE) or [`repeaterdroid/dsv41-flash-re` Release `v1.0-1017-re`](https://github.com/repeaterdroid/dsv41-flash-re/releases/tag/v1.0-1017-re)):
   ```bash
   mkdir -p ./adapters/dsv41-1017-re
   curl -fL https://github.com/repeaterdroid/dsv41-flash-re/releases/download/v1.0-1017-re/dsv41-1017-re-bf16fold.tar.gz \
     | tar xz -C ./adapters/dsv41-1017-re --strip-components=1
   ```

3. **Launch `1017-RE` at `131K` context (`PP=20,20`, APC on, `DSV41_LOOP_T1_FOLD=1`):**
   ```bash
   MODELS_ROOT="${MODELS_ROOT}" \
   FITQ_SHARDS_HOST="${FITQ_SHARDS_HOST}" \
   bash scripts/launch_dsv41_server.sh \
     --quant-flavor hyb6mx \
     --adapter-dir ./adapters/dsv41-1017-re \
     --t1-only \
     --max-len 131072 \
     --port 8000
   ```
   *(Pass `--stock` instead of `--adapter-dir ... --t1-only` to run unmodified `Stock 1017` on the exact same `hyb6mx-34t3` weights.)*

---

### Quickstart B — Official `DeepSeek-V4.1-Flash-1214` (`40×` Native MXFP4 + `S4b` Unified DSpark Drafter)

1. **Place official `deepseek-ai/DeepSeek-V4.1-Flash-1214` and optional `S4b` / `OU` overlays on NVMe:**
   ```bash
   export NVME_MODELS_1214=/mnt/nvme_data/models_1214
   # Expected directories:
   #   ${NVME_MODELS_1214}/DeepSeek-V4.1-Flash-1214/          (64 base shards + 2 Engram shards + index)
   #   ${NVME_MODELS_1214}/s4b-overlay/                       (overlay-s4b-drafter.safetensors, s4b-index-delta.json, SHA256SUMS)
   ```

2. **Assemble the SHA256-verified zero-copy `1214` serving view** (strips the 4 SSD-loaded Engram keys from `model.safetensors.index.json` and hardlinks `overlay-s4b-drafter.safetensors` with `+0 MiB` extra VRAM):
   ```bash
   python3 tools/assemble_1214_serve_view.py --s4b-drafter
   # Optional: include OpenUncensored FP8 overlay as well:
   # python3 tools/assemble_1214_serve_view.py --s4b-drafter --ou-overlay
   ```

3. **Launch `1214` (`2.41M` `FP8` KV tokens @ `131K`, `294.4 / 677.5 / 892.2 tok/s` @ `180 W/card`):**
   ```bash
   NVME_MODELS_1214="${NVME_MODELS_1214}" \
   bash scripts/launch_dsv41_server.sh \
     --quant-flavor mxfp4-1214 \
     --stock \
     --s4b-drafter \
     --max-len 131072 \
     --port 8000
   ```

---

### Quickstart C — Dynamic-Depth Loop Serving (`T=0..3`) & Optional `Deepinfer-SM80` Prefill Graft

1. **Per-Request Dynamic Loop Depth (`--dynamic-loop`, `PP=24,16`):**
   When serving a multi-pass recurrent loop adapter (see [`repeaterdroid/dsv41-loop-rft`](https://github.com/repeaterdroid/dsv41-loop-rft)), `vllm_loop` supports per-request `T = 0..3` depth selection over the standard OpenAI API with per-depth CUDA graphs and isolated APC cache salts (`dsv41_t<T>`):
   ```bash
   bash scripts/launch_dsv41_server.sh \
     --quant-flavor hyb6mx \
     --adapter-dir /path/to/loop-adapter \
     --depth 3 \
     --dynamic-loop \
     --effort-auto \
     --port 8000
   ```
   Clients can select pass depth per request via model suffix (`"model": "dsv41-flash-t2"` or `"dsv41-flash-stock"`), effort tag (`"reasoning_effort": "high@t3"`), JSON body (`"loop_depth": 2`), or HTTP header (`X-Loop-Depth: 2`).

2. **Optional `Deepinfer-SM80` v0.2 Prefill Kernel Graft (`--deepinfer-graft`):**
   Add `--deepinfer-graft` to any `launch_dsv41_server.sh` invocation (or export `VLLM_DEEPINFER_GRAFT=1`) to activate the SM-count-agnostic (`70–108 SM`) Stream-K / Split-K prefill kernels, and benchmark A/B parity with `bench/bench_deepinfer_graft_ab.py`:
   ```bash
   # Preview exact Docker command & mounts on CPU without touching GPUs:
   bash scripts/launch_dsv41_server.sh --quant-flavor hyb6mx --stock --deepinfer-graft --dry-run

   # Run deterministic canary + 16K/40K cold prefill + C=1..16 decode benchmark against a live endpoint:
   python3 bench/bench_deepinfer_graft_ab.py \
     --url http://127.0.0.1:8000 \
     --label my_graft1_run \
     --out bench/results/my_graft1_run.json \
     --compare bench/results/1017_re_graft0_baseline.json
   ```

---

## Repository Layout

```text
.
├── scripts/
│   └── launch_dsv41_server.sh             # Unified 8x CMP 170HX launcher (--quant-flavor, --t1-only, --s4b-drafter, --deepinfer-graft)
├── tools/
│   ├── assemble_1214_serve_view.py        # Zero-copy 1214 MXFP4 index builder + SHA256-verified S4b/OU hardlink overlays
│   ├── assemble_hybrid_hyb6mx_34t3.py     # Zero-copy 1017 hyb6mx-34t3 (6x MXFP4 + 34x FITQ 3.0bpw + FP8) assembler
│   ├── assemble_hybrid_fitq_fp8.py        # Zero-copy 1017 all40-t3 (40x FITQ 3.0bpw + FP8) assembler
│   └── install_deepinfer_graft.py         # CPU-only installer for SM-count-agnostic (70-108 SM) DeepInfer-SM80 v0.2 kernel grafts
├── vllm_loop/                             # Zero-fork vLLM plugin: --t1-only BF16 weight folding & --dynamic-loop (T=0..3)
├── patches/
│   ├── plugin/vllm_sm80/                  # SM80 MLA/MoE/Engram patches + 1214 native MXFP4 compressor/indexer/lm_head guards
│   ├── engine/vllm/                       # vLLM engine patches & runtime-gated DeepInfer-SM80 dispatch
│   └── native/                            # Prebuilt SM80 CUDA extensions (_exl3_fitq, _exl3_hiacc, DeepInfer .so) & CUDA sources
├── bench/
│   ├── bench_deepinfer_graft_ab.py        # End-to-end canary, 16K/40K cold prefill, C=1..16 decode & DSpark metrics harness
│   └── results/                           # Verified DSpark c=1/4/8 summaries & GRAFT=0 vs GRAFT=1 live A/B artifacts
├── docker/                                # Pinned rootless OCI build & verification recipes (vllm-cmp170hx)
├── serve.sh / serve-loop.sh / start.sh    # Container entrypoints, PCIe P2P probe, and SSD/RAM Engram placement
├── LICENSE                                # MIT License
└── THIRD_PARTY_NOTICES                    # Upstream attributions & third-party licenses
```

---

## Acknowledgments & Upstream Foundations

- **[`Morrowmake/dsv41-flash-cmp170hx-recipe`](https://github.com/Morrowmake/dsv41-flash-cmp170hx-recipe):** Foundational `vllm-cmp170hx` OCI runtime, `vllm_sm80` Ampere `GA100` plugin, PCIe Gen4 copy-engine ring all-reduce, P2P verification probe, and `os.pread` SSD Engram streaming architecture.
- **[`HalfVulpes/Deepinfer-SM80`](https://github.com/HalfVulpes/Deepinfer-SM80):** Ampere SM80 Stream-K / Split-K dense MXFP8, MXFP4 MoE, and grouped `wo_a` CUDA kernels adapted into our runtime-toggleable `70–108 SM` graft.
- **[`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval):** Base `dsv41_loop` general vLLM plugin architecture extended here with `--t1-only` zero-overhead `BF16` weight folding and `--dynamic-loop`.
- **`darkmaniac7`:** MIT-licensed `S4b` unified `K=5..9` DSpark `mtp.0..2` drafter overlay (`overlay-s4b-drafter.safetensors`) and `OpenUncensored` FP8 index-delta overlay (`overlay-ou.safetensors`).
- **`Mbelli1` & `LibertAIDAI`:** `FITQ 1.0 SyAv` (`3.00 bpw`, Codebook 5) and `EXL3` (`2.90 bpw`) quantized `DeepSeek-V4.1-Flash-1017` shards.

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for upstream component licenses.
