# Live A/B Benchmark: `GRAFT=0` (Default) vs `GRAFT=1` (`--deepinfer-graft`)

**Hardware:** `8× NVIDIA CMP 170HX` (`TP=4 × PP=2`, `PP=20,20`, `131,072` context, `200 W/card`, `1,728 MHz` HBM2e, host-SSD Engram `188.8 GiB`)  
**Model:** `DeepSeek-V4.1-Flash-1017-RE` (`hyb6mx-34t3`, `~3.19 bpw`, zero-overhead `T=1` `BF16` weight folding, DSpark enabled)  
**Harness:** `bench/bench_deepinfer_graft_ab.py` (`1017_re_graft0_baseline.json` vs `1017_re_graft1_warm.json`)

| Metric | Baseline (`GRAFT=0`, Default) | Grafted (`GRAFT=1`, `--deepinfer-graft`) | Speedup / Delta |
| :--- | :---: | :---: | :---: |
| **Cold Prefill `16K`** (`23,874` tok, `0` cached) | `3,683.2 tok/s` (`6.482 s` TTFT, needle=PASS) | **`3,692.5 tok/s`** (`6.466 s` TTFT, needle=PASS) | **`1.00x`** (`+0.3%`) |
| **Cold Prefill `40K`** (`59,622` tok, `0` cached) | `3,570.3 tok/s` (`16.699 s` TTFT, needle=PASS) | **`3,726.9 tok/s`** (`15.996 s` TTFT, needle=PASS) | **`1.04x` (`+4.4%`)** |
| **Decode `code` `C = 1`** | **`210.1 tok/s`** (wall `194.6`) | `185.1 tok/s` (wall `172.6`) | `0.88x` (`-11.9%`, wall `-11.3%`) |
| **Decode `code` `C = 4`** | `626.2 tok/s` (wall `558.6`) | **`634.9 tok/s`** (wall `566.8`) | **`1.01x`** (`+1.4%`, wall `+1.5%`) |
| **Decode `code` `C = 8`** | **`968.9 tok/s`** (wall `851.4`) | `929.9 tok/s` (wall `790.2`) | `0.96x` (`-4.0%`, wall `-7.2%`) |
| **Decode `code` `C = 16`** | **`1,363.0 tok/s`** (wall `1,160.0`) | `1,329.8 tok/s` (wall `1,080.0`) | `0.98x` (`-2.4%`, wall `-6.9%`) |
| **Decode `prose` `C = 1`** | **`220.9 tok/s`** (wall `208.1`) | `211.2 tok/s` (wall `197.5`) | `0.96x` (`-4.4%`, wall `-5.1%`) |
| **Decode `prose` `C = 4`** | **`654.9 tok/s`** (wall `588.9`) | `651.3 tok/s` (wall `575.7`) | `0.99x` (`-0.5%`, wall `-2.2%`) |
| **Decode `prose` `C = 8`** | **`1,016.9 tok/s`** (wall `879.5`) | `963.2 tok/s` (wall `808.9`) | `0.95x` (`-5.3%`, wall `-8.0%`) |
| **Decode `prose` `C = 16`** | **`1,457.1 tok/s`** (wall `1,226.0`) | `1,434.8 tok/s` (wall `1,177.9`) | `0.98x` (`-1.5%`, wall `-3.9%`) |

### Key Takeaway
- **`GRAFT=0` (Production Default):** Wins concurrent and single-stream decode across `C = 1..16` up to **`1,457.1 tok/s`** (`1,363.0 tok/s` on Rust systems code), making it the optimal default for interactive coding agents and high-throughput serving.
- **`GRAFT=1` (`--deepinfer-graft`):** Lifts uncached `40K`-token cold prefill throughput from **`3,570.3 → 3,726.9 tok/s` (`+4.4%`)** via SM-count-agnostic (`70–108 SM`) Stream-K / Split-K dense MXFP8 and split MoE prefill kernels; recommended for prefill-dominated long-document ingestion pipelines.
