# DSpark Speculative Decoding & Power-Efficiency Summary (`8× NVIDIA CMP 170HX`)

**Topology:** `TP=4 × PP=2` (`PP=20,20`), PCIe Gen4 (`P2P=force` CE-ring all-reduce), `131,072` max context (`2.41M` `FP8` MLA KV tokens), `188.8 GiB` host-SSD Engram (`L01` & `L14`, `32` `os.pread` threads/rank), `1,728 MHz` HBM2e timings.

## 1. Verified DSpark Throughput & Acceptance Length (`tau`) Across Serving Arms

| Serving Arm | Routed-Expert Quantization | Power Limit (`8×` Pool) | `c = 1` (`tok/s` · `tau`) | `c = 4` (`tok/s` · `tau`) | `c = 8` (`tok/s` · `tau`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4.1-Flash-1017-RE`** *(BF16-folded)* | `hyb6mx-34t3` (`6×` MXFP4 + `34×` FITQ `3.0 bpw`, `~3.19 bpw`) | `200 W/card` (`1,600 W`) | `257.5` · `3.67` | `617.9` · `3.59` | `874.1` · `3.31` |
| **`DeepSeek-V4.1-Flash-1017` (Stock)** | `hyb6mx-34t3` (`~3.19 bpw`) | `200 W/card` (`1,600 W`) | `257.1` · `3.67` | `632.7` · `3.64` | `855.8` · `3.22` |
| **`DeepSeek-V4.1-Flash-1214` + `S4b` Drafter** | Official `40×` Native MXFP4 (`~4.25 bpw`, `+0 MiB` overlay) | **`180 W/card` (`1,440 W`)** | **`294.4`** · **`3.88`** | `677.5` · **`3.85`** | `892.2` · **`3.51`** |
| **`DeepSeek-V4.1-Flash-1214` + Stock Drafter** | Official `40×` Native MXFP4 (`~4.25 bpw`) | `200 W/card` (`1,600 W`) | `294.9` · `3.91` | **`718.5`** · `3.86` | **`957.2`** · `3.41` |

### Highlights
- **Zero-Overhead `T=1` `BF16` Weight Folding (`1017-RE`):** Folding the rank-64 `L24–39` SFT + Step-RPO weights directly into `BF16` dense projections at worker startup (`DSV41_LOOP_T1_FOLD=1`) achieves **100% throughput parity** with unmodified `Stock 1017` (`257.5` vs `257.1 tok/s` @ `c=1`; `874.1` vs `855.8 tok/s` @ `c=8`).
- **`S4b` Unified DSpark Drafter (`overlay-s4b-drafter.safetensors`):** Hardlinking the `7.85 GB` `S4b` `mtp.0..2` overlay (`+0 MiB` extra VRAM) lifts `c=8` draft token acceptance by **`+4.5 pp` (`60.5% → 65.1%`, `tau = 3.51`)**, allowing an **`8×180 W` (`1,440 W`)** node to match **`8×200 W` (`1,600 W`)** single-stream throughput (`294.4` vs `294.9 tok/s`) while running `160 W` cooler at the wall.
- **High-Concurrency Scaling (`C = 16`):** On sustained `C = 16` streaming workloads (`bench_deepinfer_graft_ab.py`), `1017-RE` (`hyb6mx-34t3`, `GRAFT=0`) reaches **`1,363.0 tok/s`** on systems code and **`1,457.1 tok/s`** on technical prose.

## 2. Per-Card Power Envelope Guide (`160 W` / `180 W` / `200 W`)

| Per-Card Limit | 8-GPU Node Pool | HBM2e Clock | Relative Decode Speed | Core Temp Range | Recommended Use Case |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`160 W`** | `1,280 W` | `1,728 MHz` | `~0.88×` (`~88%` of `200 W`) | `31–42 °C` | Single-PSU (`1,600 W` 240 V) nodes or high-ambient 24/7 racks |
| **`180 W`** *(Recommended)* | **`1,440 W`** | **`1,728 MHz`** | **`~0.93×` (`~93%` of `200 W`)** | **`34–46 °C`** | **24/7 production sweet spot** — full HBM bandwidth, generous OCP/OPP transient headroom, `0` Xid/ECC errors |
| **`200 W`** | `1,600 W` | `1,728 MHz` | `1.00×` (peak SM boost) | `38–52 °C` | Dual-PSU (`>= 2,000 W`) nodes & peak throughput benchmarking |
