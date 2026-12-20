#!/usr/bin/env python3
"""Generate standalone SM80 FITQ 1.0 SyAv (`Codebook = 5`) MoE kernel library (`_exl3_fitq.abi3.so`)
for 8-card `tp4pp2` (`5/5/4/4` 640/512 mixed-width per-expert rotation, `EP=4` 2304 whole experts,
and uniform 640/512 TP splits) directly from image-matched `csrc/exl3` sources.

Exports under `TORCH_LIBRARY(_exl3_fitq, m)` (coexisting cleanly with `_exl3_C` and `_exl3_hiacc`):
  - `moe_out_v2_try_fitq`, `moe_out_v2_try_mixed_fitq`, `moe_workspace_size_v2_try_fitq` (1..64 rows)
  - `moe_out_prefill_try_fitq`, `moe_out_prefill_try_mixed_fitq`, `moe_workspace_size_prefill_try_fitq` (65+ rows, hi/lo FP16)
  - `moe_out_prefill_hiacc_fitq`, `moe_out_prefill_hiacc_mixed_fitq` (65+ rows, fast single-half FP16)
  - `moe_out_fitq`, `moe_out_mixed_fitq` (any-row FP32-smem fallback)

Zero GPU needed to generate or compile (`CUDA_VISIBLE_DEVICES=""`, `TORCH_CUDA_ARCH_LIST="8.0"`).
"""
from __future__ import annotations

import sys
from pathlib import Path


def _sub_once(text: str, old: str, new: str, label: str = "") -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] Expected 1 occurrence, found {cnt} for:\n{old[:240]}")
    return text.replace(old, new, 1)


CODEC_FITQ_CUH = r"""#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace exl3_fitq {

constexpr int kFitqCodebook = 5;
constexpr float kFitqSyAvCentre = 32347.0f / 256.0f;  // 126.35546875f exact

template <int kBitsX2>
__host__ __device__ constexpr float fitq_syav_unit() {
  static_assert(kBitsX2 == 5 || kBitsX2 == 6, "FITQ SyAv supports t2p5 (5) and t3 (6)");
  return kBitsX2 == 5 ? 0.020539404824376106f : 0.02089974470436573f;
}

__device__ __forceinline__ float fitq_unit128_rt(int64_t bits_x2) {
  return bits_x2 == 5 ? (128.0f * 0.020539404824376106f) : (128.0f * 0.02089974470436573f);
}

__device__ __forceinline__ float fitq_unit_rt(int64_t bits_x2) {
  return bits_x2 == 5 ? 0.020539404824376106f : 0.02089974470436573f;
}

// Preserve IEEE-754 sign bit (+/-1.0f), including -0.0f underflow in svh = copysign(fp16(s_row), out_sign).
__device__ __forceinline__ float fitq_svh_sign(float s) {
  return (__float_as_uint(s) & 0x80000000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float fitq_svh_sign_h(__half h) {
  return (__half_as_ushort(h) & 0x8000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint32_t fitq_syav_k(int phase) {
  return phase == 0 ? 0x229C08B7u : phase == 1 ? 0x1721C301u : phase == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t fitq_syav_word(uint32_t state, uint32_t K) {
  const uint32_t r1 = state * K;
  return (r1 & 0x87878787u) * 0x11u + r1;
}

// Per-lane tail-biting 32-bit state window for FITQ 1.0 SyAv (64 steps, V=4, L=32):
// lane owns step0 = lane (row g, cols 4t..4t+3) and step1 = lane + 32 (row g+8, cols 4t..4t+3).
template <int kBitsX2>
struct FitqLaneWindow {
  static constexpr int kS = 2 * kBitsX2;
  static constexpr int kWords = 4 * kBitsX2;
  static constexpr int kTileHalfwords = 8 * kBitsX2;
  static constexpr int kRingBits = 64 * kS;
  static constexpr int kLoadWords = 4;

  int word[4];
  int shift;

  __device__ __forceinline__ explicit FitqLaneWindow(int lane) {
    const int b0_raw = (lane + 1) * kS - 32;
    const int b0 = b0_raw < 0 ? b0_raw + kRingBits : b0_raw;
    const int fw0_0 = b0 >> 5;
    const int fw1_0 = (fw0_0 + 1 < kWords) ? (fw0_0 + 1) : 0;
    const int half_w = kWords >> 1;
    const int fw0_1 = (fw0_0 + half_w < kWords) ? (fw0_0 + half_w) : (fw0_0 - half_w);
    const int fw1_1 = (fw1_0 + half_w < kWords) ? (fw1_0 + half_w) : (fw1_0 - half_w);
    word[0] = fw0_0;
    word[1] = fw1_0;
    word[2] = fw0_1;
    word[3] = fw1_1;
    shift = b0 & 31;
  }
};

__device__ __forceinline__ uint32_t fitq_ring_word(const uint16_t* tile, int w, bool aligned) {
  if (aligned) return __ldg(reinterpret_cast<const uint32_t*>(tile) + w);
  return uint32_t(__ldg(tile + 2 * w)) | (uint32_t(__ldg(tile + 2 * w + 1)) << 16);
}

template <int kBitsX2>
__device__ __forceinline__ void load_fitq_lane_words(
    const uint16_t* tile, const FitqLaneWindow<kBitsX2>& window, bool aligned,
    uint32_t (&words)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    words[i] = fitq_ring_word(tile, window.word[i], aligned);
  }
}

// Exact IEEE-754 FP16 Method-D conversion of two packed u8 codes -> half2((q - 32347/256) / 128).
// Notice: 1024 + q, -1150.0 (0xE47E), 1/128 (0x2000), and -91/32768 (0x99B0) are all 100% bit-exact in FP16!
// Pre-H128 multiplies by (128.0f * fitq_syav_unit) * fabsf(svh) in FP32/FP64, preserving full 24-bit unit precision!
__device__ __forceinline__ uint32_t fitq_pair_to_half2_div128(uint32_t word32, int high_pair) {
  const uint32_t h1024 = __byte_perm(word32, 0x6464u, high_pair ? 0x5342u : 0x5140u);
  const uint32_t neg1150 = 0xE47EE47Eu;
  const uint32_t inv128  = 0x20002000u;
  const uint32_t neg91   = 0x99B099B0u;
  const __half2 diff = __hadd2(*reinterpret_cast<const __half2*>(&h1024),
                               *reinterpret_cast<const __half2*>(&neg1150));
  const __half2 res  = __hfma2(diff,
                               *reinterpret_cast<const __half2*>(&inv128),
                               *reinterpret_cast<const __half2*>(&neg91));
  return *reinterpret_cast<const uint32_t*>(&res);
}

// Decode m16n8k16 A-fragment of W^T (row = output col n in 0..15, col = input k in 0..15):
//   a[0] = (W[g,   2t],   W[g,   2t+1])
//   a[1] = (W[g+8, 2t],   W[g+8, 2t+1])
//   a[2] = (W[g,   2t+8], W[g,   2t+9])
//   a[3] = (W[g+8, 2t+8], W[g+8, 2t+9])
template <int kBitsX2>
__device__ __forceinline__ void decode_lane_fragment_fitq(
    const uint32_t (&words)[4], int shift, int lane, uint32_t (&a)[4]) {
  const uint32_t s0 = __funnelshift_l(words[1], words[0], shift);
  const uint32_t s1 = __funnelshift_l(words[3], words[2], shift);
  const int t = lane & 3;
  const uint32_t K = fitq_syav_k(t);
  const uint32_t a0 = fitq_syav_word(s0, K);
  const uint32_t a1 = fitq_syav_word(s1, K);

  const int g4 = lane & ~3;
  const int src_lo = g4 + (t >> 1);
  const int src_hi = src_lo + 2;
  const int hi_pair = t & 1;

  const uint32_t w_lo_r0 = __shfl_sync(0xffffffffu, a0, src_lo);
  const uint32_t w_lo_r8 = __shfl_sync(0xffffffffu, a1, src_lo);
  const uint32_t w_hi_r0 = __shfl_sync(0xffffffffu, a0, src_hi);
  const uint32_t w_hi_r8 = __shfl_sync(0xffffffffu, a1, src_hi);

  a[0] = fitq_pair_to_half2_div128(w_lo_r0, hi_pair);
  a[1] = fitq_pair_to_half2_div128(w_lo_r8, hi_pair);
  a[2] = fitq_pair_to_half2_div128(w_hi_r0, hi_pair);
  a[3] = fitq_pair_to_half2_div128(w_hi_r8, hi_pair);
}

// Direct FP32 tile unpack for gemm_fitq.cu shared-memory fallback (0 shuffles needed!):
// lane = 4*g + t directly produces row g (val0[0..3]) and row g+8 (val8[0..3]) at k = 4*t + 0..3!
template <int kBitsX2>
__device__ __forceinline__ void decode_lane_fp32_fitq(
    const uint32_t (&words)[4], int shift, int lane, float (&val0)[4], float (&val8)[4]) {
  constexpr float kUnit = fitq_syav_unit<kBitsX2>();
  constexpr float kNegBias = -kFitqSyAvCentre * kUnit;
  const uint32_t s0 = __funnelshift_l(words[1], words[0], shift);
  const uint32_t s1 = __funnelshift_l(words[3], words[2], shift);
  const uint32_t K = fitq_syav_k(lane & 3);
  const uint32_t a0 = fitq_syav_word(s0, K);
  const uint32_t a1 = fitq_syav_word(s1, K);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    val0[c] = fmaf(float((a0 >> (8 * c)) & 0xffu), kUnit, kNegBias);
    val8[c] = fmaf(float((a1 >> (8 * c)) & 0xffu), kUnit, kNegBias);
  }
}

}  // namespace exl3_fitq
"""


def gen_moe_v2_try_fitq(csrc_dir: Path) -> None:
    cu = (csrc_dir / "moe_v2_try.cu").read_text()
    cu = _sub_once(
        cu,
        '#include "moe_v2_try/codec_moe_v2.cuh"\n',
        '#include "moe_v2_try/codec_moe_v2.cuh"\n#include "codec_fitq.cuh"\n',
        "v2_include",
    )
    cu = _sub_once(
        cu,
        "if (meta[2] != kBitsX2 || meta[3] != 2) __trap();",
        "if (meta[2] != kBitsX2 || meta[3] != exl3_fitq::kFitqCodebook) __trap();",
        "v2_codebook_trap",
    )
    cu = _sub_once(
        cu,
        """  hadamard128_warp_f64(g, lane);
  hadamard128_warp_f64(u, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t col = base + 32 * i;
    double gv = __dmul_rn(g[i], double(gate_scale[i]));
    double uv = __dmul_rn(u[i], double(up_scale[i]));""",
        """  const double gu_u128 = double(exl3_fitq::fitq_unit128_rt(__ldg(routing.metadata + expert * 12 + 2)));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g[i] = __dmul_rn(g[i], __dmul_rn(double(fabsf(gate_scale[i])), gu_u128));
    u[i] = __dmul_rn(u[i], __dmul_rn(double(fabsf(up_scale[i])), gu_u128));
  }
  hadamard128_warp_f64(g, lane);
  hadamard128_warp_f64(u, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t col = base + 32 * i;
    double gv = __dmul_rn(g[i], double(exl3_fitq::fitq_svh_sign(gate_scale[i])));
    double uv = __dmul_rn(u[i], double(exl3_fitq::fitq_svh_sign(up_scale[i])));""",
        "v2_gu_svh",
    )
    cu = _sub_once(
        cu,
        """      hadamard128_warp_f64(x, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        values[r * 128 + lane + 32 * i] = __dmul_rn(x[i], double(scale[i]));
      }""",
        """      const double dn_u128 = double(exl3_fitq::fitq_unit128_rt(__ldg(routing.metadata + expert * 12 + 2 * 4 + 2)));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[i] = __dmul_rn(x[i], __dmul_rn(double(fabsf(scale[i])), dn_u128));
      }
      hadamard128_warp_f64(x, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        values[r * 128 + lane + 32 * i] = __dmul_rn(x[i], double(exl3_fitq::fitq_svh_sign(scale[i])));
      }""",
        "v2_down_svh",
    )
    cu = _sub_once(
        cu,
        """                                           int n0, int lane, const LaneWindow<kBitsX2>& window,
                                           unsigned char* ring, float* out) {
  using Ring = TileRing<kBitsX2>;""",
        """                                           int n0, int lane, const exl3_fitq::FitqLaneWindow<kBitsX2>& window,
                                           unsigned char* ring, float* out) {
  using Ring = exl3_fitq::FitqLaneWindow<kBitsX2>;""",
        "v2_lane_window_sig",
    )
    cu = _sub_once(
        cu,
        "load_lane_words<kBitsX2>(step + j * Ring::kTileHalfwords, window, false, words[j]);",
        "exl3_fitq::load_fitq_lane_words<kBitsX2>(step + j * Ring::kTileHalfwords, window, false, words[j]);",
        "v2_load_halves",
    )
    cu = _sub_once(
        cu,
        "decode_lane_fragment_mul1<kBitsX2>(words[j], window.shift, a);",
        "exl3_fitq::decode_lane_fragment_fitq<kBitsX2>(words[j], window.shift, lane, a);",
        "v2_decode_frag",
    )
    assert cu.count("const LaneWindow<kBitsX2> window(lane);") == 2
    cu = cu.replace(
        "const LaneWindow<kBitsX2> window(lane);",
        "const exl3_fitq::FitqLaneWindow<kBitsX2> window(lane);",
    )
    # Switch 5120 shapes from Bits<6, 4> -> Bits<6, 5> (FITQ t3 = 6, t2p5 = 5)
    assert cu.count("using Bits = std::integer_sequence<int, 6, 4>;") == 3
    cu = cu.replace(
        "using Bits = std::integer_sequence<int, 6, 4>;",
        "using Bits = std::integer_sequence<int, 6, 5>;",
    )
    cu = _sub_once(
        cu,
        """TORCH_LIBRARY_FRAGMENT(_exl3_C, m) {
  m.def("moe_out_v2_try(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit) -> ()");
  m.def("moe_out_v2_try_mixed(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit) -> ()");
  m.def("moe_workspace_size_v2_try(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3_try::moe_workspace_size);
}

TORCH_LIBRARY_IMPL(_exl3_C, CUDA, m) {
  m.impl("moe_out_v2_try", &exl3_try::moe_out);
  m.impl("moe_out_v2_try_mixed", &exl3_try::moe_out_mixed);
}""",
        """TORCH_LIBRARY(_exl3_fitq, m) {
  m.def("moe_out_v2_try_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit) -> ()");
  m.def("moe_out_v2_try_mixed_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit) -> ()");
  m.def("moe_workspace_size_v2_try_fitq(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3_try::moe_workspace_size);
}

TORCH_LIBRARY_IMPL(_exl3_fitq, CUDA, m) {
  m.impl("moe_out_v2_try_fitq", &exl3_try::moe_out);
  m.impl("moe_out_v2_try_mixed_fitq", &exl3_try::moe_out_mixed);
}""",
        "v2_torch_lib",
    )
    (csrc_dir / "moe_v2_try_fitq.cu").write_text(cu)


def _transform_prefill_base(cu: str) -> str:
    cu = _sub_once(
        cu,
        '#include "codec.cuh"\n',
        '#include "codec.cuh"\n#include "codec_fitq.cuh"\n',
        "pre_include",
    )
    cu = _sub_once(
        cu,
        "constexpr int kCodebook = 2;",
        "constexpr int kCodebook = exl3_fitq::kFitqCodebook;",
        "pre_codebook",
    )
    # 1. down_operand: scale by fabsf(svh) * (128 * unit) BEFORE H128, apply sign(svh) AFTER H128
    cu = _sub_once(
        cu,
        """    float v[kFull > 0 ? kFull : 1][16];
#pragma unroll
    for (int f = 0; f < kFull; ++f) {
      float g[16];
      float u[16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        load8(gate + 512 * f + lane_col + 64 * h, &g[8 * h]);
        load8(up + 512 * f + lane_col + 64 * h, &u[8 * h]);
      }
      hadamard128_group(g, lane);
      hadamard128_group(u, lane);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 512 * f + lane_col + 64 * h;
        float gs[8];
        float us[8];
        float ds[8];
        load8(gate_svh + col, vec, gs);
        load8(up_svh + col, vec, us);
        load8(down_suh + col, vec, ds);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[f][8 * h + j] = down_input(g[8 * h + j], u[8 * h + j], gs[j], us[j], ds[j], limit);
        }
      }
      hadamard128_group(v[f], lane);
    }
    float w[kTail > 0 ? kTail : 1][4];
#pragma unroll
    for (int t = 0; t < kTail; ++t) {
      if (narrow && t == kTail - 1) {   // not the expert's columns: zeros
#pragma unroll
        for (int i = 0; i < 4; ++i) w[t][i] = 0.0f;
        continue;
      }
      const int base = kTailBase + 128 * t;
      float g[4];
      float u[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        g[i] = gate[base + lane + 32 * i];
        u[i] = up[base + lane + 32 * i];
      }
      hadamard128_warp(g, lane);
      hadamard128_warp(u, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = base + lane + 32 * i;
        w[t][i] = down_input(g[i], u[i], __half2float(gate_svh[col]), __half2float(up_svh[col]),
                             __half2float(down_suh[col]), limit);
      }
      hadamard128_warp(w[t], lane);
    }""",
        """    constexpr float kU128 = 128.0f * exl3_fitq::fitq_syav_unit<C::kBitsX2>();
    float v[kFull > 0 ? kFull : 1][16];
#pragma unroll
    for (int f = 0; f < kFull; ++f) {
      float g[16];
      float u[16];
      float gs[16];
      float us[16];
      float ds[16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 512 * f + lane_col + 64 * h;
        load8(gate + col, &g[8 * h]);
        load8(up + col, &u[8 * h]);
        load8(gate_svh + col, vec, &gs[8 * h]);
        load8(up_svh + col, vec, &us[8 * h]);
        load8(down_suh + col, vec, &ds[8 * h]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          g[8 * h + j] = __fmul_rn(g[8 * h + j], __fmul_rn(fabsf(gs[8 * h + j]), kU128));
          u[8 * h + j] = __fmul_rn(u[8 * h + j], __fmul_rn(fabsf(us[8 * h + j]), kU128));
        }
      }
      hadamard128_group(g, lane);
      hadamard128_group(u, lane);
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        v[f][k] = down_input(g[k], u[k], exl3_fitq::fitq_svh_sign(gs[k]),
                             exl3_fitq::fitq_svh_sign(us[k]), ds[k], limit);
      }
      hadamard128_group(v[f], lane);
    }
    float w[kTail > 0 ? kTail : 1][4];
#pragma unroll
    for (int t = 0; t < kTail; ++t) {
      if (narrow && t == kTail - 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) w[t][i] = 0.0f;
        continue;
      }
      const int base = kTailBase + 128 * t;
      float g[4];
      float u[4];
      float gs_t[4];
      float us_t[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = base + lane + 32 * i;
        gs_t[i] = __half2float(gate_svh[col]);
        us_t[i] = __half2float(up_svh[col]);
        g[i] = __fmul_rn(gate[col], __fmul_rn(fabsf(gs_t[i]), kU128));
        u[i] = __fmul_rn(up[col], __fmul_rn(fabsf(us_t[i]), kU128));
      }
      hadamard128_warp(g, lane);
      hadamard128_warp(u, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = base + lane + 32 * i;
        w[t][i] = down_input(g[i], u[i], exl3_fitq::fitq_svh_sign(gs_t[i]),
                             exl3_fitq::fitq_svh_sign(us_t[i]), __half2float(down_suh[col]), limit);
      }
      hadamard128_warp(w[t], lane);
    }""",
        "pre_down_operand",
    )
    # 2. run_tile: FitqLaneWindow & decode_lane_fragment_fitq
    cu = _sub_once(
        cu,
        "using Ring = TileRing<S::kBitsX2>;",
        "using Ring = exl3_fitq::FitqLaneWindow<S::kBitsX2>;",
        "pre_ring_typedef",
    )
    cu = _sub_once(
        cu,
        "const LaneWindow<S::kBitsX2> window(lane);",
        "const exl3_fitq::FitqLaneWindow<S::kBitsX2> window(lane);",
        "pre_lane_window",
    )
    cu = _sub_once(
        cu,
        "decode_fragment<S::kBitsX2>(words, shift, a[j]);",
        "exl3_fitq::decode_lane_fragment_fitq<S::kBitsX2>(words, shift, lane, a[j]);",
        "pre_decode_frag",
    )
    # 3. combine: scale by fabsf(svh) * (128 * unit) BEFORE H128, apply sign(svh) AFTER H128
    cu = _sub_once(
        cu,
        """      float v[16];
      load8(src, v);
      load8(src + 64, v + 8);
      hadamard128_group(v, lane);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float s[8];
        load8(svh + base + 64 * h, vec, s);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const double value = __fmul_rn(v[8 * h + j], s[j]);
          sum[8 * h + j] = fma(value, weight, sum[8 * h + j]);
        }
      }""",
        """      constexpr float kU128 = 128.0f * exl3_fitq::fitq_syav_unit<C::kBitsX2>();
      float v[16];
      float s_all[16];
      load8(src, v);
      load8(src + 64, v + 8);
      load8(svh + base, vec, s_all);
      load8(svh + base + 64, vec, s_all + 8);
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        v[k] = __fmul_rn(v[k], __fmul_rn(fabsf(s_all[k]), kU128));
      }
      hadamard128_group(v, lane);
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const double value = __fmul_rn(v[k], exl3_fitq::fitq_svh_sign(s_all[k]));
        sum[k] = fma(value, weight, sum[k]);
      }""",
        "pre_combine",
    )
    # 4. Instantiate bits_x2 = 6 and 5
    cu = _sub_once(
        cu,
        """#define EXL3_MOE_PREFILL_CONFIGS(X)                                                            \\
  X(5120, 2304, 6) X(5120, 2304, 4) X(5120, 640, 6) X(5120, 640, 4) X(5120, 512, 6)            \\
      X(5120, 512, 4)
#define EXL3_MOE_PREFILL_MIXED_CONFIGS(X) X(5120, 640, 6) X(5120, 640, 4)""",
        """#define EXL3_MOE_PREFILL_CONFIGS(X)                                                            \\
  X(5120, 2304, 6) X(5120, 2304, 5) X(5120, 640, 6) X(5120, 640, 5) X(5120, 512, 6)            \\
      X(5120, 512, 5)
#define EXL3_MOE_PREFILL_MIXED_CONFIGS(X) X(5120, 640, 6) X(5120, 640, 5)""",
        "pre_configs",
    )
    return cu


def gen_moe_prefill_fitq(csrc_dir: Path) -> None:
    raw = (csrc_dir / "moe_prefill_try.cu").read_text()
    base = _transform_prefill_base(raw)

    # 1) Full hi/lo FP16 prefill (moe_prefill_try_fitq.cu)
    cu_try = _sub_once(
        base,
        '#include "moe_prefill_try.h"\n',
        '#include "moe_prefill_try.h"\nnamespace exl3 { int64_t moe_workspace_size_prefill_try_fitq(int64_t, int64_t, int64_t, int64_t, int64_t); }\n',
        "pre_try_decl",
    )
    cu_try = cu_try.replace("namespace moe_prefill_try", "namespace moe_prefill_try_fitq")
    cu_try = cu_try.replace("moe_prefill_try::", "moe_prefill_try_fitq::")
    cu_try = _sub_once(
        cu_try,
        """TORCH_LIBRARY_FRAGMENT(_exl3_C, m) {
  m.def("moe_out_prefill_try(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_prefill_try_mixed(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  // Host arithmetic: a catch-all CPU function that never touches a device.
  m.def("moe_workspace_size_prefill_try(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3::moe_workspace_size_prefill_try);
}

TORCH_LIBRARY_IMPL(_exl3_C, CUDA, m) {
  m.impl("moe_out_prefill_try", &exl3::moe_out_prefill_try);
  m.impl("moe_out_prefill_try_mixed", &exl3::moe_out_prefill_try_mixed);
}""",
        """TORCH_LIBRARY_FRAGMENT(_exl3_fitq, m) {
  m.def("moe_out_prefill_try_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_prefill_try_mixed_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_workspace_size_prefill_try_fitq(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3::moe_workspace_size_prefill_try_fitq);
}

TORCH_LIBRARY_IMPL(_exl3_fitq, CUDA, m) {
  m.impl("moe_out_prefill_try_fitq", &exl3::moe_out_prefill_try_fitq);
  m.impl("moe_out_prefill_try_mixed_fitq", &exl3::moe_out_prefill_try_mixed_fitq);
}""",
        "pre_try_torch_lib",
    )
    cu_try = cu_try.replace("moe_workspace_size_prefill_try(", "moe_workspace_size_prefill_try_fitq(")
    cu_try = _sub_once(cu_try, "void moe_out_prefill_try(", "void moe_out_prefill_try_fitq(", "pre_try_fn1")
    cu_try = _sub_once(cu_try, "void moe_out_prefill_try_mixed(", "void moe_out_prefill_try_mixed_fitq(", "pre_try_fn2")
    (csrc_dir / "moe_prefill_try_fitq.cu").write_text(cu_try)

    # 2) Fast hiacc (+11% prefill) single-half FP16 variant (moe_prefill_hiacc_fitq.cu)
    NL = "\n"
    cu_hi = _sub_once(
        base,
        NL.join((
            "          float d[4];",
            "          mma(a[j], bg[2], bg[3], zero, d);",
            "          mma(a[j], bg[0], bg[1], d, d);",
            "#pragma unroll",
            "          for (int i = 0; i < 4; ++i) sum[j][g][i] = __fadd_rn(sum[j][g][i], d[i]);",
            "",
        )),
        NL.join((
            "          mma(a[j], bg[0], bg[1], sum[j][g], sum[j][g]);",
            "",
        )),
        "hiacc_mma",
    )
    cu_hi = _sub_once(cu_hi, "      copy16_to(b_dst + stage + 8192, src0 + S::kK, size0);" + NL, "", "hiacc_c0")
    cu_hi = _sub_once(cu_hi, "      copy16_to(b_dst + stage + 12288, src1 + S::kK, size1);" + NL, "", "hiacc_c1")
    cu_hi = _sub_once(cu_hi, "  uint32_t l[4];" + NL, "", "hiacc_l4")
    cu_hi = _sub_once(
        cu_hi,
        "    l[q] = pack_halves(__float2half_rn(__fsub_rn(y0, __half2float(h0)))," + NL
        + "                       __float2half_rn(__fsub_rn(y1, __half2float(h1))));" + NL,
        "",
        "hiacc_pack",
    )
    cu_hi = _sub_once(
        cu_hi,
        "  *reinterpret_cast<uint4*>(lo) = make_uint4(l[0], l[1], l[2], l[3]);" + NL,
        "  (void)lo;" + NL,
        "hiacc_lo_store",
    )
    cu_hi = _sub_once(
        cu_hi,
        "        out[C::kIntermediate + k] = __float2half_rn(__fsub_rn(y, __half2float(h)));" + NL,
        "",
        "hiacc_out_lo",
    )
    cu_hi = _sub_once(
        cu_hi,
        '#include "moe_prefill_try.h"\n',
        '#include "moe_prefill_try.h"\nnamespace exl3 { int64_t moe_workspace_size_prefill_hiacc_fitq(int64_t, int64_t, int64_t, int64_t, int64_t); }\n',
        "hiacc_decl",
    )
    cu_hi = cu_hi.replace("namespace moe_prefill_try", "namespace moe_prefill_hiacc_fitq")
    cu_hi = cu_hi.replace("moe_prefill_try::", "moe_prefill_hiacc_fitq::")
    cu_hi = _sub_once(
        cu_hi,
        """TORCH_LIBRARY_FRAGMENT(_exl3_C, m) {
  m.def("moe_out_prefill_try(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_prefill_try_mixed(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  // Host arithmetic: a catch-all CPU function that never touches a device.
  m.def("moe_workspace_size_prefill_try(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3::moe_workspace_size_prefill_try);
}

TORCH_LIBRARY_IMPL(_exl3_C, CUDA, m) {
  m.impl("moe_out_prefill_try", &exl3::moe_out_prefill_try);
  m.impl("moe_out_prefill_try_mixed", &exl3::moe_out_prefill_try_mixed);
}""",
        """TORCH_LIBRARY_FRAGMENT(_exl3_fitq, m) {
  m.def("moe_out_prefill_hiacc_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_prefill_hiacc_mixed_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(_exl3_fitq, CUDA, m) {
  m.impl("moe_out_prefill_hiacc_fitq", &exl3::moe_out_prefill_hiacc_fitq);
  m.impl("moe_out_prefill_hiacc_mixed_fitq", &exl3::moe_out_prefill_hiacc_mixed_fitq);
}""",
        "hiacc_torch_lib",
    )
    cu_hi = cu_hi.replace("moe_workspace_size_prefill_try(", "moe_workspace_size_prefill_hiacc_fitq(")
    cu_hi = _sub_once(cu_hi, "void moe_out_prefill_try(", "void moe_out_prefill_hiacc_fitq(", "hiacc_fn1")
    cu_hi = _sub_once(cu_hi, "void moe_out_prefill_try_mixed(", "void moe_out_prefill_hiacc_mixed_fitq(", "hiacc_fn2")
    (csrc_dir / "moe_prefill_hiacc_fitq.cu").write_text(cu_hi)


def gen_moe_fallback_fitq(csrc_dir: Path) -> None:
    # Standalone library has its own symbol table: keep namespace exl3 so gemm.cuh / ops.h match 1:1
    gemm = (csrc_dir / "gemm.cu").read_text()
    gemm = _sub_once(
        gemm,
        '#include "gemm.cuh"\n#include "ops.h"\n',
        '#include "gemm.cuh"\n#include "ops.h"\n#include "codec_fitq.cuh"\n',
        "fb_gemm_inc",
    )
    gemm = _sub_once(
        gemm,
        """#define EXL3_FORMATS(X) \\
  X(2, 1) X(4, 1) X(6, 1) X(8, 1) X(10, 1) X(12, 1) X(14, 1) X(16, 1) \\
  X(2, 2) X(3, 2) X(4, 2) X(5, 2) X(6, 2) X(7, 2) X(8, 2) X(10, 2) \\
  X(12, 2) X(14, 2) X(16, 2)""",
        "#define EXL3_FORMATS(X) X(5, 5) X(6, 5)",
        "fb_formats",
    )
    gemm = _sub_once(
        gemm,
        "using Ring = TileRing<kBitsX2>;",
        "using Ring = exl3_fitq::FitqLaneWindow<kBitsX2>;",
        "fb_ring",
    )
    gemm = _sub_once(
        gemm,
        "const LaneWindow<kBitsX2> window(lane);",
        "const exl3_fitq::FitqLaneWindow<kBitsX2> window(lane);",
        "fb_win",
    )
    gemm = _sub_once(
        gemm,
        """      load_lane_words<kBitsX2>(trellis + index * Ring::kTileHalfwords, window, aligned,
                               words[t]);""",
        """      exl3_fitq::load_fitq_lane_words<kBitsX2>(trellis + index * Ring::kTileHalfwords, window, aligned,
                                               words[t]);""",
        "fb_load",
    )
    gemm = _sub_once(
        gemm,
        """      float value[8];
      decode_lane<kBitsX2, kCodebook>(words[t], window.shift, value);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s.w[buffer][tile_row * 16 + lane_tile_row(lane, j)]
           [tile_col * 16 + lane_tile_col(lane, j)] = value[j];
      }""",
        """      float val0[4], val8[4];
      exl3_fitq::decode_lane_fp32_fitq<kBitsX2>(words[t], window.shift, lane, val0, val8);
      const int g_n = lane >> 2;
      const int t_k = 4 * (lane & 3);
#pragma unroll
      for (int c_i = 0; c_i < 4; ++c_i) {
        s.w[buffer][tile_row * 16 + t_k + c_i][tile_col * 16 + g_n] = val0[c_i];
        s.w[buffer][tile_row * 16 + t_k + c_i][tile_col * 16 + g_n + 8] = val8[c_i];
      }""",
        "fb_stash",
    )
    (csrc_dir / "gemm_fitq.cu").write_text(gemm)

    moe = (csrc_dir / "moe.cu").read_text()
    moe = _sub_once(
        moe,
        '#include "gemm.cuh"\n',
        '#include "gemm.cuh"\n#include "codec_fitq.cuh"\n',
        "fb_moe_inc",
    )
    moe = _sub_once(
        moe,
        """    float g[4];
    float u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      g[i] = gate[assignment * ipad + base + 32 * i];
      u[i] = up[assignment * ipad + base + 32 * i];
    }
    hadamard128_warp(g, lane);
    hadamard128_warp(u, lane);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int64_t col = base + 32 * i;
      float gv = __fmul_rn(g[i], __half2float(gate_svh[col]));
      float uv = __fmul_rn(u[i], __half2float(up_svh[col]));""",
        """    float g[4];
    float u[4];
    float gs[4];
    float us[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int64_t col = base + 32 * i;
      gs[i] = __half2float(gate_svh[col]);
      us[i] = __half2float(up_svh[col]);
      g[i] = __fmul_rn(gate[assignment * ipad + col], fabsf(gs[i]));
      u[i] = __fmul_rn(up[assignment * ipad + col], fabsf(us[i]));
    }
    hadamard128_warp(g, lane);
    hadamard128_warp(u, lane);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int64_t col = base + 32 * i;
      float gv = __fmul_rn(g[i], exl3_fitq::fitq_svh_sign(gs[i]));
      float uv = __fmul_rn(u[i], exl3_fitq::fitq_svh_sign(us[i]));""",
        "fb_moe_gu",
    )
    moe = _sub_once(
        moe,
        """      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = down[assignment * hpad + base + 32 * i];
      hadamard128_warp(v, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float value = __fmul_rn(v[i], __half2float(svh[base + 32 * i]));
        sum[i] = __fmaf_rn(value, weight, sum[i]);
      }""",
        """      float v[4];
      float ds[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ds[i] = __half2float(svh[base + 32 * i]);
        v[i] = __fmul_rn(down[assignment * hpad + base + 32 * i], fabsf(ds[i]));
      }
      hadamard128_warp(v, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float value = __fmul_rn(v[i], exl3_fitq::fitq_svh_sign(ds[i]));
        sum[i] = __fmaf_rn(value, weight, sum[i]);
      }""",
        "fb_moe_down",
    )
    moe += """
TORCH_LIBRARY_FRAGMENT(_exl3_fitq, m) {
  m.def("moe_out_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, Tensor(a!) out, Tensor(b!) workspace, "
        "float swiglu_limit=0.0) -> ()");
  m.def("moe_out_mixed_fitq(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, Tensor(a!) out, Tensor(b!) workspace, "
        "float swiglu_limit=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(_exl3_fitq, CUDA, m) {
  m.impl("moe_out_fitq", &exl3::moe_out);
  m.impl("moe_out_mixed_fitq", &exl3::moe_out_mixed);
}
"""
    (csrc_dir / "moe_fitq.cu").write_text(moe)


def gen_build_fitq(csrc_dir: Path) -> None:
    b = (csrc_dir / "build_standalone.py").read_text()
    b = _sub_once(b, 'NAME = "_exl3_C"', 'NAME = "_exl3_fitq"', "build_name")
    start = b.index("SOURCES = (")
    end = b.index(")\n", start) + 2
    new_sources = (
        'SOURCES = (\n'
        '    "moe_v2_try_fitq.cu",\n'
        '    "moe_prefill_try_fitq.cu",\n'
        '    "moe_prefill_hiacc_fitq.cu",\n'
        '    "gemm_fitq.cu",\n'
        '    "moe_fitq.cu",\n'
        ')\n'
    )
    b = b[:start] + new_sources + b[end:]
    (csrc_dir / "build_fitq.py").write_text(b)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: gen_fitq_tp4.py <csrc/exl3 dir>")
    csrc_dir = Path(sys.argv[1]).resolve()
    (csrc_dir / "codec_fitq.cuh").write_text(CODEC_FITQ_CUH)
    gen_moe_v2_try_fitq(csrc_dir)
    gen_moe_prefill_fitq(csrc_dir)
    gen_moe_fallback_fitq(csrc_dir)
    gen_build_fitq(csrc_dir)
    print(f"[gen_fitq_tp4] Generated codec_fitq.cuh + 5 FITQ SM80 sources + build_fitq.py in {csrc_dir}")


if __name__ == "__main__":
    main()

