# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Software emulation of DeepSeek-V4.1's activation quantize-dequantize.

The reference model rounds several activations through FP8 or FP4 and writes
the dequantized BF16 values back in place (``act_quant(..., inplace=True)`` and
``fp4_act_quant(..., inplace=True)`` in its kernel module). sm_80 has no FP8 or
FP4 instructions and Triton cannot emit ``fp8e4nv`` there, so these functions
reproduce the rounding arithmetically. Every result is exact: scales are powers
of two or E4M3 values, the element grids are E4M3 or E2M1, and their products
fit BF16, so the BF16 outputs equal the reference bit for bit.

``act_quant_qdq_fp8(x, block=32)`` -- the reference ``act_quant`` with UE8M0
scales: per block of ``block`` values along the last dim,
``amax = max(absmax, 1e-4)``,
``s = 2 ** ceil_log2(amax * fp32(1/448))`` (ceil_log2 in its bit form
``exp - 127 + (mantissa != 0)``),
``y = bf16(e4m3(clamp(x / s, -448, 448)) * s)`` with round-to-nearest-even.

``fp4_qdq(x, block, scale)`` -- the reference ``fp4_act_quant``:
``scale="e8m0"``: ``amax = max(absmax, 6 * 2**-126)``, a power-of-two scale
from ``amax * fp32(1/6)`` as above; ``scale="e4m3"``:
``amax = max(absmax, 6 * 2**-9)``, ``s = e4m3(amax / 6)`` (saturating at 448
like the CUDA ``satfinite`` cast); then ``y = bf16(e2m1(clamp(x / s, -6, 6))
* s)`` with E2M1 round-to-nearest-even on {0, .5, 1, 1.5, 2, 3, 4, 6}.

All divisions are IEEE (round-to-nearest) fp32 divisions.

The torch functions are the definition and run on any device. The ``*_triton``
launchers compute the same bits on CUDA; :func:`qdq_fp8` / :func:`qdq_fp4`
dispatch between the two by device.
"""

import torch
from triton.language.extra import libdevice

from vllm.triton_utils import tl, triton

FP8_MAX = 448.0
FP4_MAX = 6.0
# Reciprocals as the reference kernel holds them: fp32 constants it multiplies
# by. The Triton code below spells the same fp32 values out as literals.
_FP8_MAX_INV = float(torch.tensor(1.0 / FP8_MAX, dtype=torch.float32))
_FP4_MAX_INV = float(torch.tensor(1.0 / FP4_MAX, dtype=torch.float32))
assert _FP8_MAX_INV == 0.0022321429569274187
assert _FP4_MAX_INV == 0.1666666716337204
_FP8_AMAX_FLOOR = 1e-4
_FP4_E8M0_AMAX_FLOOR = 6 * 2.0**-126
_FP4_E4M3_AMAX_FLOOR = 6 * 2.0**-9

SCALE_FORMATS = ("e8m0", "e4m3")


# ---------------------------------------------------------------------------
# torch definition
# ---------------------------------------------------------------------------


def _pow2_ceil(a: torch.Tensor) -> torch.Tensor:
    """``2 ** (exp - 127 + (mantissa != 0))`` of positive normal fp32 ``a``."""
    bits = a.view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return (e << 23).view(torch.float32)


def _grid_spacing(a: torch.Tensor, min_exp: int, mant_bits: int) -> torch.Tensor:
    """fp32 holding the grid spacing at ``a`` (>= 0) of a format with
    ``mant_bits`` mantissa bits and smallest normal exponent ``min_exp``."""
    exp = ((a.view(torch.int32) >> 23) & 0xFF) - 127
    ulp_exp = torch.clamp(exp, min=min_exp) - mant_bits
    return ((ulp_exp + 127) << 23).view(torch.float32)


def round_e4m3(v: torch.Tensor) -> torch.Tensor:
    """fp32 -> fp32 on the E4M3 grid, round-to-nearest-even; ``|v| <= 448``.

    Normals have 3 mantissa bits from 2**-6 up, denormals step by 2**-9. The
    division by the power-of-two spacing is exact and ``torch.round`` rounds
    half to even, so this is the hardware cast for every finite input in range.
    """
    a = v.abs()
    ulp = _grid_spacing(a, -6, 3)
    return torch.copysign(torch.round(a / ulp) * ulp, v)


def round_e2m1(v: torch.Tensor) -> torch.Tensor:
    """fp32 -> fp32 on the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, RNE;
    ``|v| <= 6``."""
    a = v.abs()
    ulp = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0))
    return torch.copysign(torch.round(a / ulp) * ulp, v)


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    n = x.shape[-1]
    if n % block:
        raise ValueError(f"last dim {n} is not a multiple of the block {block}")
    return x.float().unflatten(-1, (n // block, block))


def act_quant_qdq_fp8(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Reference ``act_quant(x, block, "ue8m0", inplace=True)``; returns a new
    tensor of ``x``'s dtype."""
    xf = _blocks(x, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(_FP8_AMAX_FLOOR)
    s = _pow2_ceil(amax * _FP8_MAX_INV)
    q = round_e4m3((xf / s).clamp(-FP8_MAX, FP8_MAX))
    return (q * s).flatten(-2).to(x.dtype)


def fp4_scale(amax: torch.Tensor, scale: str) -> torch.Tensor:
    """The per-block fp32 scale of :func:`fp4_qdq` from the block absmax."""
    if scale == "e8m0":
        return _pow2_ceil(amax.clamp_min(_FP4_E8M0_AMAX_FLOOR) * _FP4_MAX_INV)
    if scale == "e4m3":
        a = amax.clamp_min(_FP4_E4M3_AMAX_FLOOR) / FP4_MAX
        return round_e4m3(a.clamp_max(FP8_MAX))
    raise ValueError(f"scale must be one of {SCALE_FORMATS}, got {scale!r}")


def fp4_qdq(x: torch.Tensor, block: int, scale: str = "e8m0") -> torch.Tensor:
    """Reference ``fp4_act_quant(x, block, inplace=True, scale_dtype=...)``;
    returns a new tensor of ``x``'s dtype."""
    xf = _blocks(x, block)
    s = fp4_scale(xf.abs().amax(-1, keepdim=True), scale)
    q = round_e2m1((xf / s).clamp(-FP4_MAX, FP4_MAX))
    return (q * s).flatten(-2).to(x.dtype)


# ---------------------------------------------------------------------------
# Triton
# ---------------------------------------------------------------------------


@triton.jit
def _pow2_ceil_tl(a):
    bits = a.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return (e << 23).to(tl.float32, bitcast=True)


@triton.jit
def _with_sign_of(r, v):
    """``r`` (>= 0) carrying the sign bit of ``v``, -0.0 included. Triton's
    unary minus is ``0 - r``, which turns a rounded-away -0.0 into +0.0; the
    hardware casts keep it."""
    sign = (v.to(tl.int32, bitcast=True) >> 31) << 31
    return (r.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _round_grid_tl(v, MIN_EXP: tl.constexpr, MANT_BITS: tl.constexpr):
    a = tl.abs(v)
    exp = ((a.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
    ulp_exp = tl.maximum(exp, MIN_EXP) - MANT_BITS
    ulp = ((ulp_exp + 127) << 23).to(tl.float32, bitcast=True)
    r = libdevice.rint(tl.div_rn(a, ulp)) * ulp
    return _with_sign_of(r, v)


@triton.jit
def round_e4m3_tl(v):
    """Triton twin of :func:`round_e4m3` (fp32 tile in, fp32 tile out)."""
    return _round_grid_tl(v, -6, 3)


@triton.jit
def round_e2m1_tl(v):
    """Triton twin of :func:`round_e2m1`."""
    a = tl.abs(v)
    ulp = tl.where(a < 2.0, 0.5, tl.where(a < 4.0, 1.0, 2.0))
    r = libdevice.rint(tl.div_rn(a, ulp)) * ulp
    return _with_sign_of(r, v)


@triton.jit
def qdq_fp8_tile(x):
    """FP8/UE8M0 qdq of an fp32 ``[rows, BLOCK]`` tile, one block per row.
    Returns fp32 values that are exact in BF16."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    s = _pow2_ceil_tl(amax * 0.0022321429569274187)  # fp32(1/448)
    v = tl.minimum(tl.maximum(tl.div_rn(x, s[:, None]), -448.0), 448.0)
    return round_e4m3_tl(v) * s[:, None]


@triton.jit
def qdq_fp4_tile(x, E4M3_SCALE: tl.constexpr):
    """FP4 qdq of an fp32 ``[rows, BLOCK]`` tile, one block per row."""
    amax = tl.max(tl.abs(x), axis=1)
    if E4M3_SCALE:
        # 0.01171875 == 6 * 2**-9
        a = tl.div_rn(tl.maximum(amax, 0.01171875), 6.0)
        s = round_e4m3_tl(tl.minimum(a, 448.0))
    else:
        # 7.052966104933725e-38 == 6 * 2**-126; 0.1666666716337204 == fp32(1/6)
        s = _pow2_ceil_tl(tl.maximum(amax, 7.052966104933725e-38) * 0.1666666716337204)
    v = tl.minimum(tl.maximum(tl.div_rn(x, s[:, None]), -6.0), 6.0)
    return round_e2m1_tl(v) * s[:, None]


@triton.jit(do_not_specialize=["num_blocks"])
def _qdq_kernel(
    x_ptr,
    y_ptr,
    num_blocks,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    MODE: tl.constexpr,  # 0 fp8/ue8m0, 1 fp4/e8m0, 2 fp4/e4m3
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    mask = (rows < num_blocks)[:, None]
    offs = rows[:, None] * BLOCK + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if MODE == 0:
        y = qdq_fp8_tile(x)
    else:
        y = qdq_fp4_tile(x, MODE == 2)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def _qdq_triton(x: torch.Tensor, block: int, mode: int) -> torch.Tensor:
    if x.shape[-1] % block:
        raise ValueError(f"last dim {x.shape[-1]} is not a multiple of {block}")
    src = x.contiguous()
    out = torch.empty_like(src)
    num_blocks = src.numel() // block
    if num_blocks:
        rows = 32
        _qdq_kernel[(triton.cdiv(num_blocks, rows),)](
            src, out, num_blocks, BLOCK=block, ROWS=rows, MODE=mode, num_warps=4
        )
    return out


def act_quant_qdq_fp8_triton(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """CUDA twin of :func:`act_quant_qdq_fp8` (same bits)."""
    return _qdq_triton(x, block, 0)


def fp4_qdq_triton(x: torch.Tensor, block: int, scale: str = "e8m0") -> torch.Tensor:
    """CUDA twin of :func:`fp4_qdq` (same bits)."""
    if scale not in SCALE_FORMATS:
        raise ValueError(f"scale must be one of {SCALE_FORMATS}, got {scale!r}")
    return _qdq_triton(x, block, 2 if scale == "e4m3" else 1)


def qdq_fp8(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """:func:`act_quant_qdq_fp8`, through Triton on CUDA tensors."""
    if x.is_cuda:
        return act_quant_qdq_fp8_triton(x, block)
    return act_quant_qdq_fp8(x, block)


def qdq_fp4(x: torch.Tensor, block: int, scale: str = "e8m0") -> torch.Tensor:
    """:func:`fp4_qdq`, through Triton on CUDA tensors."""
    if x.is_cuda:
        return fp4_qdq_triton(x, block, scale)
    return fp4_qdq(x, block, scale)


# ---------------------------------------------------------------------------
# Lossless 8-bit packed KV records (VLLM_DEEPSEEK_V41_MXFP8_KV)
# ---------------------------------------------------------------------------

SWA_PACKED_BYTES = 528   # 512 uint8 E4M3 + 16 uint8 UE8M0 (block=32)
COMP_PACKED_BYTES = 544  # 512 uint8 E4M3 + 32 uint8 E4M3  (block=16)
IDXK_PACKED_BYTES = 144  # 128 uint8 E4M3 + 4 uint8 UE8M0 + 12B align pad (block=32)


def packed_row_bytes(dim: int, block: int) -> int:
    raw = dim + dim // block
    return ((raw + 15) // 16) * 16


def encode_e4m3_u8(q: torch.Tensor) -> torch.Tensor:
    """Exact fp32 on E4M3 grid (|q| <= 448, -0.0 included) -> uint8 E4M3 bits."""
    qf = q.to(torch.float32)
    bits = qf.view(torch.int32)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    norm_code = (abs_bits >> 20) - 0x3C0
    sub_code = torch.round(qf.abs() * 512.0).to(torch.int32)
    code = torch.where(abs_bits >= 0x3C800000, norm_code, sub_code)
    return (sign | code).to(torch.uint8)


def decode_e4m3_u8(u8: torch.Tensor) -> torch.Tensor:
    """Exact uint8 E4M3 bits -> fp32 (-0.0 included)."""
    u32 = u8.to(torch.int32) & 0xFF
    sign_bits = (u32 & 0x80) << 24
    norm_f32 = (sign_bits | (((u32 & 0x7F) + 0x3C0) << 20)).view(torch.float32)
    sub_abs = (u32 & 0x07).to(torch.float32) * 0.001953125
    sub_f32 = (sub_abs.view(torch.int32) | sign_bits).view(torch.float32)
    return torch.where((u32 & 0x78) != 0, norm_f32, sub_f32)


def encode_ue8m0_u8(s: torch.Tensor) -> torch.Tensor:
    return ((s.to(torch.float32).view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def decode_ue8m0_u8(u8: torch.Tensor) -> torch.Tensor:
    return ((u8.to(torch.int32) & 0xFF) << 23).view(torch.float32)


def pack_fp8_rows_torch(
    x: torch.Tensor, block: int = 32, row_bytes: int | None = None
) -> torch.Tensor:
    dim = x.shape[-1]
    rb = packed_row_bytes(dim, block) if row_bytes is None else row_bytes
    xf = _blocks(x, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(_FP8_AMAX_FLOOR)
    s = _pow2_ceil(amax * _FP8_MAX_INV)
    q = round_e4m3((xf / s).clamp(-FP8_MAX, FP8_MAX))
    q_u8 = encode_e4m3_u8(q).flatten(-2)
    s_u8 = encode_ue8m0_u8(s.squeeze(-1))
    out = torch.zeros((*x.shape[:-1], rb), dtype=torch.uint8, device=x.device)
    out[..., :dim] = q_u8
    out[..., dim : dim + dim // block] = s_u8
    return out


def unpack_fp8_rows(
    packed: torch.Tensor,
    dim: int = 512,
    block: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    ng = dim // block
    q = decode_e4m3_u8(packed[..., :dim]).unflatten(-1, (ng, block))
    s = decode_ue8m0_u8(packed[..., dim : dim + ng]).unsqueeze(-1)
    return (q * s).flatten(-2).to(dtype)


def pack_fp4_rows_torch(
    x: torch.Tensor,
    block: int,
    scale: str = "e8m0",
    row_bytes: int | None = None,
) -> torch.Tensor:
    dim = x.shape[-1]
    rb = packed_row_bytes(dim, block) if row_bytes is None else row_bytes
    xf = _blocks(x, block)
    s = fp4_scale(xf.abs().amax(-1, keepdim=True), scale)
    q = round_e2m1((xf / s).clamp(-FP4_MAX, FP4_MAX))
    q_u8 = encode_e4m3_u8(q).flatten(-2)
    s_u8 = (
        encode_e4m3_u8(s.squeeze(-1))
        if scale == "e4m3"
        else encode_ue8m0_u8(s.squeeze(-1))
    )
    out = torch.zeros((*x.shape[:-1], rb), dtype=torch.uint8, device=x.device)
    out[..., :dim] = q_u8
    out[..., dim : dim + dim // block] = s_u8
    return out


def unpack_fp4_rows(
    packed: torch.Tensor,
    dim: int,
    block: int,
    scale: str = "e8m0",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    ng = dim // block
    q = decode_e4m3_u8(packed[..., :dim]).unflatten(-1, (ng, block))
    s_raw = packed[..., dim : dim + ng]
    s = (
        decode_e4m3_u8(s_raw)
        if scale == "e4m3"
        else decode_ue8m0_u8(s_raw)
    ).unsqueeze(-1)
    return (q * s).flatten(-2).to(dtype)


@triton.jit
def encode_e4m3_tl(q):
    bits = q.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    norm_code = (abs_bits >> 20) - 0x3C0
    sub_code = libdevice.rint(tl.abs(q) * 512.0).to(tl.int32)
    code = tl.where(abs_bits >= 0x3C800000, norm_code, sub_code)
    return (sign | code).to(tl.uint8)


@triton.jit
def decode_e4m3_tl(u8):
    u32 = u8.to(tl.int32) & 0xFF
    sign_bits = (u32 & 0x80) << 24
    norm_f32 = (sign_bits | (((u32 & 0x7F) + 0x3C0) << 20)).to(tl.float32, bitcast=True)
    sub_abs = (u32 & 0x07).to(tl.float32) * 0.001953125
    sub_f32 = (sub_abs.to(tl.int32, bitcast=True) | sign_bits).to(tl.float32, bitcast=True)
    return tl.where((u32 & 0x78) != 0, norm_f32, sub_f32)


@triton.jit
def encode_ue8m0_tl(s):
    return ((s.to(tl.int32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)


@triton.jit
def decode_ue8m0_tl(u8):
    return ((u8.to(tl.int32) & 0xFF) << 23).to(tl.float32, bitcast=True)


@triton.jit
def pack_fp8_tile_tl(x):
    """Exact factorized twin of qdq_fp8_tile -> (q_u8 [rows, 32], s_u8 [rows])."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    s = _pow2_ceil_tl(amax * 0.0022321429569274187)
    v = tl.minimum(tl.maximum(tl.div_rn(x, s[:, None]), -448.0), 448.0)
    q = round_e4m3_tl(v)
    return encode_e4m3_tl(q), encode_ue8m0_tl(s)


@triton.jit
def pack_fp4_tile_tl(x, E4M3_SCALE: tl.constexpr):
    """Exact factorized twin of qdq_fp4_tile -> (q_u8 [rows, BLOCK], s_u8 [rows])."""
    amax = tl.max(tl.abs(x), axis=1)
    if E4M3_SCALE:
        a = tl.div_rn(tl.maximum(amax, 0.01171875), 6.0)
        s = round_e4m3_tl(tl.minimum(a, 448.0))
        s_u8 = encode_e4m3_tl(s)
    else:
        s = _pow2_ceil_tl(tl.maximum(amax, 7.052966104933725e-38) * 0.1666666716337204)
        s_u8 = encode_ue8m0_tl(s)
    v = tl.minimum(tl.maximum(tl.div_rn(x, s[:, None]), -6.0), 6.0)
    q = round_e2m1_tl(v)
    return encode_e4m3_tl(q), s_u8


@triton.jit
def load_packed_kv_tile_bf16(
    ptr,
    off,
    d_start,
    ok,
    D_FULL: tl.constexpr,
    D_SLICE: tl.constexpr,
    GROUP: tl.constexpr,
    E4M3_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Load and losslessly reconstruct a [BLOCK_N, D_SLICE] BF16 KV tile from
    a uint8-packed row cache ([D_FULL] E4M3 data + [D_FULL // GROUP] scale)."""
    d = d_start + tl.arange(0, D_SLICE)
    dmask = d < D_FULL
    mask = ok[:, None] & dmask[None, :]
    q_u8 = tl.load(ptr + off[:, None] + d[None, :], mask=mask, other=0)
    NG: tl.constexpr = D_SLICE // GROUP
    g = (d_start // GROUP) + tl.arange(0, NG)
    gmask = ok[:, None] & (g < (D_FULL // GROUP))[None, :]
    s_u8 = tl.load(ptr + off[:, None] + D_FULL + g[None, :], mask=gmask, other=0)
    q_f32 = tl.reshape(decode_e4m3_tl(q_u8), (BLOCK_N, NG, GROUP))
    if E4M3_SCALE:
        s_f32 = decode_e4m3_tl(s_u8)
    else:
        s_f32 = decode_ue8m0_tl(s_u8)
    kv = tl.reshape((q_f32 * s_f32[:, :, None]).to(tl.bfloat16), (BLOCK_N, D_SLICE))
    return tl.where(mask, kv, 0.0).to(tl.bfloat16)


@triton.jit(do_not_specialize=["num_rows"])
def _pack_rows_kernel(
    x_ptr,
    y_ptr,
    num_rows,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    MODE: tl.constexpr,  # 0 fp8/ue8m0, 1 fp4/e8m0, 2 fp4/e4m3
):
    r = tl.program_id(0).to(tl.int64)
    if r >= num_rows:
        return
    d = tl.arange(0, DIM)
    x = tl.load(x_ptr + r * DIM + d).to(tl.float32)
    NG: tl.constexpr = DIM // BLOCK
    xt = tl.reshape(x, (NG, BLOCK))
    if MODE == 0:
        q_u8, s_u8 = pack_fp8_tile_tl(xt)
    else:
        q_u8, s_u8 = pack_fp4_tile_tl(xt, MODE == 2)
    out_base = y_ptr + r * ROW_BYTES
    tl.store(out_base + d, tl.reshape(q_u8, (DIM,)))
    g = tl.arange(0, NG)
    tl.store(out_base + DIM + g, s_u8)
    if ROW_BYTES > DIM + NG:
        PAD: tl.constexpr = ROW_BYTES - (DIM + NG)
        p = tl.arange(0, 16)
        tl.store(out_base + DIM + NG + p, tl.zeros((16,), dtype=tl.uint8), mask=p < PAD)


def _pack_rows_triton(
    x: torch.Tensor, block: int, mode: int, row_bytes: int | None = None
) -> torch.Tensor:
    dim = x.shape[-1]
    if dim % block:
        raise ValueError(f"last dim {dim} is not a multiple of {block}")
    rb = packed_row_bytes(dim, block) if row_bytes is None else row_bytes
    src = x.contiguous()
    num_rows = src.numel() // dim
    out = torch.empty((*src.shape[:-1], rb), dtype=torch.uint8, device=src.device)
    if num_rows:
        _pack_rows_kernel[(num_rows,)](
            src, out, num_rows, DIM=dim, BLOCK=block, ROW_BYTES=rb, MODE=mode, num_warps=4
        )
    return out


def pack_fp8_rows(
    x: torch.Tensor, block: int = 32, row_bytes: int | None = None
) -> torch.Tensor:
    if x.is_cuda:
        return _pack_rows_triton(x, block, 0, row_bytes)
    return pack_fp8_rows_torch(x, block, row_bytes)


def pack_fp4_rows(
    x: torch.Tensor,
    block: int,
    scale: str = "e8m0",
    row_bytes: int | None = None,
) -> torch.Tensor:
    if scale not in SCALE_FORMATS:
        raise ValueError(f"scale must be one of {SCALE_FORMATS}, got {scale!r}")
    if x.is_cuda:
        return _pack_rows_triton(x, block, 2 if scale == "e4m3" else 1, row_bytes)
    return pack_fp4_rows_torch(x, block, scale, row_bytes)
