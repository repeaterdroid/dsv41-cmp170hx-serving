"""Fused Triton kernels for DeepSeek-V4.1 stem loop WorkspaceEntry & LoopCD-Hidden."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

ENTRY_EPS: float = 1e-6


@triton.jit
def _entry_prep_kernel(
    anchor_ptr,
    s_ptr,
    ns_ptr,
    na_ptr,
    scale_s_ptr,
    stride_row,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    """Per (token, stream) row: compute ns, na (fp32) and exact s_hat scale factor."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * stride_row + offs

    af = tl.load(anchor_ptr + base, mask=mask, other=0.0).to(tl.float32)
    sf = tl.load(s_ptr + base, mask=mask, other=0.0).to(tl.float32)

    ms_a = tl.sum(af * af, axis=0) / D
    ms_s = tl.sum(sf * sf, axis=0) / D
    rms_a = tl.sqrt(ms_a + EPS)
    rms_s = tl.sqrt(ms_s + EPS)

    na = af / rms_a
    ns = sf / rms_s
    # Exact rms(ns) = sqrt(mean(ns^2) + eps) without a second memory pass.
    rms_ns = tl.sqrt((ms_s / (ms_s + EPS)) + EPS)
    scale_s = rms_a / (rms_s * rms_ns)

    tl.store(ns_ptr + base, ns, mask=mask)
    tl.store(na_ptr + base, na, mask=mask)
    tl.store(scale_s_ptr + row, scale_s)


@triton.jit
def _entry_epilogue_kernel(
    anchor_ptr,
    s_ptr,
    tanh_gs_ptr,
    gm_ptr,
    delta_ptr,
    scale_s_ptr,
    out_ptr,
    stride_row,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    RMS_SCALE_DELTA: tl.constexpr,
):
    """Per (token, stream) row: af + tanh(gs) * (sf * scale_s - af) + gm * delta -> out_dtype."""
    row = tl.program_id(0)
    hc_idx = row % HC
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * stride_row + offs
    g_base = hc_idx * D + offs

    af = tl.load(anchor_ptr + base, mask=mask, other=0.0).to(tl.float32)
    sf = tl.load(s_ptr + base, mask=mask, other=0.0).to(tl.float32)
    tgs = tl.load(tanh_gs_ptr + g_base, mask=mask, other=0.0).to(tl.float32)
    gm = tl.load(gm_ptr + g_base, mask=mask, other=0.0).to(tl.float32)
    delta = tl.load(delta_ptr + base, mask=mask, other=0.0).to(tl.float32)
    scale_s = tl.load(scale_s_ptr + row).to(tl.float32)

    s_hat = sf * scale_s
    if RMS_SCALE_DELTA:
        rms_a = tl.sqrt(tl.sum(af * af, axis=0) / D + EPS)
        out = af + tgs * (s_hat - af) + (gm * rms_a) * delta
    else:
        out = af + tgs * (s_hat - af) + gm * delta
    tl.store(out_ptr + base, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _loop_cd_kernel(
    final_ptr,
    ref_ptr,
    out_ptr,
    stride_row,
    omega,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    """Single-pass fused LoopCD-Hidden kernel (fp32 math, rounded once to output dtype)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = row * stride_row + offs

    mf = tl.load(final_ptr + base, mask=mask, other=0.0).to(tl.float32)
    rf = tl.load(ref_ptr + base, mask=mask, other=0.0).to(tl.float32)

    pushed = mf + omega * (mf - rf)
    rms_m = tl.sqrt(tl.sum(mf * mf, axis=0) / D + EPS)
    rms_p = tl.sqrt(tl.sum(pushed * pushed, axis=0) / D + EPS)
    out = pushed * (rms_m / rms_p)
    tl.store(out_ptr + base, out.to(out_ptr.dtype.element_ty), mask=mask)


def triton_entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    tanh_gs: torch.Tensor,
    gm: torch.Tensor,
    a_s: torch.Tensor,
    a_a: torch.Tensor,
    b: torch.Tensor,
    *,
    rms_scale_delta: bool = False,
) -> torch.Tensor:
    """Fused Triton WorkspaceEntry (matches math_ops.entry_apply in fp32, rounded once)."""
    anchor_c = anchor.contiguous()
    s_c = s.contiguous()
    T, hc, D = anchor_c.shape
    rows = T * hc
    block_d = triton.next_power_of_2(D)

    ns = torch.empty((rows, D), dtype=torch.float32, device=anchor.device)
    na = torch.empty((rows, D), dtype=torch.float32, device=anchor.device)
    scale_s = torch.empty((rows,), dtype=torch.float32, device=anchor.device)

    _entry_prep_kernel[(rows,)](
        anchor_c,
        s_c,
        ns,
        na,
        scale_s,
        D,
        D=D,
        BLOCK_D=block_d,
        EPS=ENTRY_EPS,
        num_warps=8,
    )

    # Split pair @ a = ns @ a_s + na @ a_a (avoids [T, hc, 2*D] concatenation!)
    mid = torch.matmul(ns, a_s)
    mid.addmm_(na, a_a)
    delta = torch.matmul(mid, b)

    out = torch.empty_like(anchor_c)
    _entry_epilogue_kernel[(rows,)](
        anchor_c,
        s_c,
        tanh_gs.contiguous(),
        gm.contiguous(),
        delta,
        scale_s,
        out,
        D,
        HC=hc,
        D=D,
        BLOCK_D=block_d,
        EPS=ENTRY_EPS,
        RMS_SCALE_DELTA=bool(rms_scale_delta),
        num_warps=8,
    )
    return out


def triton_loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
) -> torch.Tensor:
    """Single-kernel fused LoopCD-Hidden."""
    if omega == 0.0:
        return final
    final_c = final.contiguous()
    ref_c = ref.contiguous()
    T, hc, D = final_c.shape
    rows = T * hc
    block_d = triton.next_power_of_2(D)
    out = torch.empty_like(final_c)
    _loop_cd_kernel[(rows,)](
        final_c,
        ref_c,
        out,
        D,
        float(omega),
        D=D,
        BLOCK_D=block_d,
        EPS=ENTRY_EPS,
        num_warps=8,
    )
    return out
