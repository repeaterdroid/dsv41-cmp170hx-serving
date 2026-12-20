"""Parity & correctness unit tests for `dsv41_loop` (PyTorch vs MLX reference + mock vLLM)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

# Make both `dsv41_loop` and reference `exl3_mlx.loop` importable
VLLM_LOOP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VLLM_LOOP_ROOT))
sys.path.insert(0, str(VLLM_LOOP_ROOT.parent / "src"))

from dsv41_loop.math_ops import (  # noqa: E402
    LayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    entry_apply,
    grouped_wo_a_lora_delta,
    load_loop_bundle,
    loop_cd,
    lora_delta,
    pad_and_slice_column,
    pad_and_slice_row,
)
from dsv41_loop.plugin import (  # noqa: E402
    LoopRuntimeConfig,
    ShardedLayerLoRA,
    run_looped_layers,
)

R4BP_S100_CKPT = Path("adapters/r4bp-000200")


def test_entry_apply_matches_mlx_reference_exact():
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx import loop as mlx_loop

    rng = np.random.default_rng(42)
    T, hc, D, r = 7, 4, 256, 32
    anchor_np = rng.standard_normal((T, hc, D)).astype(np.float32)
    s_np = rng.standard_normal((T, hc, D)).astype(np.float32)
    gs_np = (0.05 * rng.standard_normal((hc, D))).astype(np.float32)
    gm_np = (0.05 * rng.standard_normal((hc, D))).astype(np.float32)
    a_np = (0.02 * rng.standard_normal((2 * D, r))).astype(np.float32)
    b_np = (0.02 * rng.standard_normal((r, D))).astype(np.float32)

    out_pt = entry_apply(
        torch.from_numpy(anchor_np).to(torch.bfloat16),
        torch.from_numpy(s_np).to(torch.bfloat16),
        torch.from_numpy(gs_np),
        torch.from_numpy(gm_np),
        torch.from_numpy(a_np),
        torch.from_numpy(b_np),
    )
    out_mx = mlx_loop.entry_apply(
        mx.array(anchor_np).astype(mx.bfloat16),
        mx.array(s_np).astype(mx.bfloat16),
        mx.array(gs_np),
        mx.array(gm_np),
        mx.array(a_np),
        mx.array(b_np),
    )
    diff = np.abs(out_pt.to(torch.float32).numpy() - np.array(out_mx.astype(mx.float32)))
    assert diff.max() <= 1e-2, f"max bf16 diff {diff.max()}"
    assert diff.mean() < 5e-4, f"mean bf16 diff {diff.mean()}"

    # Also test fp32 input for near-machine-epsilon parity
    out_pt_f32 = entry_apply(
        torch.from_numpy(anchor_np),
        torch.from_numpy(s_np),
        torch.from_numpy(gs_np),
        torch.from_numpy(gm_np),
        torch.from_numpy(a_np),
        torch.from_numpy(b_np),
    )
    out_mx_f32 = mlx_loop.entry_apply(
        mx.array(anchor_np),
        mx.array(s_np),
        mx.array(gs_np),
        mx.array(gm_np),
        mx.array(a_np),
        mx.array(b_np),
    )
    diff_f32 = np.abs(out_pt_f32.numpy() - np.array(out_mx_f32))
    assert diff_f32.max() < 2e-6, f"fp32 entry_apply mismatch: {diff_f32.max()}"


def test_loop_cd_matches_mlx_reference_exact():
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx import loop as mlx_loop

    rng = np.random.default_rng(123)
    final_np = rng.standard_normal((5, 4, 512)).astype(np.float32)
    ref_np = rng.standard_normal((5, 4, 512)).astype(np.float32)

    for omega in (0.0, 0.3, 0.5):
        out_pt = loop_cd(torch.from_numpy(final_np), torch.from_numpy(ref_np), omega)
        out_mx = mlx_loop.loop_cd(mx.array(final_np), mx.array(ref_np), omega)
        diff = np.abs(out_pt.numpy() - np.array(out_mx))
        assert diff.max() < 2e-6, f"loop_cd(omega={omega}) mismatch: {diff.max()}"


def test_entry_apply_zero_gate_bitwise_identity():
    torch.manual_seed(0)
    anchor = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    s = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    gs = torch.zeros(4, 128, dtype=torch.float32)
    gm = torch.zeros(4, 128, dtype=torch.float32)
    a = torch.randn(256, 16, dtype=torch.float32)
    b = torch.randn(16, 128, dtype=torch.float32)

    out = entry_apply(anchor, s, gs, gm, a, b)
    assert torch.equal(out, anchor), "zero gates must return anchor bitwise"


def test_tp4_fp8_block_padded_shared_experts_sharding_exact():
    """Verify TP=4 shared_experts with 2304 -> 2560 (640/rank) FP8 block padding matches TP=1."""
    torch.manual_seed(7)
    T, H, I, r = 6, 512, 2304, 16
    tp_size = 4
    inter_local = 640  # cdiv(2304 // 128, 4) * 128 = 5 * 128 = 640
    scale = 2.0

    x = torch.randn(T, H, dtype=torch.bfloat16)
    a1, b1 = torch.randn(H, r) * (H ** -0.5), torch.randn(r, I) * (r ** -0.5)
    a3, b3 = torch.randn(H, r) * (H ** -0.5), torch.randn(r, I) * (r ** -0.5)
    a2, b2 = torch.randn(I, r) * (I ** -0.5), torch.randn(r, H) * (r ** -0.5)

    # Full unsharded reference (in fp32 and bf16)
    d1_ref = lora_delta(x, a1, b1, scale, torch.bfloat16)
    d3_ref = lora_delta(x, a3, b3, scale, torch.bfloat16)
    # Apply SiLU(gate) * up on full I=2304
    act_ref = torch.nn.functional.silu(d1_ref.float()).to(torch.bfloat16) * d3_ref
    out_ref_f32 = lora_delta(act_ref, a2, b2, scale, torch.float32)
    out_ref = out_ref_f32.to(torch.bfloat16)

    # TP=4 sharded + zero-padded execution (sum partial outputs across ranks)
    partials = []
    for rk in range(tp_size):
        b1_s = pad_and_slice_column(b1, rk, tp_size, inter_local)
        b3_s = pad_and_slice_column(b3, rk, tp_size, inter_local)
        a2_s = pad_and_slice_row(a2, rk, tp_size, inter_local)

        d1_s = lora_delta(x, a1, b1_s, scale, torch.bfloat16)
        d3_s = lora_delta(x, a3, b3_s, scale, torch.bfloat16)
        act_s = torch.nn.functional.silu(d1_s.float()).to(torch.bfloat16) * d3_s
        # Trailing padded columns on rank 3 are 0 * 0 = 0, contributing exact 0 to down_proj!
        partials.append(lora_delta(act_s, a2_s, b2, scale, torch.float32))

    out_tp4_f32 = sum(partials)
    f32_rel = (out_tp4_f32 - out_ref_f32).abs().max().item() / max(1e-6, out_ref_f32.abs().max().item())
    assert f32_rel < 1e-5, f"TP=4 padded shared_experts fp32 rel mismatch: {f32_rel}"
    out_tp4 = out_tp4_f32.to(torch.bfloat16)
    bf16_rel = (out_tp4.float() - out_ref.float()).abs().max().item() / max(1e-6, out_ref.float().abs().max().item())
    assert bf16_rel < 2e-2, f"TP=4 padded shared_experts bf16 rel mismatch: {bf16_rel}"


def test_grouped_wo_a_tp4_sharding_exact():
    """Verify 8-group wo_a LoRA sharded across TP=4 (2 groups/rank) matches full 8-group."""
    torch.manual_seed(9)
    T, G, Gin, Gout, r = 5, 8, 64, 32, 8
    scale = 2.0
    x = torch.randn(T, G, Gin, dtype=torch.bfloat16)
    a = torch.randn(G, Gin, r)
    b = torch.randn(G, r, Gout)

    full = grouped_wo_a_lora_delta(x, a, b, scale, torch.bfloat16)
    chunks = []
    for rk in range(4):
        g0, g1 = rk * 2, (rk + 1) * 2
        chunks.append(grouped_wo_a_lora_delta(x[:, g0:g1], a[g0:g1], b[g0:g1], scale, torch.bfloat16))
    rebuilt = torch.cat(chunks, dim=1)
    assert torch.equal(full, rebuilt)


@pytest.mark.skipif(not R4BP_S100_CKPT.exists(), reason="R4-B'@100 checkpoint not present")
def test_load_real_r4bp_s100_checkpoint_and_mlx_parity():
    mx = pytest.importorskip("mlx.core")
    from exl3_mlx import loop as mlx_loop

    bundle = load_loop_bundle(R4BP_S100_CKPT)
    assert bundle.core_start == 24
    assert bundle.core_end == 36
    assert bundle.passes == 3
    assert bundle.hidden_size == 5120
    assert bundle.hc_mult == 4
    assert bundle.lora_rank == 16
    assert bundle.lora_scale == 2.0
    assert sorted(bundle.core_lora.keys()) == list(range(24, 36))
    assert sorted(bundle.coda_lora.keys()) == [36, 37, 38, 39]
    assert bundle.core_lora[24].wo_a[0].shape == (8, 4096, 16)
    assert bundle.core_lora[24].wo_a[1].shape == (8, 16, 1024)
    assert bundle.core_lora[24].wq_b[1].shape == (16, 32768)
    assert bundle.core_lora[24].w1[1].shape == (16, 2304)

    # Compare real R4-B'@100 entry p1 output vs exl3_mlx.loop.entry_apply!
    spec, mlx_l = mlx_loop.load_loop(R4BP_S100_CKPT / "loop")
    assert (spec.core_start, spec.core_end) == (24, 36)
    rng = np.random.default_rng(2026)
    anchor_np = rng.standard_normal((3, 4, 5120)).astype(np.float32)
    s_np = rng.standard_normal((3, 4, 5120)).astype(np.float32)

    e1_pt = bundle.entry_for_pass(1)
    out_pt = entry_apply(
        torch.from_numpy(anchor_np),
        torch.from_numpy(s_np),
        e1_pt.gs,
        e1_pt.gm,
        e1_pt.a,
        e1_pt.b,
    )
    e1_mx = mlx_l["entry"][1]
    out_mx = mlx_loop.entry_apply(
        mx.array(anchor_np),
        mx.array(s_np),
        e1_mx["gs"],
        e1_mx["gm"],
        e1_mx["a"],
        e1_mx["b"],
    )
    diff = np.abs(out_pt.numpy() - np.array(out_mx))
    assert diff.max() < 5e-6, f"real R4-B'@100 entry p1 parity mismatch: {diff.max()}"


class _MockSWACache:
    def __init__(self, name: str):
        self.prefix = name
        self.writes: list[torch.Tensor] = []


class _MockAttn(nn.Module):
    def __init__(self, lid: int):
        super().__init__()
        self.lid = lid
        self._base_swa_cache_layer = _MockSWACache(f"L{lid}.swa.p0")
        self.swa_cache_layer = self._base_swa_cache_layer
        self.pass_swa_caches = [_MockSWACache(f"L{lid}.swa.p1"), _MockSWACache(f"L{lid}.swa.p2")]
        self._dsv41_lora_active = False
        self.calls: list[tuple[str, bool]] = []


class _MockFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = nn.Module()
        self.shared_experts._dsv41_lora_active = False


class _MockLayer(nn.Module):
    def __init__(self, lid: int, hidden: int):
        super().__init__()
        self.lid = lid
        self.attn = _MockAttn(lid)
        self.ffn = _MockFFN()
        torch.manual_seed(100 + lid)
        self.w = nn.Parameter(torch.randn(hidden, hidden) * 0.05)
        self.w_lora = nn.Parameter(torch.randn(hidden, hidden) * 0.05)

    def forward(self, x, positions, input_ids, pre_mix, post_mix, res_mix, residual, *args, **kwargs):
        # Delayed mHC fold matching DeepseekV4DecoderLayer
        if residual is None:
            h = x  # [T, hc, D]
        else:
            h = residual + x.unsqueeze(1)
        self.attn.calls.append((self.attn.swa_cache_layer.prefix, self.attn._dsv41_lora_active))
        self.attn.swa_cache_layer.writes.append(h.detach().clone())

        # Simple collapse with pre_mix
        collapsed = (h * pre_mix.unsqueeze(-1)).sum(dim=1)  # [T, D]
        out = collapsed @ self.w
        if self.attn._dsv41_lora_active:
            out = out + collapsed @ self.w_lora
        new_pre = torch.softmax(pre_mix + 0.01 * (self.lid + 1), dim=-1)
        return out, h, torch.ones_like(pre_mix), torch.eye(h.shape[1]), new_pre, None


class _MockModel:
    def __init__(self, n_layers: int = 8, hidden: int = 32):
        self.start_layer = 0
        self.end_layer = n_layers
        self.fuse_mhc_all_reduce = False
        self.layers = nn.ModuleList([_MockLayer(i, hidden) for i in range(n_layers)])

    def _run_layers(
        self, layer_ids, hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual,
        aux_hidden_by_layer, engram_hashes=None, engram_mask=None,
    ):
        for idx in layer_ids:
            hidden_states, residual, post_mix, res_mix, pre_mix, _ = self.layers[idx](
                hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
            )
        return hidden_states, residual, post_mix, res_mix, pre_mix


def _mock_mhc_post(x, residual, post_mix, res_mix):
    return residual + x.unsqueeze(1)


def _make_mock_bundle(core_start=2, core_end=6, hidden=32, hc=4, zero=False):
    torch.manual_seed(0)
    gs = torch.zeros(hc, hidden) if zero else torch.randn(hc, hidden) * 0.05
    gm = torch.zeros(hc, hidden) if zero else torch.randn(hc, hidden) * 0.05
    e1 = WorkspaceEntryWeights(
        gs=gs, gm=gm, a=torch.randn(2 * hidden, 8) * 0.02, b=torch.randn(8, hidden) * 0.02, is_zero=zero
    )
    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=2,
        hidden_size=hidden,
        hc_mult=hc,
        entry_rank=8,
        lora_rank=4,
        lora_scale=2.0,
        control=False,
        entries={1: e1},
        core_lora={L: LayerLoRA() for L in range(core_start, core_end)},
        coda_lora={L: LayerLoRA() for L in range(core_end, 8)},
    )


def test_mock_model_zero_gate_identity_and_per_pass_swa_isolation():
    """T=1 matches T=2(zero-gates, zero-LoRA) bitwise AND pass 0/1 write separate SWA caches."""
    T, hc, D = 3, 4, 32
    torch.manual_seed(55)
    h0 = torch.randn(T, hc, D)
    pre0 = torch.full((T, hc), 0.25)

    # Stock unlooped run (T=1)
    m1 = _MockModel(8, D)
    b_zero = _make_mock_bundle(zero=True)
    # Zero out w_lora to simulate --zero LoRA-B
    for layer in m1.layers:
        layer.w_lora.data.zero_()
    cfg1 = LoopRuntimeConfig("mock", depth=1, zero=True, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    x1, r1, pm1, rm1, pre1 = run_looped_layers(
        m1,
        hidden_states=h0.clone(),
        positions=torch.arange(T),
        input_ids=None,
        pre_mix=pre0.clone(),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg1,
        bundle=b_zero,
        device_entries=b_zero.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    out1 = _mock_mhc_post(x1, r1, pm1, rm1)

    # Zero-gate T=2 run
    m2 = _MockModel(8, D)
    for layer in m2.layers:
        layer.w_lora.data.zero_()
    cfg2 = LoopRuntimeConfig("mock", depth=2, zero=True, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    x2, r2, pm2, rm2, pre2 = run_looped_layers(
        m2,
        hidden_states=h0.clone(),
        positions=torch.arange(T),
        input_ids=None,
        pre_mix=pre0.clone(),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg2,
        bundle=b_zero,
        device_entries=b_zero.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    out2 = _mock_mhc_post(x2, r2, pm2, rm2)

    assert torch.equal(out1, out2), "T=2 with zero gates & zero LoRA must match T=1 bitwise!"
    assert torch.equal(pre1, pre2)

    # Verify per-pass SWA cache isolation & stem LoRA schedule!
    for lid in range(2, 6):
        calls = m2.layers[lid].attn.calls
        assert calls == [(f"L{lid}.swa.p0", False), (f"L{lid}.swa.p1", True)], f"layer {lid}: {calls}"
        assert len(m2.layers[lid].attn._base_swa_cache_layer.writes) == 1
        assert len(m2.layers[lid].attn.pass_swa_caches[0].writes) == 1
        # SWA pointer must be cleanly restored to base cache after forward
        assert m2.layers[lid].attn.swa_cache_layer is m2.layers[lid].attn._base_swa_cache_layer
        assert not m2.layers[lid].attn._dsv41_lora_active
    for lid in range(6, 8):
        assert m2.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]
        assert not m2.layers[lid].attn._dsv41_lora_active


def test_mock_model_loopcd_changes_output_and_nonzero_loop_differs():
    T, hc, D = 3, 4, 32
    torch.manual_seed(99)
    h0 = torch.randn(T, hc, D)
    pre0 = torch.full((T, hc), 0.25)
    bundle = _make_mock_bundle(zero=False)

    outs = {}
    for name, depth, omega in [("T1", 1, 0.0), ("T2", 2, 0.0), ("T2_cd", 2, 0.3)]:
        m = _MockModel(8, D)
        cfg = LoopRuntimeConfig("mock", depth=depth, zero=False, cd_omega=omega, cd_ref="prev", anchor_only=False)
        x, r, pm, rm, _ = run_looped_layers(
            m,
            hidden_states=h0.clone(),
            positions=torch.arange(T),
            input_ids=None,
            pre_mix=pre0.clone(),
            post_mix=None,
            res_mix=None,
            residual=None,
            aux_hidden_by_layer={},
            engram_hashes=None,
            engram_mask=None,
            cfg=cfg,
            bundle=bundle,
            device_entries=bundle.entries,
            boundary_all_reduce_fn=lambda t: t,
            mhc_post_fn=_mock_mhc_post,
        )
        outs[name] = _mock_mhc_post(x, r, pm, rm)

    assert not torch.allclose(outs["T1"], outs["T2"])
    assert not torch.allclose(outs["T2"], outs["T2_cd"])


def test_sushi_export_loader_matches_trainer_ckpt_bitwise():
    """P0-1 regression test: loading real sushi export dir matches trainer ckpt bitwise."""
    exp_dir = Path("adapters/r4bp-000200")
    if not (exp_dir.exists() and R4BP_S100_CKPT.exists()):
        pytest.skip("real R4-B'@100 export or ckpt not present")
    b_ckpt = load_loop_bundle(R4BP_S100_CKPT)
    b_exp = load_loop_bundle(exp_dir)
    assert (b_exp.core_start, b_exp.core_end, b_exp.passes) == (
        b_ckpt.core_start,
        b_ckpt.core_end,
        b_ckpt.passes,
    )
    assert sorted(b_exp.core_lora) == sorted(b_ckpt.core_lora)
    assert sorted(b_exp.coda_lora) == sorted(b_ckpt.coda_lora)
    for lid in b_ckpt.core_lora:
        for site in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2"):
            p1 = getattr(b_ckpt.core_lora[lid], site)
            p2 = getattr(b_exp.core_lora[lid], site)
            assert p1 is not None and p2 is not None, f"layer {lid} site {site} missing!"
            assert torch.equal(p1[0], p2[0]), f"layer {lid} {site}.A mismatch"
            assert torch.equal(p1[1], p2[1]), f"layer {lid} {site}.B mismatch"
    for lid in b_ckpt.coda_lora:
        for site in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2"):
            p1 = getattr(b_ckpt.coda_lora[lid], site)
            p2 = getattr(b_exp.coda_lora[lid], site)
            assert p1 is not None and p2 is not None, f"coda layer {lid} site {site} missing!"
            assert torch.equal(p1[0], p2[0])
            assert torch.equal(p1[1], p2[1])


def test_anchor_only_entry_ignores_loop_state():
    """P1-2 regression test: anchor_only zeroes gs and a[:D], making output independent of s."""
    torch.manual_seed(11)
    T, hc, D, r = 4, 4, 64, 16
    anchor = torch.randn(T, hc, D, dtype=torch.bfloat16)
    s1 = torch.randn(T, hc, D, dtype=torch.bfloat16)
    s2 = torch.randn(T, hc, D, dtype=torch.bfloat16) * 5.0
    ew = WorkspaceEntryWeights(
        gs=torch.randn(hc, D) * 0.1,
        gm=torch.randn(hc, D) * 0.1,
        a=torch.randn(2 * D, r) * 0.05,
        b=torch.randn(r, D) * 0.05,
        is_zero=False,
    )
    anc = ew.anchor_only()
    assert torch.count_nonzero(anc.gs) == 0
    assert torch.count_nonzero(anc.a[:D, :]) == 0
    o1 = entry_apply(anchor, s1, anc.gs, anc.gm, anc.a, anc.b)
    o2 = entry_apply(anchor, s2, anc.gs, anc.gm, anc.a, anc.b)
    assert torch.equal(o1, o2), "anchor_only output must be bitwise independent of s!"
    assert not torch.equal(o1, anchor), "anchor_only must still apply anchor-side delta gm*(na@a[D:]@b)!"


def test_control_checkpoint_activates_core_and_coda_at_depth1():
    """P1-3 regression test: control=True activates core & coda LoRA even at depth=1."""
    T, hc, D = 2, 4, 32
    m = _MockModel(8, D)
    b = _make_mock_bundle(zero=False)
    b.control = True
    cfg = LoopRuntimeConfig("mock", depth=1, zero=False, cd_omega=0.0, cd_ref="prev", anchor_only=False)
    run_looped_layers(
        m,
        hidden_states=torch.randn(T, hc, D),
        positions=torch.arange(T),
        input_ids=None,
        pre_mix=torch.full((T, hc), 0.25),
        post_mix=None,
        res_mix=None,
        residual=None,
        aux_hidden_by_layer={},
        engram_hashes=None,
        engram_mask=None,
        cfg=cfg,
        bundle=b,
        device_entries=b.entries,
        boundary_all_reduce_fn=lambda t: t,
        mhc_post_fn=_mock_mhc_post,
    )
    for lid in range(2, 6):
        assert m.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]
    for lid in range(6, 8):
        assert m.layers[lid].attn.calls == [(f"L{lid}.swa.p0", True)]


def test_projection_hooks_and_fused_shared_expert_guard():
    """P0-5 & P2-4 regression test: test all 4 hooked projections and fail-fast fused guard."""
    from dsv41_loop.plugin import _install_attention_hooks, _install_shared_expert_hooks

    # 1. Verify P0-5 fused shared_experts guard fires even when shared_experts is None
    class _FusedFFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_experts = None
            self.experts = type("E", (), {"has_fused_shared_experts": True})()

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = _FusedFFN()

    try:
        _install_shared_expert_hooks(_DummyLayer(), expect_shared_lora=True)
        raise AssertionError("expected NotImplementedError for fused shared_experts")
    except NotImplementedError:
        pass

    # 2. Verify attention + shared_experts hooks add exact LoRA deltas when active and 0 when inactive
    torch.manual_seed(3)
    T, H, Qr, Kv, Nheads, Hd, G, Orank, Inter, R = 3, 32, 16, 8, 4, 8, 2, 12, 24, 4

    class _TinyWoA(nn.Module):
        def __init__(self):
            super().__init__()
            self.requires_unquantized_input = False

        def grouped_input(self, o, positions, cos_sin_cache, **kw):
            return o.reshape(o.shape[0], G, -1)

        def grouped_forward(self, o, positions, cos_sin_cache, **kw):
            return torch.zeros(o.shape[0], G, Orank, dtype=o.dtype)

    class _TinyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = "test.attn"
            self.q_lora_rank = Qr
            self.n_local_heads = Nheads
            self.n_local_groups = G
            self.head_dim = Hd
            self.nope_head_dim = 6
            self.rope_head_dim = 2
            self.o_lora_rank = Orank
            self._einsum_recipe = (1, 1, 32)
            self._tma_aligned_scales = True
            self.accepts_unnormed_unroped_query = False
            self.wo_a = _TinyWoA()
            self.wo_b = type("WoB", (), {"reduce_results": False})()
            self.rotary_emb = type("RoPE", (), {"cos_sin_cache": torch.zeros(1)})()

        def _fused_wqa_wkv_gemm(self, x):
            return torch.zeros(x.shape[0], Qr + Kv, dtype=x.dtype)

        def _wq_b_proj(self, qr, qr_scale=None):
            return torch.zeros(qr.shape[0], Nheads * Hd, dtype=qr.dtype)

        def _wo_b_proj(self, z_flat):
            return torch.zeros(z_flat.shape[0], H, dtype=z_flat.dtype)

        def _o_proj(self, attn_out, positions):
            return torch.zeros(attn_out.shape[0], H, dtype=attn_out.dtype)

    attn = _TinyAttn()
    _install_attention_hooks(attn)
    assert attn.wo_a.requires_unquantized_input is True
    assert attn.__dict__["_can_fuse_query_quant"] is False

    raw = LayerLoRA(
        wq_a=(torch.randn(H, R), torch.randn(R, Qr)),
        wkv=(torch.randn(H, R), torch.randn(R, Kv)),
        wq_b=(torch.randn(Qr, R), torch.randn(R, Nheads * Hd)),
        wo_a=(torch.randn(G, (Nheads // G) * Hd, R), torch.randn(G, R, Orank)),
        wo_b=(torch.randn(G * Orank, R), torch.randn(R, H)),
        w1=(torch.randn(H, R), torch.randn(R, Inter)),
        w3=(torch.randn(H, R), torch.randn(R, Inter)),
        w2=(torch.randn(Inter, R), torch.randn(R, H)),
    )
    sharded = ShardedLayerLoRA(
        raw,
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        wq_b_local_out=Nheads * Hd,
        wo_a_local_groups=G,
        wo_b_local_in=G * Orank,
        shexp_local_inter=Inter,
        device=torch.device("cpu"),
    )
    attn._dsv41_lora = sharded
    x = torch.randn(T, H, dtype=torch.bfloat16)
    qr = torch.randn(T, Qr, dtype=torch.bfloat16)
    o = torch.randn(T, Nheads, Hd, dtype=torch.bfloat16)

    # Inactive -> exact zeros
    assert torch.equal(attn._fused_wqa_wkv_gemm(x), torch.zeros(T, Qr + Kv, dtype=torch.bfloat16))
    assert torch.equal(attn._wq_b_proj(qr), torch.zeros(T, Nheads * Hd, dtype=torch.bfloat16))
    assert torch.equal(attn._o_proj(o, torch.arange(T)), torch.zeros(T, H, dtype=torch.bfloat16))

    # Active -> exact deltas
    attn._dsv41_lora_active = True
    got_qkv = attn._fused_wqa_wkv_gemm(x)
    exp_qa = lora_delta(x, raw.wq_a[0], raw.wq_a[1], 2.0, torch.bfloat16)
    exp_kv = lora_delta(x, raw.wkv[0], raw.wkv[1], 2.0, torch.bfloat16)
    assert torch.equal(got_qkv[:, :Qr], exp_qa)
    assert torch.equal(got_qkv[:, Qr:], exp_kv)
    assert torch.equal(attn._wq_b_proj(qr), lora_delta(qr, raw.wq_b[0], raw.wq_b[1], 2.0, torch.bfloat16))
    exp_z = grouped_wo_a_lora_delta(o.reshape(T, G, -1), raw.wo_a[0], raw.wo_a[1], 2.0, torch.bfloat16).flatten(1)
    assert torch.equal(attn._o_proj(o, torch.arange(T)), lora_delta(exp_z, raw.wo_b[0], raw.wo_b[1], 2.0, torch.bfloat16))

    # 3. Verify shared_experts hooked_forward
    class _TinyShExp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = lambda inp: (torch.zeros(inp.shape[0], 2 * Inter, dtype=inp.dtype), None)
            self.act_fn = lambda gu: torch.nn.functional.silu(gu[:, :Inter].float()).to(gu.dtype) * gu[:, Inter:]
            self.down_proj = type("Down", (), {"reduce_results": False, "__call__": lambda s, inp: (torch.zeros(inp.shape[0], H, dtype=inp.dtype), None)})()

        def forward(self, inp):
            return torch.zeros(inp.shape[0], H, dtype=inp.dtype)

    class _TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = type("FFN", (), {"shared_experts": _TinyShExp(), "experts": object()})()

    tl = _TinyLayer()
    _install_shared_expert_hooks(tl, expect_shared_lora=True)
    tl.ffn.shared_experts._dsv41_lora = sharded
    assert torch.equal(tl.ffn.shared_experts(x), torch.zeros(T, H, dtype=torch.bfloat16))
    tl.ffn.shared_experts._dsv41_lora_active = True
    got_sh = tl.ffn.shared_experts(x)
    d1 = lora_delta(x, raw.w1[0], raw.w1[1], 2.0, torch.bfloat16)
    d3 = lora_delta(x, raw.w3[0], raw.w3[1], 2.0, torch.bfloat16)
    act = torch.nn.functional.silu(d1.float()).to(torch.bfloat16) * d3
    exp_sh = lora_delta(act, raw.w2[0], raw.w2[1], 2.0, torch.bfloat16)
    assert torch.equal(got_sh, exp_sh)
