"""vLLM general plugin adding DeepSeek-V4.1 recurrent-depth looping & LoopCD-Hidden.

Activated automatically by vLLM in every engine & TP worker process via the
`vllm.general_plugins` entry point when `DSV41_LOOP_DIR` is set in the environment.

Environment variables:
    DSV41_LOOP_DIR                  Path to trainer ckpt or sushi export dir. Empty = disabled.
    DSV41_LOOP_DEPTH                Total core passes T >= 1 (1 = stock base bitwise).
    DSV41_LOOP_ZERO                 "1" to zero all entry gates and LoRA-B weights.
    DSV41_LOOP_CD_OMEGA             LoopCD-Hidden strength omega (default 0.0; 0.3 = on).
    DSV41_LOOP_CD_REF               LoopCD reference pass: "prev" (default) or "first".
    DSV41_LOOP_ANCHOR_ONLY          "1" to run `anchor_only_loop`.
    DSV41_LOOP_ALLOW_CUDAGRAPH      "1" to allow FULL_DECODE_ONLY CUDA graph capture.
    DSV41_LOOP_ALLOW_BOUNDED_REPLAY "1" to allow T=2 YOCO SWA bounded prefill replay (20,20 & 24,16).
    DSV41_LOOP_LORA_DTYPE           "bf16" or "fp32" (default "fp32"; "bf16" uses native Tensor Cores).
    DSV41_LOOP_FOLD_CODA            "1" to fold Coda (L36-39) LoRAs into BF16 weights at load time.
    DSV41_LOOP_TRITON_OPS           "1" (default) to use fused Triton WorkspaceEntry & LoopCD kernels.
    DSV41_LOOP_DYNAMIC_DEPTH        "1" to enable effort-coupled per-forward dynamic loop depth (Upgrade E).
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import os
import types
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .math_ops import (
    LayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    entry_apply,
    fused_dual_lora_delta_prescaled,
    grouped_wo_a_lora_delta_prescaled,
    load_loop_bundle,
    loop_cd,
    add_lora_delta_prescaled_,
    lora_delta_prescaled,
    pad_and_slice_column,
    pad_and_slice_row,
)

logger = logging.getLogger("dsv41_loop")

_REGISTERED = False


def _env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


EFFORT_TO_DEPTH: dict[str, int] = {
    "stock": 0,
    "t0": 0,
    "none": 1,
    "minimal": 1,
    "t1": 1,
    "low": 2,
    "medium": 2,
    "t2": 2,
    "high": 3,
    "xhigh": 3,
    "max": 3,
    "t3": 3,
}


def resolve_effort_depth(effort: str | None, max_depth: int) -> int:
    """Map reasoning effort or loop tag -> loop depth T in [0, max_depth] (0 = stock)."""
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    if effort is None:
        return int(max_depth)
    key = str(effort).strip().lower().lstrip("@")
    if key in ("stock", "base", "t0", "0"):
        return 0
    target = EFFORT_TO_DEPTH.get(key, int(max_depth))
    return max(1, min(int(max_depth), int(target)))


@contextlib.contextmanager
def effort_depth_context(model: Any, effort: str | int | None):
    """Temporarily set `model._dsv41_active_depth` for dynamic loop depth (`0` = pure stock)."""
    cfg = getattr(model, "_dsv41_loop_cfg", None)
    max_depth = cfg.depth if cfg is not None else 3
    prev = getattr(model, "_dsv41_active_depth", None)
    if effort is None:
        new_depth = None
    elif isinstance(effort, int) and not isinstance(effort, bool):
        new_depth = 0 if effort == 0 else max(1, min(int(max_depth), int(effort)))
    else:
        new_depth = resolve_effort_depth(str(effort), max_depth)
    model._dsv41_active_depth = new_depth
    try:
        yield new_depth
    finally:
        model._dsv41_active_depth = prev


@dataclass(frozen=True)
class LoopRuntimeConfig:
    loop_dir: str
    depth: int
    zero: bool
    cd_omega: float
    cd_ref: str
    anchor_only: bool
    lora_dtype: torch.dtype = torch.float32
    fold_coda: bool = False
    triton_ops: bool = False
    allow_cudagraph: bool = False
    allow_bounded_replay: bool = False
    dynamic_depth: bool = False
    default_depth: int | None = None
    t1_only: bool = False
    fold_t1: bool = False

    @classmethod
    def from_env(cls) -> LoopRuntimeConfig | None:
        loop_dir = os.environ.get("DSV41_LOOP_DIR", "").strip()
        if not loop_dir:
            return None
        depth = int(os.environ.get("DSV41_LOOP_DEPTH", "1"))
        if depth < 1:
            raise ValueError(f"DSV41_LOOP_DEPTH must be >= 1, got {depth}")
        zero = _env_bool("DSV41_LOOP_ZERO", "0")
        cd_omega = float(os.environ.get("DSV41_LOOP_CD_OMEGA", "0.0"))
        cd_ref = os.environ.get("DSV41_LOOP_CD_REF", "prev").strip().lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(f"DSV41_LOOP_CD_REF must be 'prev' or 'first', got {cd_ref!r}")
        anchor_only = _env_bool("DSV41_LOOP_ANCHOR_ONLY", "0")
        lora_dtype_str = os.environ.get("DSV41_LOOP_LORA_DTYPE", "fp32").strip().lower()
        if lora_dtype_str in ("bf16", "bfloat16"):
            lora_dtype = torch.bfloat16
        elif lora_dtype_str in ("fp32", "float32"):
            lora_dtype = torch.float32
        else:
            raise ValueError(f"DSV41_LOOP_LORA_DTYPE must be 'bf16' or 'fp32', got {lora_dtype_str!r}")
        fold_coda = _env_bool("DSV41_LOOP_FOLD_CODA", "0")
        triton_ops = _env_bool("DSV41_LOOP_TRITON_OPS", "1")
        allow_cudagraph = _env_bool("DSV41_LOOP_ALLOW_CUDAGRAPH", "0")
        allow_bounded_replay = _env_bool("DSV41_LOOP_ALLOW_BOUNDED_REPLAY", "0")
        dynamic_depth = _env_bool("DSV41_LOOP_DYNAMIC_DEPTH", "0")
        raw_default = os.environ.get("DSV41_LOOP_DEFAULT_DEPTH", "").strip()
        default_depth = int(raw_default) if raw_default else depth
        if not (0 <= default_depth <= depth):
            raise ValueError(
                f"DSV41_LOOP_DEFAULT_DEPTH={default_depth} must be in [0, {depth}]"
            )
        t1_only = _env_bool("DSV41_LOOP_T1_ONLY", "0")
        fold_t1 = _env_bool("DSV41_LOOP_T1_FOLD", "1" if t1_only else "0")
        if t1_only:
            if depth != 1:
                raise ValueError(f"DSV41_LOOP_T1_ONLY=1 requires DSV41_LOOP_DEPTH=1, got {depth}")
            if dynamic_depth:
                raise ValueError("DSV41_LOOP_T1_ONLY=1 cannot be combined with DSV41_LOOP_DYNAMIC_DEPTH=1")
            if cd_omega != 0.0:
                raise ValueError(f"DSV41_LOOP_T1_ONLY=1 requires DSV41_LOOP_CD_OMEGA=0.0, got {cd_omega}")
        if dynamic_depth and fold_coda:
            logger.info(
                "dsv41_loop: DSV41_LOOP_DYNAMIC_DEPTH=1 forces fold_coda=False so T=0 (stock) runs with 0 Coda LoRA."
            )
            fold_coda = False
        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
            lora_dtype=lora_dtype,
            fold_coda=fold_coda,
            triton_ops=triton_ops,
            allow_cudagraph=allow_cudagraph,
            allow_bounded_replay=allow_bounded_replay,
            dynamic_depth=dynamic_depth,
            default_depth=default_depth,
            t1_only=t1_only,
            fold_t1=fold_t1,
        )


def _tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


def _tp_info() -> tuple[int, int]:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


class _DeviceEntry:
    """Device-resident WorkspaceEntry weights with precomputed tanh(gs) and split A."""

    def __init__(self, ew: WorkspaceEntryWeights) -> None:
        self.ew = ew
        self.is_zero = ew.is_zero
        self.gs = ew.gs
        self.gm = ew.gm
        self.a = ew.a
        self.b = ew.b
        d = ew.a.shape[0] // 2
        self.tanh_gs = torch.tanh(ew.gs).contiguous()
        self.a_s = ew.a[:d].contiguous()
        self.a_a = ew.a[d:].contiguous()


class ShardedLayerLoRA:
    """TP-sharded, device-resident LoRA weights with pre-baked scale & fused sibling A."""

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        wq_b_local_out: int,
        wo_a_local_groups: int,
        wo_b_local_in: int,
        shexp_local_inter: int | None,
        device: torch.device,
        lora_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.scale = float(scale)
        self.lora_dtype = lora_dtype

        def mv_a(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=lora_dtype).contiguous()

        def mv_b(t: torch.Tensor) -> torch.Tensor:
            # Pre-bake `scale` in fp32 before casting so hot path needs zero `* scale` kernels.
            return (t.to(device=device, dtype=torch.float32) * self.scale).to(lora_dtype).contiguous()

        self.wq_a = None if raw.wq_a is None else (mv_a(raw.wq_a[0]), mv_b(raw.wq_a[1]))
        self.wkv = None if raw.wkv is None else (mv_a(raw.wkv[0]), mv_b(raw.wkv[1]))
        if self.wq_a is not None and self.wkv is not None:
            self.wqa_wkv_a: torch.Tensor | None = torch.cat(
                (self.wq_a[0], self.wkv[0]), dim=1
            ).contiguous()
            self.wqa_wkv_b_blk: torch.Tensor | None = torch.block_diag(
                self.wq_a[1], self.wkv[1]
            ).contiguous()
            self.wqa_rank: int = self.wq_a[0].shape[1]
        else:
            self.wqa_wkv_a = None
            self.wqa_wkv_b_blk = None
            self.wqa_rank = 0

        if raw.wq_b is not None:
            b_shard = pad_and_slice_column(raw.wq_b[1], tp_rank, tp_size, wq_b_local_out)
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(raw.wq_b[0]),
                mv_b(b_shard),
            )
        else:
            self.wq_b = None

        if raw.wo_a is not None:
            g0 = tp_rank * wo_a_local_groups
            g1 = g0 + wo_a_local_groups
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(raw.wo_a[0][g0:g1]),
                mv_b(raw.wo_a[1][g0:g1]),
            )
            self.wo_a_a_blk: torch.Tensor | None = torch.block_diag(
                *self.wo_a[0].unbind(0)
            ).contiguous()
            self.wo_a_b_blk: torch.Tensor | None = torch.block_diag(
                *self.wo_a[1].unbind(0)
            ).contiguous()
        else:
            self.wo_a = None
            self.wo_a_a_blk = None
            self.wo_a_b_blk = None

        if raw.wo_b is not None:
            a_shard = pad_and_slice_row(raw.wo_b[0], tp_rank, tp_size, wo_b_local_in)
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(a_shard),
                mv_b(raw.wo_b[1]),
            )
        else:
            self.wo_b = None

        self.w1 = None
        self.w3 = None
        self.w2 = None
        self.w13_a: torch.Tensor | None = None
        self.w13_b_blk: torch.Tensor | None = None
        self.w1_rank: int = 0
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA contains shared_experts weights (w1/w3/w2), but "
                "shared_experts module is absent/fused (shexp_local_inter=None)."
            )
        if shexp_local_inter is not None:
            if raw.w1 is not None:
                self.w1 = (
                    mv_a(raw.w1[0]),
                    mv_b(pad_and_slice_column(raw.w1[1], tp_rank, tp_size, shexp_local_inter)),
                )
            if raw.w3 is not None:
                self.w3 = (
                    mv_a(raw.w3[0]),
                    mv_b(pad_and_slice_column(raw.w3[1], tp_rank, tp_size, shexp_local_inter)),
                )
            if self.w1 is not None and self.w3 is not None:
                self.w13_a = torch.cat((self.w1[0], self.w3[0]), dim=1).contiguous()
                self.w13_b_blk = torch.block_diag(self.w1[1], self.w3[1]).contiguous()
                self.w1_rank = self.w1[0].shape[1]
            if raw.w2 is not None:
                self.w2 = (
                    mv_a(pad_and_slice_row(raw.w2[0], tp_rank, tp_size, shexp_local_inter)),
                    mv_b(raw.w2[1]),
                )


class _FoldedGroupedBF16Method:
    """Grouped BF16 wo_a linear with folded Coda LoRA (zero extra runtime GEMMs)."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        raise ValueError("_FoldedGroupedBF16Method runs through apply_grouped")

    def apply_grouped(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # x: [T, G_local, group_in], wo_a_bf16_t: [G_local, group_in, o_lora_rank]
        out = torch.bmm(x.transpose(0, 1), layer.wo_a_bf16_t).transpose(0, 1)
        return out.reshape(x.shape[0], -1)


def _attach_coda_fold_hook(module: nn.Module, fold_fn: Any) -> None:
    """Clone `module.quant_method` (preserving exact class for isinstance checks) and wrap post-load."""
    orig_qm = module.quant_method
    cloned_qm = copy.copy(orig_qm)
    orig_pwal = orig_qm.process_weights_after_loading

    def wrapped_pwal(_self: Any, layer: nn.Module) -> None:
        if layer is module and fold_fn(layer):
            return
        layer.quant_method = orig_qm
        orig_pwal(layer)

    cloned_qm.process_weights_after_loading = types.MethodType(wrapped_pwal, cloned_qm)
    module.quant_method = cloned_qm


def _dequant_weight_fp32(module: nn.Module) -> torch.Tensor:
    w = module.weight.data
    if w.dtype == torch.float8_e4m3fn and hasattr(module, "weight_scale"):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
        )

        return dequant_mxfp8_to_bf16(
            w.contiguous(), module.weight_scale.data.contiguous()
        ).to(torch.float32)
    return w.to(torch.float32)


def _install_coda_fold_proxies(
    layer: nn.Module,
    raw: LayerLoRA,
    scale: float,
) -> None:
    """Attach load-time Coda LoRA folding proxies to L36-39 linear modules."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    attn = layer.attn
    shexp = getattr(layer.ffn, "shared_experts", None)

    def _replace_with_bf16(module: nn.Module, w_fp32: torch.Tensor) -> None:
        w_bf16 = w_fp32.to(torch.bfloat16).contiguous()
        module.weight = nn.Parameter(w_bf16, requires_grad=False)
        if hasattr(module, "weight_scale"):
            delattr(module, "weight_scale")
        module.quant_method = UnquantizedLinearMethod()

    def _fp32_delta_t(
        a: torch.Tensor, b: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        af = a.to(device=device, dtype=torch.float32)
        bf = b.to(device=device, dtype=torch.float32)
        return torch.matmul(af, bf * scale).t()

    # 1. attn.fused_wqa_wkv (ReplicatedLinear: [q_rank + kv_rank, hidden])
    if (raw.wq_a is not None or raw.wkv is not None) and hasattr(attn, "fused_wqa_wkv"):
        mod = attn.fused_wqa_wkv

        def fold_wqa_wkv(m: nn.Module) -> bool:
            dev = m.weight.device
            w = _dequant_weight_fp32(m)
            if raw.wq_a is not None:
                w[: attn.q_lora_rank].add_(_fp32_delta_t(raw.wq_a[0], raw.wq_a[1], dev))
            if raw.wkv is not None:
                w[attn.q_lora_rank :].add_(_fp32_delta_t(raw.wkv[0], raw.wkv[1], dev))
            _replace_with_bf16(m, w)
            return True

        _attach_coda_fold_hook(mod, fold_wqa_wkv)

    # 2. attn.wq_b (ColumnParallelLinear: [n_local_heads * head_dim, q_lora_rank])
    if raw.wq_b is not None and hasattr(attn, "wq_b"):
        mod = attn.wq_b

        def fold_wq_b(m: nn.Module) -> bool:
            dev = m.weight.device
            tp_rank, tp_size = _tp_info()
            local_out = attn.n_local_heads * attn.head_dim
            b_shard = pad_and_slice_column(raw.wq_b[1], tp_rank, tp_size, local_out)
            w = _dequant_weight_fp32(m)
            w.add_(_fp32_delta_t(raw.wq_b[0], b_shard, dev))
            _replace_with_bf16(m, w)
            return True

        _attach_coda_fold_hook(mod, fold_wq_b)

    # 3. attn.wo_a (Grouped MXFP8 -> Grouped BF16 bmm)
    if raw.wo_a is not None and hasattr(attn, "wo_a"):
        mod = attn.wo_a

        def fold_wo_a(m: nn.Module) -> bool:
            dev = m.weight.device
            tp_rank, _ = _tp_info()
            g_local = attn.n_local_groups
            g0 = tp_rank * g_local
            g1 = g0 + g_local
            a_g = raw.wo_a[0][g0:g1].to(device=dev, dtype=torch.float32)
            b_g = raw.wo_a[1][g0:g1].to(device=dev, dtype=torch.float32) * scale
            w = _dequant_weight_fp32(m)
            o_rank = attn.o_lora_rank
            group_in = w.shape[1]
            # w is [G_local * o_rank, group_in] -> [G_local, group_in, o_rank]
            w_t = w.view(g_local, o_rank, group_in).transpose(1, 2).contiguous()
            w_t.add_(torch.bmm(a_g, b_g))
            for pname in ("weight", "weight_scale"):
                if hasattr(m, pname):
                    delattr(m, pname)
            m.register_buffer("wo_a_bf16_t", w_t.to(torch.bfloat16).contiguous(), persistent=False)
            m.quant_method = _FoldedGroupedBF16Method()
            try:
                from vllm_sm80.models.deepseek_v41.ops import sm80_wo_a_grouped

                sm80_wo_a_grouped._ADOPTED.discard(m)
            except Exception:
                pass
            return True

        _attach_coda_fold_hook(mod, fold_wo_a)

    # 4. attn.wo_b (RowParallelLinear: [hidden, n_local_groups * o_lora_rank])
    if raw.wo_b is not None and hasattr(attn, "wo_b"):
        mod = attn.wo_b

        def fold_wo_b(m: nn.Module) -> bool:
            dev = m.weight.device
            tp_rank, tp_size = _tp_info()
            local_in = attn.n_local_groups * attn.o_lora_rank
            a_shard = pad_and_slice_row(raw.wo_b[0], tp_rank, tp_size, local_in)
            w = _dequant_weight_fp32(m)
            w.add_(_fp32_delta_t(a_shard, raw.wo_b[1], dev))
            _replace_with_bf16(m, w)
            return True

        _attach_coda_fold_hook(mod, fold_wo_b)

    # 5. shared_experts.gate_up_proj (MergedColumnParallelLinear: [2 * inter_local, hidden])
    if shexp is not None and (raw.w1 is not None or raw.w3 is not None):
        mod = shexp.gate_up_proj

        def fold_gate_up(m: nn.Module) -> bool:
            dev = m.weight.device
            tp_rank, tp_size = _tp_info()
            inter_local = m.output_size_per_partition // 2
            w = _dequant_weight_fp32(m)
            if raw.w1 is not None:
                b1 = pad_and_slice_column(raw.w1[1], tp_rank, tp_size, inter_local)
                w[:inter_local].add_(_fp32_delta_t(raw.w1[0], b1, dev))
            if raw.w3 is not None:
                b3 = pad_and_slice_column(raw.w3[1], tp_rank, tp_size, inter_local)
                w[inter_local:].add_(_fp32_delta_t(raw.w3[0], b3, dev))
            _replace_with_bf16(m, w)
            return True

        _attach_coda_fold_hook(mod, fold_gate_up)

    # 6. shared_experts.down_proj (RowParallelLinear: [hidden, inter_local])
    if shexp is not None and raw.w2 is not None:
        mod = shexp.down_proj

        def fold_down(m: nn.Module) -> bool:
            dev = m.weight.device
            tp_rank, tp_size = _tp_info()
            inter_local = shexp.gate_up_proj.output_size_per_partition // 2
            a2 = pad_and_slice_row(raw.w2[0], tp_rank, tp_size, inter_local)
            w = _dequant_weight_fp32(m)
            w.add_(_fp32_delta_t(a2, raw.w2[1], dev))
            _replace_with_bf16(m, w)
            return True

        _attach_coda_fold_hook(mod, fold_down)

    layer._dsv41_coda_folded = True


def _install_attention_hooks(attn: nn.Module) -> None:
    """Wrap attention projections on an adapted layer to inject stem LoRA when active."""
    if getattr(attn, "_dsv41_loop_hooks_installed", False):
        return
    attn._dsv41_loop_hooks_installed = True
    attn._dsv41_lora_active = False
    attn._dsv41_lora: ShardedLayerLoRA | None = None

    # SM80 Ampere (DeepseekV41Sm80Attention) fast hook path:
    # - _fused_wqa_wkv_gemm: in-place fused wq_a+wkv LoRA (no .clone(), single x @ [A_q|A_kv])
    # - _sm80_weights: compatible with BOTH fused decode AND VLLM_DEEPSEEK_V41_ATTN_PIPELINE=1
    #   + VLLM_DEEPSEEK_V41_SPLITKV_DECODE=1
    # - _wo_a_proj & wo_b_partial: hooking wo_b_partial covers BOTH _o_proj AND
    #   sm80_split_reduce.py (VLLM_SM80_PREFILL_REDUCE_OVERLAP=1) with 0 extra AllReduces!
    if hasattr(attn, "_sm80_weights") and hasattr(attn, "_wo_a_proj"):
        import dataclasses as _dc

        orig_fused_wqa_wkv = attn._fused_wqa_wkv_gemm
        orig_sm80_weights = attn._sm80_weights
        orig_wo_a_proj = attn._wo_a_proj
        orig_wo_b_partial = attn.wo_b_partial
        orig_o_proj = attn._o_proj

        def hooked_sm80_fused_wqa_wkv(hidden_states: torch.Tensor) -> torch.Tensor:
            qr_kv = orig_fused_wqa_wkv(hidden_states)
            if not attn._dsv41_lora_active or attn._dsv41_lora is None:
                return qr_kv
            lora = attn._dsv41_lora
            if lora.wqa_wkv_a is not None and lora.wqa_wkv_b_blk is not None:
                return add_lora_delta_prescaled_(
                    qr_kv, hidden_states, lora.wqa_wkv_a, lora.wqa_wkv_b_blk
                )
            if lora.wq_a is not None:
                qr_kv[..., : attn.q_lora_rank].add_(
                    lora_delta_prescaled(
                        hidden_states, lora.wq_a[0], lora.wq_a[1], qr_kv.dtype
                    )
                )
            if lora.wkv is not None:
                qr_kv[..., attn.q_lora_rank :].add_(
                    lora_delta_prescaled(
                        hidden_states, lora.wkv[0], lora.wkv[1], qr_kv.dtype
                    )
                )
            return qr_kv

        _sm80_w_cache: dict[tuple[Any, int], tuple[Any, Any]] = {}

        def hooked_sm80_weights(device: torch.device) -> Any:
            if not attn._dsv41_lora_active or attn._dsv41_lora is None:
                return orig_sm80_weights(device)
            lora = attn._dsv41_lora
            if lora.wq_b is None:
                return orig_sm80_weights(device)
            key = (device, id(lora))
            cached = _sm80_w_cache.get(key)
            if cached is not None and cached[0] is lora:
                return cached[1]
            w = orig_sm80_weights(device)
            base_wq_b = w.wq_b
            wqb_a, wqb_b = lora.wq_b

            def wq_b_with_lora(qr: torch.Tensor) -> torch.Tensor:
                q = base_wq_b(qr)
                if isinstance(q, tuple):
                    q0 = add_lora_delta_prescaled_(q[0], qr, wqb_a, wqb_b)
                    return (q0, *q[1:])
                return add_lora_delta_prescaled_(q, qr, wqb_a, wqb_b)

            wrapped = _dc.replace(w, wq_b=wq_b_with_lora)
            _sm80_w_cache[key] = (lora, wrapped)
            return wrapped

        def hooked_sm80_wo_a_proj(attn_out: torch.Tensor) -> torch.Tensor:
            z_flat = orig_wo_a_proj(attn_out)
            if not attn._dsv41_lora_active or attn._dsv41_lora is None:
                return z_flat
            lora = attn._dsv41_lora
            if lora.wo_a_a_blk is not None and lora.wo_a_b_blk is not None:
                return add_lora_delta_prescaled_(
                    z_flat, attn_out, lora.wo_a_a_blk, lora.wo_a_b_blk
                )
            if lora.wo_a is None:
                return z_flat
            T = attn_out.shape[0]
            x_groups = attn_out.view(T, attn.n_local_groups, -1)
            d = grouped_wo_a_lora_delta_prescaled(
                x_groups, lora.wo_a[0], lora.wo_a[1], z_flat.dtype
            ).reshape(T, -1)
            z_flat.add_(d)
            return z_flat

        def hooked_sm80_wo_b_partial(attn_out: torch.Tensor) -> torch.Tensor:
            if not attn._dsv41_lora_active or attn._dsv41_lora is None:
                return orig_wo_b_partial(attn_out)
            lora = attn._dsv41_lora
            if lora.wo_a is None and lora.wo_b is None:
                return orig_wo_b_partial(attn_out)
            z_flat = hooked_sm80_wo_a_proj(attn_out)
            partial = attn.wo_b.quant_method.apply(attn.wo_b, z_flat, None)
            if lora.wo_b is not None:
                add_lora_delta_prescaled_(partial, z_flat, lora.wo_b[0], lora.wo_b[1])
            return partial

        def hooked_sm80_o_proj(attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            if not attn._dsv41_lora_active or attn._dsv41_lora is None:
                return orig_o_proj(attn_out, positions)
            lora = attn._dsv41_lora
            if lora.wo_a is None and lora.wo_b is None:
                return orig_o_proj(attn_out, positions)
            if attn.reduces_wo_b():
                return attn.reduce_wo_b(hooked_sm80_wo_b_partial(attn_out))
            z_flat = hooked_sm80_wo_a_proj(attn_out)
            out = attn._wo_b_proj(z_flat)
            if lora.wo_b is not None:
                d = lora_delta_prescaled(z_flat, lora.wo_b[0], lora.wo_b[1], out.dtype)
                if getattr(attn.wo_b, "reduce_results", True):
                    d = _tp_all_reduce(d)
                out.add_(d)
            return out

        attn._fused_wqa_wkv_gemm = hooked_sm80_fused_wqa_wkv
        attn._sm80_weights = hooked_sm80_weights
        attn._wo_a_proj = hooked_sm80_wo_a_proj
        attn.wo_b_partial = hooked_sm80_wo_b_partial
        attn._o_proj = hooked_sm80_o_proj
        return

    # Non-SM80 FlashMLA / SM120 fallback path (kept intact)
    attn.__dict__["_can_fuse_query_quant"] = False
    attn.wo_a.requires_unquantized_input = True
    if getattr(attn, "accepts_unnormed_unroped_query", False):
        raise NotImplementedError(
            f"{attn.prefix}: accepts_unnormed_unroped_query=True is not supported."
        )
    if not (hasattr(attn, "_einsum_recipe") and hasattr(attn, "_tma_aligned_scales")):
        raise NotImplementedError(
            f"{attn.prefix} ({type(attn).__name__}): missing _einsum_recipe/_tma_aligned_scales."
        )

    orig_fused_wqa_wkv = attn._fused_wqa_wkv_gemm
    orig_wq_b_proj = attn._wq_b_proj
    orig_o_proj = attn._o_proj

    def hooked_fused_wqa_wkv(hidden_states: torch.Tensor) -> torch.Tensor:
        qr_kv = orig_fused_wqa_wkv(hidden_states)
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return qr_kv
        lora = attn._dsv41_lora
        if lora.wq_a is not None:
            qr_kv[..., : attn.q_lora_rank].add_(
                lora_delta_prescaled(hidden_states, lora.wq_a[0], lora.wq_a[1], qr_kv.dtype)
            )
        if lora.wkv is not None:
            qr_kv[..., attn.q_lora_rank :].add_(
                lora_delta_prescaled(hidden_states, lora.wkv[0], lora.wkv[1], qr_kv.dtype)
            )
        return qr_kv

    def hooked_wq_b_proj(qr: Any, qr_scale: torch.Tensor | None = None) -> torch.Tensor:
        q = orig_wq_b_proj(qr, qr_scale)
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return q
        lora = attn._dsv41_lora
        if lora.wq_b is None:
            return q
        return q + lora_delta_prescaled(qr, lora.wq_b[0], lora.wq_b[1], q.dtype)

    def hooked_o_proj(attn_out: Any, positions: torch.Tensor) -> torch.Tensor:
        if not attn._dsv41_lora_active or attn._dsv41_lora is None:
            return orig_o_proj(attn_out, positions)
        lora = attn._dsv41_lora
        if lora.wo_a is None and lora.wo_b is None:
            return orig_o_proj(attn_out, positions)
        o = attn_out[:, : attn.n_local_heads, :]
        cos_sin_cache = attn.rotary_emb.cos_sin_cache
        heads_per_group = attn.n_local_heads // attn.n_local_groups
        z = attn.wo_a.grouped_forward(
            o,
            positions,
            cos_sin_cache,
            n_groups=attn.n_local_groups,
            heads_per_group=heads_per_group,
            nope_dim=attn.nope_head_dim,
            rope_dim=attn.rope_head_dim,
            o_lora_rank=attn.o_lora_rank,
            einsum_recipe=attn._einsum_recipe,
            tma_aligned_scales=attn._tma_aligned_scales,
        )
        if lora.wo_a is not None:
            x_groups = attn.wo_a.grouped_input(
                o,
                positions,
                cos_sin_cache,
                n_groups=attn.n_local_groups,
                heads_per_group=heads_per_group,
                nope_dim=attn.nope_head_dim,
                rope_dim=attn.rope_head_dim,
            )
            z = z + grouped_wo_a_lora_delta_prescaled(
                x_groups, lora.wo_a[0], lora.wo_a[1], z.dtype
            )
        z_flat = z.flatten(1)
        out = attn._wo_b_proj(z_flat)
        if lora.wo_b is not None:
            d = lora_delta_prescaled(z_flat, lora.wo_b[0], lora.wo_b[1], out.dtype)
            if getattr(attn.wo_b, "reduce_results", True):
                d = _tp_all_reduce(d)
            out.add_(d)
        return out

    attn._fused_wqa_wkv_gemm = hooked_fused_wqa_wkv
    attn._wq_b_proj = hooked_wq_b_proj
    attn._o_proj = hooked_o_proj


def _install_shared_expert_hooks(layer: nn.Module, *, expect_shared_lora: bool = False) -> None:
    """Wrap `layer.ffn.shared_experts` (DeepseekV4MLP) for fused w1/w3/w2 LoRA."""
    experts = getattr(layer.ffn, "experts", None)
    if getattr(experts, "has_fused_shared_experts", False):
        raise NotImplementedError(
            "dsv41_loop requires unfused shared_experts on adapted layers."
        )
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is None:
        if expect_shared_lora:
            raise RuntimeError(
                "dsv41_loop adapter has shared_experts LoRA weights, but layer.ffn.shared_experts is None."
            )
        return
    if getattr(shexp, "_dsv41_loop_hooks_installed", False):
        return
    shexp._dsv41_loop_hooks_installed = True
    shexp._dsv41_lora_active = False
    shexp._dsv41_lora: ShardedLayerLoRA | None = None

    orig_forward = shexp.forward

    def hooked_forward(x: torch.Tensor) -> torch.Tensor:
        if not shexp._dsv41_lora_active or shexp._dsv41_lora is None:
            return orig_forward(x)
        lora = shexp._dsv41_lora
        if lora.w1 is None and lora.w3 is None and lora.w2 is None:
            return orig_forward(x)
        gate_up, _ = shexp.gate_up_proj(x)
        inter_local = gate_up.shape[-1] // 2
        if lora.w13_a is not None and lora.w13_b_blk is not None:
            add_lora_delta_prescaled_(gate_up, x, lora.w13_a, lora.w13_b_blk)
        else:
            if lora.w1 is not None:
                gate_up[..., :inter_local].add_(
                    lora_delta_prescaled(x, lora.w1[0], lora.w1[1], gate_up.dtype)
                )
            if lora.w3 is not None:
                gate_up[..., inter_local:].add_(
                    lora_delta_prescaled(x, lora.w3[0], lora.w3[1], gate_up.dtype)
                )
        act = shexp.act_fn(gate_up)
        out, _ = shexp.down_proj(act)
        if lora.w2 is not None:
            if getattr(shexp.down_proj, "reduce_results", False):
                d = _tp_all_reduce(lora_delta_prescaled(act, lora.w2[0], lora.w2[1], out.dtype))
                out.add_(d)
            else:
                add_lora_delta_prescaled_(out, act, lora.w2[0], lora.w2[1])
        return out

    shexp.forward = hooked_forward


def _register_pass_swa_caches(
    attn: nn.Module,
    cache_config: Any,
    num_passes: int,
    *,
    allow_bounded_replay: bool = False,
) -> None:
    """Register per-pass 128-token `DeepseekV4SWACache` modules."""
    from vllm.models.deepseek_v41.attention import DeepseekV4SWACache

    attn._base_swa_cache_layer = attn.swa_cache_layer
    if num_passes <= 1:
        attn.pass_swa_caches = nn.ModuleList()
        return
    packed_stride_align = (
        math.lcm(attn.swa_bytes_per_token, attn.compressed_bytes_per_token)
        if getattr(attn, "kv_mxfp8", False)
        else None
    )
    use_bounded = (
        bool(getattr(attn.swa_cache_layer, "bounded_replay", False))
        if allow_bounded_replay
        else False
    )
    attn.pass_swa_caches = nn.ModuleList(
        [
            DeepseekV4SWACache(
                head_dim=attn.head_dim,
                window_size=attn.window_size,
                dtype=attn.kv_cache_torch_dtype,
                prefix=f"{attn.prefix}.swa_cache.pass{p}",
                cache_config=cache_config,
                backend_cls=attn.swa_backend_cls,
                block_size=attn.swa_cache_layer.block_size,
                packed_bytes_per_token=attn.swa_bytes_per_token,
                packed_page_alignment=attn.kv_page_alignment,
                packed_block_stride_alignment=packed_stride_align,
                bounded_replay=use_bounded,
            )
            for p in range(1, num_passes)
        ]
    )


def _set_layer_lora_active(layer: nn.Module, active: bool) -> None:
    if hasattr(layer.attn, "_dsv41_lora_active"):
        layer.attn._dsv41_lora_active = active
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is not None and hasattr(shexp, "_dsv41_lora_active"):
        shexp._dsv41_lora_active = active


def _set_layer_lora_pass(layer: nn.Module, pass_idx: int, active: bool) -> None:
    """Select p=0 (`_dsv41_lora_p0`) vs p>=1 (`_dsv41_lora_loop`) LoRA buffers cleanly for CUDA Graphs."""
    attn = layer.attn
    if hasattr(attn, "_dsv41_lora_active"):
        has_slots = any(hasattr(attn, a) for a in ("_dsv41_lora_p0", "_dsv41_lora_loop", "_dsv41_lora"))
        if has_slots:
            p0 = getattr(attn, "_dsv41_lora_p0", None)
            loop_l = getattr(attn, "_dsv41_lora_loop", getattr(attn, "_dsv41_lora", None))
            attn._dsv41_lora = p0 if (pass_idx == 0 and p0 is not None) else loop_l
            attn._dsv41_lora_active = active and (attn._dsv41_lora is not None)
        else:
            attn._dsv41_lora_active = active
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is not None and hasattr(shexp, "_dsv41_lora_active"):
        p0 = getattr(shexp, "_dsv41_lora_p0", None)
        loop_l = getattr(shexp, "_dsv41_lora_loop", getattr(shexp, "_dsv41_lora", None))
        shexp._dsv41_lora = p0 if (pass_idx == 0 and p0 is not None) else loop_l
        shexp._dsv41_lora_active = active and (shexp._dsv41_lora is not None)


def _set_layer_swa_pass(layer: nn.Module, pass_idx: int) -> None:
    attn = layer.attn
    if pass_idx == 0:
        attn.swa_cache_layer = attn._base_swa_cache_layer
    else:
        attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]


def _materialize_mhc_post(
    hidden_states: Any,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    *,
    fuse_mhc_all_reduce: bool,
    boundary_all_reduce_fn: Any,
    mhc_post_fn: Any,
) -> torch.Tensor:
    """Fold delayed FFN output into the 4-stream hyper-connection state `[T, hc, D]`."""
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError(
            f"boundary layer produced unfinalized MoEOutput ({type(hidden_states)}); "
            "defer_finalize must be disabled on loop boundary layers."
        )
    if fuse_mhc_all_reduce:
        hidden_states = boundary_all_reduce_fn(hidden_states)
    return mhc_post_fn(hidden_states, residual, post_mix, res_mix)


def run_looped_layers(
    model: Any,
    *,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    post_mix: torch.Tensor | None,
    res_mix: torch.Tensor | None,
    residual: torch.Tensor | None,
    aux_hidden_by_layer: dict[int, torch.Tensor],
    engram_hashes: torch.Tensor | None,
    engram_mask: torch.Tensor | None,
    cfg: LoopRuntimeConfig,
    bundle: LoopAdapterBundle,
    device_entries: dict[int, _DeviceEntry],
    boundary_all_reduce_fn: Any,
    mhc_post_fn: Any,
    entry_fn: Any = None,
    loop_cd_fn: Any = None,
    active_depth: int | None = None,
    start_layer_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute prelude -> T core passes (WorkspaceEntry + per-pass SWA) -> LoopCD -> coda.

    When `active_depth == 0` ('stock' mode), runs 1 core pass with 0 LoRA weights active
    (both core and coda LoRAs disabled, bitwise identical to pure stock base).
    """
    stock_mode = False
    eff_depth = int(cfg.depth)
    if active_depth is not None:
        if int(active_depth) == 0:
            stock_mode = True
            eff_depth = 1
        else:
            eff_depth = max(1, min(int(cfg.depth), int(active_depth)))
    core_start = bundle.core_start
    core_end = bundle.core_end
    start_layer = model.start_layer if start_layer_override is None else int(start_layer_override)
    end_layer = model.end_layer

    if start_layer > core_start or end_layer < core_end:
        raise NotImplementedError(
            f"Pipeline parallelism splitting the loop core [{core_start}, {core_end}) "
            f"across ranks [{start_layer}, {end_layer}) is not supported."
        )

    # 1. Prelude: layers [start_layer, core_start), never adapted.
    # Under VLLM_PP_LAYER_PARTITION=24,16, start_layer == core_start == 24:
    # Stage 0 ended at boundary layer 23, so incoming hidden_states IS anchor_h
    # (materialized [T, hc, D]) and incoming pre_mix IS anchor_pre!
    if start_layer < core_start:
        hidden_states, residual, post_mix, res_mix, pre_mix = model._run_layers(
            range(start_layer, core_start),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
            engram_hashes,
            engram_mask,
        )
        anchor_h = _materialize_mhc_post(
            hidden_states,
            residual,
            post_mix,
            res_mix,
            fuse_mhc_all_reduce=getattr(model, "fuse_mhc_all_reduce", False),
            boundary_all_reduce_fn=boundary_all_reduce_fn,
            mhc_post_fn=mhc_post_fn,
        )
        anchor_pre = pre_mix
    else:
        if residual is not None:
            anchor_h = _materialize_mhc_post(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                fuse_mhc_all_reduce=getattr(model, "fuse_mhc_all_reduce", False),
                boundary_all_reduce_fn=boundary_all_reduce_fn,
                mhc_post_fn=mhc_post_fn,
            )
        else:
            anchor_h = hidden_states
        anchor_pre = pre_mix

    # Preserve topk_indices_buffer across passes if core_start is not an index source.
    saved_topk: torch.Tensor | None = None
    core_start_attn = model.layers[core_start].attn
    topk_buf = getattr(model, "topk_indices_buffer", None)
    if (
        eff_depth > 1
        and topk_buf is not None
        and not getattr(core_start_attn, "is_index_source", True)
    ):
        saved_topk = topk_buf[: positions.shape[0]].clone()

    # 2. Core passes p = 0 .. eff_depth - 1 over layers [core_start, core_end).
    s_first: torch.Tensor | None = None
    s_prev: torch.Tensor | None = None
    s_curr: torch.Tensor | None = None
    s_pre_curr: torch.Tensor | None = None

    try:
        for p in range(eff_depth):
            if p > 0 and saved_topk is not None and topk_buf is not None:
                topk_buf[: positions.shape[0]].copy_(saved_topk)

            if p == 0:
                pass_in = anchor_h.clone() if eff_depth > 1 else anchor_h
            else:
                slot = min(p, bundle.passes - 1)
                de = device_entries[slot]
                if de.is_zero:
                    pass_in = anchor_h.clone() if p + 1 < eff_depth else anchor_h
                else:
                    assert s_curr is not None
                    if entry_fn is not None:
                        pass_in = entry_fn(
                            anchor_h,
                            s_curr,
                            de.tanh_gs,
                            de.gm,
                            de.a_s,
                            de.a_a,
                            de.b,
                            rms_scale_delta=bundle.rms_scale_delta,
                        )
                    else:
                        pass_in = entry_apply(
                            anchor_h,
                            s_curr,
                            de.gs,
                            de.gm,
                            de.a,
                            de.b,
                            zero_short_circuit=False,
                            rms_scale_delta=bundle.rms_scale_delta,
                        )

            lora_on = False if stock_mode else ((p >= 1) or bundle.control or (p == 0 and bundle.untied_p0))
            for lid in range(core_start, core_end):
                _set_layer_swa_pass(model.layers[lid], p)
                _set_layer_lora_pass(model.layers[lid], p, lora_on)

            p_x, p_res, p_post, p_rmix, p_pre = model._run_layers(
                range(core_start, core_end),
                pass_in,
                positions,
                input_ids,
                anchor_pre,
                None,
                None,
                None,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
            )
            s_next = _materialize_mhc_post(
                p_x,
                p_res,
                p_post,
                p_rmix,
                fuse_mhc_all_reduce=getattr(model, "fuse_mhc_all_reduce", False),
                boundary_all_reduce_fn=boundary_all_reduce_fn,
                mhc_post_fn=mhc_post_fn,
            )
            if p == 0:
                s_first = s_next
            s_prev = s_curr
            s_curr = s_next
            s_pre_curr = p_pre
    finally:
        for lid in range(core_start, core_end):
            _set_layer_swa_pass(model.layers[lid], 0)
            _set_layer_lora_active(model.layers[lid], False)

    assert s_curr is not None and s_pre_curr is not None

    # 3. Optional LoopCD-Hidden contrast before coda layer `core_end` (36).
    coda_in = s_curr
    if eff_depth >= 2 and cfg.cd_omega != 0.0:
        ref = s_prev if cfg.cd_ref == "prev" else s_first
        assert ref is not None
        if loop_cd_fn is not None:
            coda_in = loop_cd_fn(s_curr, ref, cfg.cd_omega)
        else:
            coda_in = loop_cd(s_curr, ref, cfg.cd_omega)

    # 4. Coda: layers [core_end, end_layer), LoRA active iff T > 1 or control or untied_p0 (and not folded).
    coda_lora_on = False if stock_mode else (eff_depth > 1 or bundle.control or bundle.untied_p0)
    try:
        for lid in range(core_end, end_layer):
            if not getattr(model.layers[lid], "_dsv41_coda_folded", False):
                _set_layer_lora_active(model.layers[lid], coda_lora_on)
        return model._run_layers(
            range(core_end, end_layer),
            coda_in,
            positions,
            input_ids,
            s_pre_curr,
            None,
            None,
            None,
            aux_hidden_by_layer,
            engram_hashes,
            engram_mask,
        )
    finally:
        for lid in range(core_end, end_layer):
            if not getattr(model.layers[lid], "_dsv41_coda_folded", False):
                _set_layer_lora_active(model.layers[lid], False)


def register() -> None:
    """vLLM general plugin entry point."""
    global _REGISTERED
    if _REGISTERED:
        return
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None:
        return

    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        logger.warning("dsv41_loop: non-CUDA platform detected; skipping NVIDIA model patch.")
        return

    _REGISTERED = True
    bundle = load_loop_bundle(cfg.loop_dir, zero=cfg.zero, t1_only=cfg.t1_only)
    logger.info(
        "dsv41_loop enabled: dir=%s depth=%d zero=%s cd_omega=%.3f cd_ref=%s "
        "anchor_only=%s core=[%d,%d) lora_dtype=%s fold_coda=%s triton_ops=%s "
        "bounded_replay=%s dynamic_depth=%s t1_only=%s fold_t1=%s",
        cfg.loop_dir,
        cfg.depth,
        cfg.zero,
        cfg.cd_omega,
        cfg.cd_ref,
        cfg.anchor_only,
        bundle.core_start,
        bundle.core_end,
        cfg.lora_dtype,
        cfg.fold_coda,
        cfg.triton_ops,
        cfg.allow_bounded_replay,
        cfg.dynamic_depth,
        cfg.t1_only,
        cfg.fold_t1,
    )

    if os.environ.get("DSV41_DSPARK_DIR", "").strip():
        from .dspark_overlay import register_dspark_runtime_hook

        register_dspark_runtime_hook()

    eff_default_depth = cfg.default_depth if cfg.default_depth is not None else cfg.depth
    if cfg.dynamic_depth:
        from .openai_control import install_openai_hooks, install_scheduler_hooks

        install_openai_hooks(max_depth=cfg.depth, default_depth=eff_default_depth)
        install_scheduler_hooks(default_depth=eff_default_depth)

    if cfg.depth == 1 and not cfg.dynamic_depth and not bundle.control and not bundle.untied_p0:
        logger.info("dsv41_loop depth=1 (stock mode): skipping model patching.")
        return

    if cfg.t1_only:
        import vllm.envs as vllm_envs
        import vllm.models.deepseek_v41.nvidia.model as dsv41_mod

        vllm_envs.VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION = True

        t1_layer_loras: dict[int, LayerLoRA] = {}
        if bundle.untied_p0:
            t1_layer_loras.update(bundle.core_p0_lora)
            t1_layer_loras.update(bundle.coda_lora)
        elif bundle.control:
            t1_layer_loras.update(bundle.core_lora)
            t1_layer_loras.update(bundle.coda_lora)

        orig_t1_model_init = dsv41_mod.DeepseekV4Model.__init__
        orig_t1_load_weights = dsv41_mod.DeepseekV4Model.load_weights
        orig_t1_select_attn_cls = dsv41_mod._select_dsv4_attn_cls

        def t1_select_attn_cls(vllm_config: Any) -> Any:
            cls = orig_t1_select_attn_cls(vllm_config)
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12:
                sm120_cls = getattr(dsv41_mod, "DeepseekV4FlashInferSM120Attention", None)
                if sm120_cls is not None and cls is not sm120_cls:
                    return sm120_cls
            if cls.__name__ in ("DeepseekV4MegaAttnAttention", "DeepseekV41HopperAttention"):
                return dsv41_mod.DeepseekV4FlashMLAAttention
            return cls

        dsv41_mod._select_dsv4_attn_cls = t1_select_attn_cls

        def t1_patched_model_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
            if not (cfg.fold_t1 and not cfg.zero):
                if not vllm_config.model_config.enforce_eager:
                    cg_mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
                    cg_mode_name = getattr(cg_mode, "name", str(cg_mode))
                    if not cfg.allow_cudagraph or cg_mode_name != "FULL_DECODE_ONLY":
                        raise RuntimeError(
                            "dsv41_loop t1_only without fold requires --enforce-eager "
                            "(or DSV41_LOOP_ALLOW_CUDAGRAPH=1 with FULL_DECODE_ONLY)."
                        )

            orig_t1_model_init(self, vllm_config=vllm_config, prefix=prefix)

            local_t1 = {
                lid: raw
                for lid, raw in t1_layer_loras.items()
                if self.start_layer <= lid < self.end_layer
            }
            self._dsv41_t1_local_lids = sorted(local_t1.keys())
            self._dsv41_t1_bound = False

            if not local_t1:
                msg = (
                    f"dsv41_loop: t1_only stage=[{self.start_layer},{self.end_layer}) "
                    "has 0 adapted layers; running untouched stock"
                )
                logger.info("%s", msg)
                print(f"[{msg}]", flush=True)
                return

            do_fold = bool(cfg.fold_t1 and not cfg.zero)
            for lid in self._dsv41_t1_local_lids:
                raw = local_t1[lid]
                if do_fold:
                    _install_coda_fold_proxies(self.layers[lid], raw, bundle.lora_scale)
                else:
                    _install_attention_hooks(self.layers[lid].attn)
                    _install_shared_expert_hooks(
                        self.layers[lid], expect_shared_lora=raw.has_shared_expert_lora()
                    )

        def t1_patched_load_weights(self: Any, weights: Any) -> set[str]:
            loaded = orig_t1_load_weights(self, weights)
            local_lids = getattr(self, "_dsv41_t1_local_lids", [])
            if local_lids and not getattr(self, "_dsv41_t1_bound", False):
                tp_rank, tp_size = _tp_info()
                device = next(self.layers[local_lids[0]].parameters()).device
                folded_count = sum(
                    1
                    for lid in local_lids
                    if getattr(self.layers[lid], "_dsv41_coda_folded", False)
                )
                if folded_count < len(local_lids):
                    for lid in local_lids:
                        layer = self.layers[lid]
                        if getattr(layer, "_dsv41_coda_folded", False):
                            continue
                        raw = t1_layer_loras[lid]
                        attn = layer.attn
                        shexp = getattr(layer.ffn, "shared_experts", None)
                        sharded = ShardedLayerLoRA(
                            raw,
                            scale=bundle.lora_scale,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            wq_b_local_out=attn.n_local_heads * attn.head_dim,
                            wo_a_local_groups=attn.n_local_groups,
                            wo_b_local_in=attn.n_local_groups * attn.o_lora_rank,
                            shexp_local_inter=(
                                shexp.gate_up_proj.output_size_per_partition // 2
                                if shexp is not None
                                else None
                            ),
                            device=device,
                            lora_dtype=cfg.lora_dtype,
                        )
                        attn._dsv41_lora = sharded
                        if shexp is not None:
                            shexp._dsv41_lora = sharded
                        _set_layer_lora_active(layer, not cfg.zero)
                self._dsv41_t1_bound = True
                msg = (
                    f"dsv41_loop: t1_only bound weights on tp_rank={tp_rank}/{tp_size} "
                    f"device={device} stage=[{self.start_layer},{self.end_layer}) "
                    f"(depth=1 zero={cfg.zero} cd_omega=0.000 t1_only=True "
                    f"fold_t1={cfg.fold_t1} t1_folded={folded_count}/{len(local_lids)} "
                    f"lora_dtype={cfg.lora_dtype})"
                )
                logger.info("%s", msg)
                print(f"[{msg}]", flush=True)
            return loaded

        dsv41_mod.DeepseekV4Model.__init__ = t1_patched_model_init
        dsv41_mod.DeepseekV4Model.load_weights = t1_patched_load_weights
        return

    entry_fn = None
    loop_cd_fn = None
    if cfg.triton_ops:
        from .triton_ops import triton_entry_apply, triton_loop_cd

        entry_fn = triton_entry_apply
        loop_cd_fn = triton_loop_cd

    import vllm.envs as vllm_envs

    vllm_envs.VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION = True

    import vllm.models.deepseek_v41.nvidia.model as dsv41_mod
    from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
    from vllm.model_executor.models.utils import extract_layer_index

    orig_model_init = dsv41_mod.DeepseekV4Model.__init__
    orig_model_forward = dsv41_mod.DeepseekV4Model.forward
    orig_model_load_weights = dsv41_mod.DeepseekV4Model.load_weights
    orig_causal_init = dsv41_mod.DeepseekV41LLMForCausalLM.__init__
    orig_defer_finalize = dsv41_mod.DeepseekV4MoE.defer_finalize
    orig_select_attn_cls = dsv41_mod._select_dsv4_attn_cls

    dsv41_mod._use_sequence_parallel = lambda _vllm_config: False
    if hasattr(dsv41_mod, "specialized_decode_config"):
        dsv41_mod.specialized_decode_config = lambda _vllm_config: None
    if hasattr(dsv41_mod, "records_decode_metadata"):
        dsv41_mod.records_decode_metadata = lambda _vllm_config: False

    boundary_layers = {bundle.core_start - 1, bundle.core_end - 1}

    def patched_defer_finalize(self: Any) -> None:
        if extract_layer_index(self.prefix) in boundary_layers:
            return
        orig_defer_finalize(self)

    dsv41_mod.DeepseekV4MoE.defer_finalize = patched_defer_finalize

    def patched_select_attn_cls(vllm_config: Any) -> Any:
        cls = orig_select_attn_cls(vllm_config)
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12:
            sm120_cls = getattr(dsv41_mod, "DeepseekV4FlashInferSM120Attention", None)
            if sm120_cls is not None and cls is not sm120_cls:
                return sm120_cls
        if cls.__name__ in ("DeepseekV4MegaAttnAttention", "DeepseekV41HopperAttention"):
            return dsv41_mod.DeepseekV4FlashMLAAttention
        return cls

    dsv41_mod._select_dsv4_attn_cls = patched_select_attn_cls

    def patched_causal_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_causal_init(self, *args, **kwargs)
        self.specialized_decode_config = None
        self.specialized_decode = None
        self.records_decode_metadata = False

    def _setup_t2_bounded_replay(self: Any, vllm_config: Any) -> None:
        """Enable T=2 YOCO SWA bounded prefill replay on BOTH 20,20 and 24,16!"""
        if not getattr(vllm_config.cache_config, "swa_bounded_replay", False):
            return
        cut = max(self.config.kv_source_layer_ids)

        # Case A: upstream already created decoder_replay_layers (e.g. 20,20 or PP=1).
        if self.decoder_replay_layers is not None:
            added = 0
            for lid in range(bundle.core_start, bundle.core_end):
                for p_cache in getattr(self.layers[lid].attn, "pass_swa_caches", ()):
                    self.decoder_replay_layers.metadata_prefixes.add(p_cache.prefix)
                    added += 1
            logger.info(
                "dsv41_loop: enabled T=%d bounded prefill replay on start=%d (added %d pass SWA prefixes).",
                cfg.depth,
                self.decoder_replay_start,
                added,
            )
            return

        # Case B: PP stage starts past `cut` (e.g. VLLM_PP_LAYER_PARTITION=24,16)
        # where sm80_model.py's KVSourceReplica(cut) already writes all N rows of
        # layer `cut`'s full KV + index K before super().forward() runs!
        plan = getattr(self, "_pp_kv_plan", None)
        if (
            plan is None
            or cut not in getattr(plan, "replicas", ())
            or self.end_layer < self.config.num_hidden_layers
            or self.start_layer >= self.end_layer
        ):
            logger.warning(
                "dsv41_loop: bounded replay skipped on stage [%d,%d) (plan=%s cut=%d).",
                self.start_layer,
                self.end_layer,
                plan,
                cut,
            )
            return

        parallel_config = vllm_config.parallel_config
        if self.use_sequence_parallel or parallel_config.use_ubatching:
            return
        if any(i >= self.start_layer for i in getattr(self.config, "engram_layer_ids", ())):
            return
        if not getattr(self.layers[self.start_layer].attn.swa_cache_layer, "bounded_replay", False):
            return

        metadata_prefixes: set[str] = set()
        rep_attn = self.layers[cut].attn
        if rep_attn.compressed_cache_prefix is not None:
            metadata_prefixes.add(rep_attn.compressed_cache_prefix)
        if rep_attn.indexer is not None:
            metadata_prefixes.add(rep_attn.indexer.k_cache.prefix)

        for lid in range(self.start_layer, self.end_layer):
            attn = self.layers[lid].attn
            metadata_prefixes.add(attn.swa_cache_layer.prefix)
            for p_cache in getattr(attn, "pass_swa_caches", ()):
                metadata_prefixes.add(p_cache.prefix)
            if attn.compressed_cache_prefix is not None:
                metadata_prefixes.add(attn.compressed_cache_prefix)
            if attn.indexer is not None:
                metadata_prefixes.add(attn.indexer.k_cache.prefix)

        def _compact_candidates_write_kv(*_args: Any) -> None:
            # KVSourceReplica(20) already wrote L20's KV for all N rows in sm80_model.forward.
            # Compact candidate_block_buffer to the K kept replay rows before L24/28/32/36 read it.
            replay = self.decoder_replay_layers
            cand = getattr(self, "candidate_block_buffer", None)
            if replay is not None and replay.replay_batch is not None and cand is not None:
                rows = replay.replay_batch.rows
                gathered = cand.index_select(0, rows)
                cand[: rows.numel()].copy_(gathered)

        self.decoder_replay_start = self.start_layer
        replay = DecoderReplayLayers(
            self.config.sliding_window,
            self._run_replay_layers,
            _compact_candidates_write_kv,
            metadata_prefixes,
            None,  # type: ignore[arg-type]  # No first_swa full-batch write on 24,16
        )
        replay._dsv41_loop_preserve_write_kv = True
        replay._dsv41_loop_write_batch_kv = _compact_candidates_write_kv
        self.decoder_replay_layers = replay
        msg = (
            f"dsv41_loop: enabled 24,16 T={cfg.depth} bounded prefill replay on stage "
            f"[{self.start_layer},{self.end_layer}) with KVSourceReplica({cut}) "
            f"({len(metadata_prefixes)} metadata prefixes, window={self.config.sliding_window})"
        )
        logger.info("%s", msg)
        print(f"[{msg}]", flush=True)

    def patched_model_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        if not vllm_config.model_config.enforce_eager:
            cg_mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
            cg_mode_name = getattr(cg_mode, "name", str(cg_mode))
            if not cfg.allow_cudagraph or cg_mode_name != "FULL_DECODE_ONLY":
                raise RuntimeError(
                    "dsv41_loop requires --enforce-eager (or DSV41_LOOP_ALLOW_CUDAGRAPH=1 with "
                    f"FULL_DECODE_ONLY; got allow_cg={cfg.allow_cudagraph}, cudagraph_mode={cg_mode_name})."
                )
        if getattr(vllm_config.cache_config, "swa_bounded_replay", False):
            if not cfg.allow_bounded_replay:
                raise RuntimeError(
                    "dsv41_loop requires --no-swa-bounded-replay (or DSV41_LOOP_ALLOW_BOUNDED_REPLAY=1)."
                )

        orig_model_init(self, vllm_config=vllm_config, prefix=prefix)

        if cfg.dynamic_depth:
            from .openai_control import install_worker_runner_hooks

            install_worker_runner_hooks(
                max_depth=cfg.depth,
                default_depth=eff_default_depth,
            )

        if self.end_layer <= bundle.core_start or self.start_layer >= bundle.core_end:
            self._dsv41_loop_active_stage = False
            logger.info(
                "dsv41_loop: PP stage [%d, %d) outside loop core [%d, %d); running untouched stock.",
                self.start_layer,
                self.end_layer,
                bundle.core_start,
                bundle.core_end,
            )
            return

        if self.start_layer > bundle.core_start or self.end_layer < bundle.core_end:
            raise NotImplementedError(
                f"dsv41_loop does not support pipeline parallelism splitting core "
                f"[{bundle.core_start}, {bundle.core_end}) across local range "
                f"[{self.start_layer}, {self.end_layer})."
            )

        self._dsv41_loop_active_stage = True
        self._dsv41_loop_cfg = cfg
        self._dsv41_loop_bundle = bundle
        self._dsv41_loop_weights_bound = False
        self._dsv41_loop_entries: dict[int, _DeviceEntry] = {}
        self._dsv41_active_depth: int | None = None

        if getattr(self, "fuse_mhc_all_reduce", False):
            for lid in (bundle.core_start - 1, bundle.core_end - 1):
                if self.start_layer <= lid < self.end_layer:
                    moe = self.layers[lid].ffn
                    if hasattr(moe, "moe_config"):
                        moe.moe_config.defer_finalize = False

        # Register per-pass SWA caches for core layers [core_start, core_end).
        for lid in range(bundle.core_start, bundle.core_end):
            _register_pass_swa_caches(
                self.layers[lid].attn,
                vllm_config.cache_config,
                cfg.depth,
                allow_bounded_replay=cfg.allow_bounded_replay,
            )

        # Install hooks on core layers (covering both core_lora and optional v2 core_p0_lora).
        core_hook_lids = sorted(set(bundle.core_lora.keys()) | set(bundle.core_p0_lora.keys()))
        for lid in core_hook_lids:
            if self.start_layer <= lid < self.end_layer:
                raw_loop = bundle.core_lora.get(lid)
                raw_p0 = bundle.core_p0_lora.get(lid)
                expect_sh = bool(
                    (raw_loop is not None and raw_loop.has_shared_expert_lora())
                    or (raw_p0 is not None and raw_p0.has_shared_expert_lora())
                )
                _install_attention_hooks(self.layers[lid].attn)
                _install_shared_expert_hooks(self.layers[lid], expect_shared_lora=expect_sh)

        # Coda layers: either fold LoRAs directly into BF16 weights at load time (0 runtime LoRA!)
        # or install runtime LoRA hooks.
        do_fold_coda = cfg.fold_coda and (cfg.depth > 1 or bundle.control or bundle.untied_p0) and not cfg.zero
        for lid, raw in bundle.coda_lora.items():
            if self.start_layer <= lid < self.end_layer:
                if do_fold_coda:
                    _install_coda_fold_proxies(self.layers[lid], raw, bundle.lora_scale)
                else:
                    _install_attention_hooks(self.layers[lid].attn)
                    _install_shared_expert_hooks(
                        self.layers[lid], expect_shared_lora=raw.has_shared_expert_lora()
                    )

        # Wire T=2 YOCO bounded prefill replay (both 20,20 and 24,16!)
        if cfg.allow_bounded_replay:
            _setup_t2_bounded_replay(self, vllm_config)

    def _bind_loop_weights(self: Any) -> None:
        if getattr(self, "_dsv41_loop_weights_bound", False):
            return
        tp_rank, tp_size = _tp_info()
        sample_layer = self.layers[bundle.core_start]
        device = next(sample_layer.parameters()).device

        self._dsv41_loop_entries = {
            q: _DeviceEntry((ew.anchor_only() if cfg.anchor_only else ew).to(device))
            for q, ew in bundle.entries.items()
        }

        def bind_layer(lid: int, raw: LayerLoRA, *, slot: str = "loop") -> None:
            layer = self.layers[lid]
            if getattr(layer, "_dsv41_coda_folded", False):
                return
            attn = layer.attn
            wq_b_local_out = attn.n_local_heads * attn.head_dim
            wo_a_local_groups = attn.n_local_groups
            wo_b_local_in = attn.n_local_groups * attn.o_lora_rank
            shexp = getattr(layer.ffn, "shared_experts", None)
            shexp_local_inter = (
                shexp.gate_up_proj.output_size_per_partition // 2
                if shexp is not None
                else None
            )
            sharded = ShardedLayerLoRA(
                raw,
                scale=bundle.lora_scale,
                tp_rank=tp_rank,
                tp_size=tp_size,
                wq_b_local_out=wq_b_local_out,
                wo_a_local_groups=wo_a_local_groups,
                wo_b_local_in=wo_b_local_in,
                shexp_local_inter=shexp_local_inter,
                device=device,
                lora_dtype=cfg.lora_dtype,
            )
            if slot == "p0":
                attn._dsv41_lora_p0 = sharded
                if not hasattr(attn, "_dsv41_lora") or attn._dsv41_lora is None:
                    attn._dsv41_lora = sharded
                if shexp is not None:
                    shexp._dsv41_lora_p0 = sharded
                    if not hasattr(shexp, "_dsv41_lora") or shexp._dsv41_lora is None:
                        shexp._dsv41_lora = sharded
            else:
                attn._dsv41_lora_loop = sharded
                attn._dsv41_lora = sharded
                if shexp is not None:
                    shexp._dsv41_lora_loop = sharded
                    shexp._dsv41_lora = sharded

        for lid, raw in bundle.core_lora.items():
            if self.start_layer <= lid < self.end_layer:
                bind_layer(lid, raw, slot="loop")
        for lid, raw in bundle.core_p0_lora.items():
            if self.start_layer <= lid < self.end_layer:
                bind_layer(lid, raw, slot="p0")
        coda_folded_count = 0
        for lid, raw in bundle.coda_lora.items():
            if self.start_layer <= lid < self.end_layer:
                if getattr(self.layers[lid], "_dsv41_coda_folded", False):
                    coda_folded_count += 1
                else:
                    bind_layer(lid, raw)

        _rep = getattr(self, "decoder_replay_layers", None)
        if _rep is not None and getattr(_rep, "_dsv41_loop_preserve_write_kv", False):
            _wkv = getattr(_rep, "_dsv41_loop_write_batch_kv", None)
            if _wkv is not None and _rep.write_batch_kv is not _wkv:
                logger.warning("dsv41_loop: restoring overwritten replay.write_batch_kv -> _compact_candidates_write_kv")
                _rep.write_batch_kv = _wkv
        self._dsv41_loop_weights_bound = True
        msg = (
            f"dsv41_loop: bound weights on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} zero={cfg.zero} cd_omega={cfg.cd_omega:.3f} "
            f"lora_dtype={cfg.lora_dtype} triton_ops={cfg.triton_ops} "
            f"coda_folded={coda_folded_count}/{len(bundle.coda_lora)} "
            f"bounded_replay={self.decoder_replay_layers is not None})"
        )
        logger.info("%s", msg)
        print(f"[{msg}]", flush=True)

    def patched_load_weights(self: Any, weights: Any) -> set[str]:
        loaded = orig_model_load_weights(self, weights)
        if getattr(self, "_dsv41_loop_active_stage", False) and not getattr(
            self, "_dsv41_loop_weights_bound", False
        ):
            _bind_loop_weights(self)
        return loaded

    def patched_model_forward(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        decode_step: Any = None,
    ) -> Any:
        if not getattr(self, "_dsv41_loop_active_stage", False):
            return orig_model_forward(
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds=inputs_embeds,
                lookback_token_ids=lookback_token_ids,
                decode_step=decode_step,
            )
        if decode_step is not None:
            raise RuntimeError("dsv41_loop: decode_step must be None")
        if not self._dsv41_loop_weights_bound:
            _bind_loop_weights(self)

        orig_run_layers = self._run_layers

        def looped_run_layers(
            layer_ids: range,
            hidden_states: Any,
            pos: torch.Tensor,
            in_ids: torch.Tensor | None,
            pre_mix: torch.Tensor | None,
            post_mix: torch.Tensor | None,
            res_mix: torch.Tensor | None,
            residual: torch.Tensor | None,
            aux_hidden_by_layer: dict[int, torch.Tensor],
            engram_hashes: torch.Tensor | None = None,
            engram_mask: torch.Tensor | None = None,
        ) -> Any:
            if layer_ids.start <= bundle.core_start and layer_ids.stop == self.end_layer:
                self._run_layers = orig_run_layers
                try:
                    return run_looped_layers(
                        self,
                        hidden_states=hidden_states,
                        positions=pos,
                        input_ids=in_ids,
                        pre_mix=pre_mix,
                        post_mix=post_mix,
                        res_mix=res_mix,
                        residual=residual,
                        aux_hidden_by_layer=aux_hidden_by_layer,
                        engram_hashes=engram_hashes,
                        engram_mask=engram_mask,
                        cfg=self._dsv41_loop_cfg,
                        bundle=self._dsv41_loop_bundle,
                        device_entries=self._dsv41_loop_entries,
                        boundary_all_reduce_fn=getattr(dsv41_mod, "boundary_all_reduce", None),
                        mhc_post_fn=(
                            getattr(self.layers[self.start_layer], "_mhc_ops", None).mhc_post
                            if getattr(self.layers[self.start_layer], "_mhc_ops", None) is not None
                            else dsv41_mod.mhc_post_tilelang
                        ),
                        entry_fn=entry_fn,
                        loop_cd_fn=loop_cd_fn,
                        active_depth=(
                            getattr(self, "_dsv41_active_depth", None)
                            if self._dsv41_loop_cfg.dynamic_depth
                            else None
                        ),
                        start_layer_override=layer_ids.start,
                    )
                finally:
                    self._run_layers = orig_run_layers
            return orig_run_layers(
                layer_ids,
                hidden_states,
                pos,
                in_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
            )

        self._run_layers = looped_run_layers
        try:
            return orig_model_forward(
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds=inputs_embeds,
                lookback_token_ids=lookback_token_ids,
                decode_step=None,
            )
        finally:
            self._run_layers = orig_run_layers

    dsv41_mod.DeepseekV41LLMForCausalLM.__init__ = patched_causal_init
    dsv41_mod.DeepseekV4Model.__init__ = patched_model_init
    dsv41_mod.DeepseekV4Model.load_weights = patched_load_weights
    dsv41_mod.DeepseekV4Model.forward = patched_model_forward

