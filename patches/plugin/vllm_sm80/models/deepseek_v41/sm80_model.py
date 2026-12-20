# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 model classes of the sm_80 fork.

The fork plugin (``vllm_sm80.plugin``) registers these in vLLM's model
registry in place of the upstream ``DeepseekV41ForCausalLM`` (the vision
wrapper around the text model) and the DSpark drafter
(``DSparkV41DraftModel``). Each subclasses the upstream class, keeps its
name, and is built by the upstream constructor; the modules it builds are
then given the fork classes below, so every module and parameter keeps its
upstream name (and the EXL3 checkpoint maps onto them through
``sm80_exl3.DeepseekV41Exl3Layout``).

What changes on sm_80:

- mHC runs in the reference's FP32 formulas (``ops/sm80_mhc.py``) instead of
  the TileLang/DeepGEMM kernels: the decoder layers' forward and ``write_kv``
  (the decoder replay's KV write), the backbone's final post and the DSpark
  drafter's forward call them. With
  ``VLLM_DEEPSEEK_V41_FUSED_MHC`` the decoder layers' delayed pre and fused post +
  pre run through the sm_80 mHC kernel A instead, with the finish in torch or,
  with ``VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH``, as a second kernel
  (``ops/sm80_mhc_fused.py``, same contracts and rounding points; :func:`mhc_ops`);
- each MoE keeps the upstream modules and EXL3 experts, with an FP32 gate and
  the reference routing (``sm80_moe.adopt_moe``);
- the drafter holds no embedding or LM head of its own (the DSpark loader
  aliases the target's), and keeps its confidence head across the EXL3
  loader's one-tensor-at-a-time ``load_weights`` calls;
- the logits, the DSpark Markov bias and the drafts' logits are FP32, as the
  reference computes them: the plugin defaults ``head_dtype`` to float32
  (``vllm_sm80.plugin.HF_CONFIG_DEFAULTS``), the EXL3 head stores its FP32
  result in that dtype and both models' logits processors serve it
  (``Exl3HeadLogitsProcessor``);
- with ``VLLM_SM80_SHARD_ARGMAX`` the target's ``compute_logits`` returns,
  inside a greedy-only sampling step of the fork runner, rows that hold only
  the vocabulary-parallel argmax instead of the all-gathered logits
  (``vllm_sm80/worker/target_argmax.py``: ``ShardArgmaxLogits``).

The attention layers are the platform's (``_select_dsv4_attn_cls``); the
layer topology this supports is TP with whole-expert EP and no sequence
parallelism, mHC overlap or fused all-reduce (none of which sm_80 enables).
"""

import sys
from itertools import islice

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors
from vllm.models.deepseek_v41.nvidia import dspark as upstream_dspark
from vllm.models.deepseek_v41.nvidia import model as upstream_model
from vllm.models.deepseek_v41.nvidia import vl_model as upstream_vl
from vllm_sm80.models.deepseek_v41.ops import sm80_mhc
from vllm_sm80.models.deepseek_v41.ops import sm80_mhc_side
from vllm_sm80 import capture
from vllm_sm80.models.deepseek_v41.ops.sm80_mhc import mhc_post
from vllm_sm80.models.deepseek_v41 import sm80_split_reduce
from vllm_sm80.models.deepseek_v41.sm80_attention import DeepseekV41Sm80Attention
from vllm_sm80.models.deepseek_v41.sm80_moe import adopt_moe, adopt_row_mask
from vllm_sm80.kernels.exl3.quant import Exl3HeadLogitsProcessor
from vllm_sm80.worker import target_argmax

logger = init_logger(__name__)


def mhc_ops(config):
    """The module whose delayed mHC ops (``mhc_pre_delayed``,
    ``mhc_fused_post_pre_delayed``, ``mhc_post``) the decoder layers call:
    ``ops/sm80_mhc_fused.py`` with ``VLLM_DEEPSEEK_V41_FUSED_MHC``, else the
    reference's torch formulas ``ops/sm80_mhc.py``. The layers look each op
    up on the module at every call. With ``VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2``
    the finish v2's gate is decided here, once: open, its kernels are registered
    for the pre-capture warmup; closed, the switch is cleared and the line
    says why."""
    if not envs.VLLM_DEEPSEEK_V41_FUSED_MHC:
        return sm80_mhc
    from vllm_sm80.models.deepseek_v41.ops import sm80_mhc_fused

    reason = sm80_mhc_fused.supports(config.hc_mult, config.hidden_size)
    if reason is not None:
        raise ValueError(f"VLLM_DEEPSEEK_V41_FUSED_MHC: {reason}")
    logger.info_once(
        "DeepSeek-V4.1 sm_80: the decoder layers' delayed mHC runs through the "
        "sm_80 mHC kernel A (VLLM_DEEPSEEK_V41_FUSED_MHC=1), finish %s",
        "kernel (VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH=1)" if sm80_mhc_fused.FINISH_KERNEL
        else "in torch",
        scope="global",
    )
    if sm80_mhc_fused.FINISH_V2:
        why = sm80_mhc_fused.finish_v2_unavailable(
            config.hc_mult, config.hidden_size, config.hc_sinkhorn_iters
        )
        if why is None:
            from vllm_sm80.models.deepseek_v41.ops.sm80_mhc_finish_v2 import (
                FINISH_V2_WARMUP,
            )

            FINISH_V2_WARMUP.register_warmup()
            logger.info_once(
                "DeepSeek-V4.1 sm_80: delayed mHC finish v2 live "
                "(VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2=1): kernel A with its "
                "staging reuse, then _delayed_finish_v2_kernel, for 1..2048 rows",
                scope="global",
            )
        else:
            sm80_mhc_fused.FINISH_V2 = False
            logger.info_once(
                "DeepSeek-V4.1 sm_80: VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2 is set "
                "but its gate is closed (%s); the finish v2 does not run",
                why,
                scope="global",
            )
    return sm80_mhc_fused


class DeepseekV4DecoderLayer(upstream_model.DeepseekV4DecoderLayer):
    """Decoder layer whose mHC steps run the module :func:`mhc_ops` picks
    (``self._mhc_ops``).

    ``forward`` is the upstream one for the sm_80 topology: the first layer
    takes the repeated embedding (its coefficients from the whole stream),
    an Engram layer injects into the previous layer's post, every other
    boundary is the previous sublayer's post fused with the next delayed pre.
    With ``_split_reduce`` (VLLM_SM80_PREFILL_REDUCE_OVERLAP) an eager
    step of enough rows runs everything after the attention in two row slices
    (``sm80_split_reduce.py``). With ``_mhc_side``
    (VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM) the forward runs inside
    ``sm80_mhc_side.LAYER``: the mHC finish's coefficient CTAs go beside the
    sublayers' all-reduces (``ops/sm80_mhc_side.py``).
    """

    _split_reduce: bool = False
    # sm80_mhc_side.LAYER, or None
    _mhc_side = None

    @classmethod
    def adopt(cls, layer: upstream_model.DeepseekV4DecoderLayer, config) -> None:
        assert type(layer) is upstream_model.DeepseekV4DecoderLayer, type(layer)
        if layer.use_sequence_parallel or layer.fuse_mhc_all_reduce:
            raise ValueError(
                "DeepSeek-V4.1 on sm_80 runs without sequence parallelism or "
                "the fused mHC all-reduce"
            )
        if layer.mhc_stream is not None:
            raise ValueError("DeepSeek-V4.1 on sm_80 has no mHC overlap stream")
        layer.__class__ = cls
        adopt_moe(layer.ffn, config)
        layer._mhc_ops = mhc_ops(config)
        if capture.active:
            layer._mhc_ops = _CapturedMhc(layer._mhc_ops, layer)
        if sm80_mhc_side.ACTIVE:
            layer._mhc_side = sm80_mhc_side.layer_scope(layer._mhc_ops)

    def _mixes(self, attn: bool) -> tuple:
        if attn:
            fn, scale, base = self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        else:
            fn, scale, base = self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        return (
            fn,
            scale,
            base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
        )

    def forward(self, *args, **kwargs):
        """:meth:`_forward_layer`, inside ``_mhc_side`` when it is set."""
        if self._mhc_side is None:
            return self._forward_layer(*args, **kwargs)
        with self._mhc_side:
            return self._forward_layer(*args, **kwargs)

    def _forward_layer(
        self,
        x,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        *,
        capture_previous_aux: bool = False,
        mega_gate_metadata=None,
    ):
        previous_aux = None
        ops = self._mhc_ops
        attn_norm = {
            "norm_weight": self.attn_norm.weight,
            "norm_eps": self.attn_norm.variance_epsilon,
        }
        if residual is None:
            # Model entry: the embedding repeated hc_mult times; a None
            # pre-mix is the identity one (stream zero). A pipeline stage
            # entry receives the hc stream, into which an Engram layer
            # injects before this block's coefficients are computed.
            if x.dim() == 2:
                residual = x.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
            else:
                residual = x
                if self.engram is not None and engram_hashes is not None:
                    residual = self.engram(
                        residual,
                        engram_hashes[:, self.engram.layer_hash_index],
                        engram_mask,
                    )
            post_mix, res_mix, x, attn_pre = ops.mhc_pre_delayed(
                residual, *self._mixes(True), pre_mix=pre_mix, **attn_norm
            )
        elif self.engram is not None and engram_hashes is not None:
            # Engram injects into the previous sublayer's post, before this
            # block's coefficients are computed from the stream.
            previous_post = ops.mhc_post(x, residual, post_mix, res_mix)
            if capture_previous_aux:
                previous_aux = previous_post.mean(dim=1)
            residual = self.engram(
                previous_post,
                engram_hashes[:, self.engram.layer_hash_index],
                engram_mask,
            )
            post_mix, res_mix, x, attn_pre = ops.mhc_pre_delayed(
                residual, *self._mixes(True), pre_mix=pre_mix, **attn_norm
            )
        else:
            residual, post_mix, res_mix, x, attn_pre, aux = (
                ops.mhc_fused_post_pre_delayed(
                    x,
                    residual,
                    post_mix,
                    res_mix,
                    *self._mixes(True),
                    pre_mix=pre_mix,
                    capture_aux=capture_previous_aux,
                    **attn_norm,
                )
            )
            if capture_previous_aux:
                previous_aux = aux

        cut = (
            sm80_split_reduce.split_point(x, mega_gate_metadata)
            if self._split_reduce
            else None
        )
        if cut is not None:
            x, residual, post_mix, res_mix, ffn_pre = sm80_split_reduce.post_attention(
                self, positions, x, cut, residual, post_mix, res_mix, attn_pre, input_ids
            )
            return x, residual, post_mix, res_mix, ffn_pre, previous_aux

        x = self.attn(positions, x, None)

        # The FFN collapses with the pre-mix this layer's attention produced.
        residual, post_mix, res_mix, x, ffn_pre, _ = ops.mhc_fused_post_pre_delayed(
            x,
            residual,
            post_mix,
            res_mix,
            *self._mixes(False),
            pre_mix=attn_pre,
            norm_weight=self.ffn_norm.weight,
            norm_eps=self.ffn_norm.variance_epsilon,
        )
        x = self.ffn(x, input_ids, mega_gate_metadata)
        return x, residual, post_mix, res_mix, ffn_pre, previous_aux

    def write_kv(
        self,
        x,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> None:
        """Upstream ``write_kv`` with the sm_80 mHC."""
        assert self.engram is None
        if residual is None:
            # 8-card fork: the first layer of a pipeline stage. ``x`` is the
            # incoming hc stream and there is no previous post to fuse: the
            # same delayed pre as ``_forward_layer``'s stage entry.
            assert x.dim() == 3
            _, _, x, _ = self._mhc_ops.mhc_pre_delayed(
                x,
                *self._mixes(True),
                pre_mix=pre_mix,
                norm_weight=self.attn_norm.weight,
                norm_eps=self.attn_norm.variance_epsilon,
            )
            self.attn.forward_kv(positions, x)
            return
        *_, x, _, _ = self._mhc_ops.mhc_fused_post_pre_delayed(
            x,
            residual,
            post_mix,
            res_mix,
            *self._mixes(True),
            pre_mix=pre_mix,
            norm_weight=self.attn_norm.weight,
            norm_eps=self.attn_norm.variance_epsilon,
        )
        self.attn.forward_kv(positions, x)


class _CapturedMhc:
    """The layer's mHC ops with ``mhc_fused_post_pre_delayed`` recorded by
    the kernel call capture (vllm_sm80/capture.py, family ``mhc``, point
    ``mhc_delayed``): the call's arguments by parameter name and its outputs
    (out_residual, out_post, out_comb, out_layer_input, out_pre). The prefix
    is the layer's, then ``hc_attn`` (the call before attention) or
    ``hc_ffn`` (before the FFN)."""

    def __init__(self, ops, layer):
        self._ops = ops
        self._layer = layer
        self._base = layer.attn.prefix.removesuffix(".attn")

    def __getattr__(self, name):
        return getattr(self._ops, name)

    def mhc_fused_post_pre_delayed(
        self, x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
        pre_mix=None, norm_weight=None, norm_eps=1e-6, capture_aux=False,
    ):
        which = "hc_attn" if fn is self._layer.hc_attn_fn else "hc_ffn"
        record = capture.begin(
            "mhc", "mhc_delayed", f"{self._base}.{which}", x.shape[0]
        )
        if record is not None:
            record.put(
                x=x, residual=residual, post_layer_mix=post_layer_mix,
                comb_res_mix=comb_res_mix, fn=fn, hc_scale=hc_scale,
                hc_base=hc_base, rms_eps=float(rms_eps),
                hc_pre_eps=float(hc_pre_eps),
                hc_sinkhorn_eps=float(hc_sinkhorn_eps),
                hc_post_mult_value=float(hc_post_mult_value),
                sinkhorn_repeat=int(sinkhorn_repeat), pre_mix=pre_mix,
                norm_weight=norm_weight, norm_eps=float(norm_eps),
            )
        out = self._ops.mhc_fused_post_pre_delayed(
            x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
            rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
            sinkhorn_repeat, pre_mix=pre_mix, norm_weight=norm_weight,
            norm_eps=norm_eps, capture_aux=capture_aux,
        )
        if record is not None:
            streams, post, comb, layer_input, pre, _ = out
            record.put(
                out_residual=streams, out_post=post, out_comb=comb,
                out_layer_input=layer_input, out_pre=pre,
            ).done()
        return out


def _adopt_layers(layers, config) -> None:
    for layer in layers:
        if not isinstance(layer, PPMissingLayer):
            DeepseekV4DecoderLayer.adopt(layer, config)


# ---------------------------------------------------------------------------
# 8-card fork: pipeline stages inside a KV-sharing group
# ---------------------------------------------------------------------------
#
# Only the kv-source layers (2, 8, 14, 20) own a compressed KV cache and index
# keys; every later compressed layer of the group reads them, and the index
# sources after the candidate source (24, 28, 32, 36) also read its candidate
# blocks. Upstream refuses a stage that starts inside a group. Here a stage
# that does gets a replica of the source layer's attention (same module name,
# so the scheduler hands it the same blocks as the original), and the stage
# before it sends, next to the hc streams, the source layer's attention input
# (one hidden-size row per token) and the candidate blocks. The replica runs
# ``forward_kv`` on that input at the start of the stage -- the KV the source
# layer wrote, bit for bit -- so the group's layers find their caches local.
# A stage that starts between two index sources also receives the top-k rows
# its first layers reuse (the previous stage's top-k buffer as it stands
# after its last layer).

_KV_X_KEY = "kv_source_x_"
_CAND_KEY = "kv_candidate_blocks"
_TOPK_KEY = "kv_topk_indices"


def _kv_source_of(config, layer: int) -> int | None:
    """The kv-source layer whose caches compressed layer ``layer`` reads."""
    ratios = getattr(config, "compress_ratios", None) or ()
    if layer >= config.num_hidden_layers or layer >= len(ratios) or not int(ratios[layer]):
        return None
    return max(s for s in config.kv_source_layer_ids if s <= layer)


class PipelineKVPlan:
    """What one pipeline stage receives and sends so that a KV-sharing group
    may span stages (see the comment above)."""

    def __init__(self, config, rank: int, size: int):
        from vllm.distributed.utils import get_pp_indices

        self.config = config
        n = config.num_hidden_layers
        bounds = [get_pp_indices(n, r, size) for r in range(size)]
        self.start, self.end = bounds[rank]
        nxt = bounds[rank + 1][0] if rank + 1 < size else None
        self.index_sources = tuple(getattr(config, "index_source_layer_ids", None) or ())
        self.candidate_source = getattr(config, "candidate_source_layer_id", -1)
        self.candidate_blocks = getattr(config, "candidate_topk_blocks", 0)
        # Sources below a boundary read at or after it: received here (used
        # by this stage or relayed), sent to the next stage.
        self.recv_sources = self._remote_sources(self.start)
        self.send_sources = self._remote_sources(nxt) if nxt is not None else ()
        self.recv_candidates = self._remote_candidates(self.start)
        self.send_candidates = nxt is not None and self._remote_candidates(nxt)
        own = range(self.start, self.end)
        self.replicas = tuple(
            s for s in self.recv_sources if any(_kv_source_of(config, i) == s for i in own)
        )
        self.uses_candidates = self.recv_candidates and any(
            i in self.index_sources and i > self.candidate_source for i in own
        )
        # The top-k buffer holds the rows of the latest index source: a stage
        # whose first compressed layers reuse an index source before it
        # receives the buffer, and the stage before it sends its own.
        self.recv_topk = self._remote_topk(bounds[rank])
        self.send_topk = nxt is not None and self._remote_topk(bounds[rank + 1])

    def _remote_topk(self, bound: tuple[int, int]) -> bool:
        start, end = bound
        for i in range(start, end):
            if _kv_source_of(self.config, i) is None:
                continue
            return max(s for s in self.index_sources if s <= i) < start
        return False

    def _remote_sources(self, start: int) -> tuple[int, ...]:
        n = self.config.num_hidden_layers
        return tuple(
            sorted(
                {
                    s
                    for i in range(start, n)
                    if (s := _kv_source_of(self.config, i)) is not None and s < start
                }
            )
        )

    def _remote_candidates(self, start: int) -> bool:
        src = self.candidate_source
        if src < 0 or self.candidate_blocks <= 0 or src >= start:
            return False
        return any(
            s > src and start <= s < self.config.num_hidden_layers
            for s in self.index_sources
        )

    @property
    def active(self) -> bool:
        return bool(
            self.recv_sources
            or self.send_sources
            or self.recv_candidates
            or self.send_candidates
            or self.recv_topk
            or self.send_topk
        )


class KVSourceReplica(torch.nn.Module):
    """A kv-source layer's attention on a later pipeline stage: it holds the
    layer's attention weights and caches under the layer's own names and
    writes them with ``forward_kv`` from the forwarded attention input."""

    def __init__(
        self,
        vllm_config,
        prefix: str,
        topk_indices_buffer,
        aux_stream_list,
        candidate_block_buffer,
    ) -> None:
        super().__init__()
        self.attn = upstream_model._select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
            candidate_block_buffer=candidate_block_buffer,
        )
        self.attn.shard_fused_wqa_wkv = upstream_model._shard_fused_wqa_wkv(vllm_config)


_upstream_make_layers = upstream_model.make_layers


def _make_layers_with_kv_replicas(num_hidden_layers, layer_fn, prefix):
    """``make_layers`` for the upstream backbone: under pipeline parallelism
    the plan is made and the replicas are built first, so the stage's group
    layers find their sources registered when they are constructed."""
    caller = sys._getframe(1).f_locals
    owner = caller.get("self")
    if (
        not isinstance(owner, upstream_model.DeepseekV4Model)
        or get_pp_group().world_size == 1
    ):
        return _upstream_make_layers(num_hidden_layers, layer_fn, prefix)
    pp = get_pp_group()
    plan = PipelineKVPlan(owner.config, pp.rank_in_group, pp.world_size)
    owner._pp_kv_plan = plan if plan.active else None
    replicas = {
        source: KVSourceReplica(
            owner.vllm_config,
            f"{prefix}.{source}",
            owner.topk_indices_buffer,
            caller.get("aux_stream_list"),
            owner.candidate_block_buffer,
        )
        for source in plan.replicas
    }
    start, end, layers = _upstream_make_layers(num_hidden_layers, layer_fn, prefix)
    for source, replica in replicas.items():
        layers[source] = replica
    if plan.active:
        logger.info(
            "Pipeline stage %d (layers %d-%d): kv-source replicas %s, receives %s%s%s, "
            "sends %s%s%s",
            pp.rank_in_group,
            start,
            end - 1,
            list(plan.replicas),
            [f"{_KV_X_KEY}{s}" for s in plan.recv_sources],
            " + candidates" if plan.recv_candidates else "",
            " + top-k" if plan.recv_topk else "",
            [f"{_KV_X_KEY}{s}" for s in plan.send_sources],
            " + candidates" if plan.send_candidates else "",
            " + top-k" if plan.send_topk else "",
        )
    return start, end, layers


upstream_model.make_layers = _make_layers_with_kv_replicas


def _stash_attention_input(attn, buffer: torch.Tensor) -> None:
    """Copy every attention input of ``attn`` into ``buffer`` (its rows)."""
    project = attn._sm80_projections

    def stashing_projections(hidden_states):
        buffer[: hidden_states.shape[0]].copy_(hidden_states)
        return project(hidden_states)

    attn._sm80_projections = stashing_projections


class DeepseekV4Model(upstream_model.DeepseekV4Model):
    """Backbone whose final post runs ``ops/sm80_mhc.py``; the last collapse
    stays ``hc_collapse_triton`` (the reference ``hc_pre`` order: FP32
    products summed per stream, one BF16 rounding)."""

    # The DSpark target layers are on the last stage, so under pipeline
    # parallelism there is nothing to relay (checked in forward).
    supports_aux_hidden_states_over_pp = True
    _pp_kv_plan: PipelineKVPlan | None = None

    @classmethod
    def adopt(cls, model: upstream_model.DeepseekV4Model) -> None:
        assert type(model) is upstream_model.DeepseekV4Model, type(model)
        if model.use_sequence_parallel or model.fuse_mhc_all_reduce:
            raise ValueError(
                "DeepSeek-V4.1 on sm_80 runs without sequence parallelism or "
                "the fused mHC all-reduce"
            )
        model.__class__ = cls
        model._adopt_pipeline_kv()
        _adopt_layers(islice(model.layers, model.start_layer, model.end_layer), model.config)
        adopt_row_mask(islice(model.layers, model.start_layer, model.end_layer))
        if envs.VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER:
            from .sm80_engram_prefetch import adopt_early_engram

            adopt_early_engram(model)
        if envs.VLLM_DEEPSEEK_V41_ENGRAM_WKV_REPLICATED_PREFILL:
            from .sm80_engram_wkv import adopt_replicated_wkv

            adopt_replicated_wkv(model)
        if envs.VLLM_SM80_PREFILL_REDUCE_OVERLAP:
            sm80_split_reduce.adopt_split_reduce(
                islice(model.layers, model.start_layer, model.end_layer)
            )
        if envs.VLLM_SM80_ALLREDUCE:
            _init_ce_ring(model)
        replay = model.decoder_replay_layers
        if replay is not None and model.decoder_replay_start == model.start_layer:
            # 8-card fork: a pipeline stage that starts at the last KV source
            # (tp4pp2: 20 + 20). No layer runs before the replay there, so the
            # replay takes the stage's incoming hc streams and pre-mix as they
            # are (_run_layers below, write_kv's stage-entry branch).
            logger.info_once(
                "Decoder SWA bounded replay starts at this pipeline stage's first "
                "layer %d: it takes the incoming hc streams",
                model.start_layer,
            )
        if replay is not None and not getattr(replay, "_dsv41_loop_preserve_write_kv", False):
            # Upstream bound the replay's KV write to the layer before its
            # adoption: that write_kv runs the TileLang mHC.
            replay.write_batch_kv = model.layers[model.decoder_replay_start].write_kv

    def _run_layers(
        self,
        layer_ids,
        hidden_states,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
        aux_hidden_by_layer,
        engram_hashes=None,
        engram_mask=None,
    ):
        if len(layer_ids) == 0:
            # 8-card fork: a pipeline stage whose first layer is the decoder
            # replay's first (upstream asserts a layer ran): the stage's
            # incoming hc streams and pre-mix go to the replay untouched.
            return hidden_states, residual, post_mix, res_mix, pre_mix
        return super()._run_layers(
            layer_ids,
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

    def _adopt_pipeline_kv(self) -> None:
        """Stash buffers for the kv-source inputs this stage sends on."""
        plan = self._pp_kv_plan
        self._pp_kv_stash: dict[int, torch.Tensor] = {}
        if plan is None:
            return
        rows = self.vllm_config.scheduler_config.max_num_batched_tokens
        device = self.topk_indices_buffer.device
        dtype = self.vllm_config.model_config.dtype
        for source in plan.send_sources:
            if self.start_layer <= source < self.end_layer:
                stash = torch.empty(rows, self.config.hidden_size, dtype=dtype, device=device)
                self._pp_kv_stash[source] = stash
                _stash_attention_input(self.layers[source].attn, stash)

    def add_pipeline_kv_slots(self, tensors, batch_size: int, dtype, device) -> None:
        """The receive slots of this stage's plan in ``tensors``."""
        plan = self._pp_kv_plan
        if plan is None:
            return
        for source in plan.recv_sources:
            tensors[f"{_KV_X_KEY}{source}"] = torch.zeros(
                (batch_size, self.config.hidden_size), dtype=dtype, device=device
            )
        if plan.recv_candidates:
            tensors[_CAND_KEY] = torch.zeros(
                (batch_size, plan.candidate_blocks), dtype=torch.int32, device=device
            )
        if plan.recv_topk:
            tensors[_TOPK_KEY] = torch.zeros(
                (batch_size, self.topk_indices_buffer.shape[1]),
                dtype=self.topk_indices_buffer.dtype,
                device=device,
            )

    def forward(
        self,
        input_ids,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds=None,
        lookback_token_ids=None,
        decode_step=None,
    ):
        plan = self._pp_kv_plan
        if plan is None:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids=lookback_token_ids,
                decode_step=decode_step,
            )
        if self._aux_slot_base_cached:
            raise NotImplementedError(
                "DSpark target layers before the last pipeline stage are not relayed"
            )
        if intermediate_tensors is not None:
            # The group caches first: the replica writes what the source wrote.
            for source in plan.replicas:
                self.layers[source].attn.forward_kv(
                    positions, intermediate_tensors[f"{_KV_X_KEY}{source}"]
                )
            if plan.uses_candidates:
                blocks = intermediate_tensors[_CAND_KEY]
                self.candidate_block_buffer[: blocks.shape[0]].copy_(blocks)
            if plan.recv_topk:
                topk = intermediate_tensors[_TOPK_KEY]
                self.topk_indices_buffer[: topk.shape[0]].copy_(topk)
        out = super().forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            decode_step=decode_step,
        )
        if not isinstance(out, IntermediateTensors) or not (
            plan.send_sources or plan.send_candidates or plan.send_topk
        ):
            return out
        n = positions.shape[0]
        extra = {}
        for source in plan.send_sources:
            stash = self._pp_kv_stash.get(source)
            key = f"{_KV_X_KEY}{source}"
            extra[key] = stash[:n] if stash is not None else intermediate_tensors[key]
        if plan.send_candidates:
            if self.start_layer <= plan.candidate_source < self.end_layer:
                extra[_CAND_KEY] = self.candidate_block_buffer[:n]
            else:
                extra[_CAND_KEY] = intermediate_tensors[_CAND_KEY]
        if plan.send_topk:
            extra[_TOPK_KEY] = self.topk_indices_buffer[:n]
        return IntermediateTensors(out.tensors | extra)

    def _collapse(
        self,
        hidden_states,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        aux_hidden_by_layer: dict[int, torch.Tensor],
        full_num_tokens: int,
    ) -> torch.Tensor:
        assert isinstance(hidden_states, torch.Tensor)
        hidden_states = mhc_post(hidden_states, residual, post_mix, res_mix)
        if self.end_layer in self.aux_hidden_state_layers:
            aux_hidden_by_layer[self.end_layer] = hidden_states.mean(dim=1)
        return hidden_states


def _init_ce_ring(model) -> None:
    """VLLM_SM80_ALLREDUCE: build the TP group's copy-engine ring
    (collective), the transport of the layer-owned sums the host-staged and
    custom all-reduce do not take, sized for the largest FP32 ``wo_b`` sum of
    a step: ``max_num_batched_tokens`` rows of the hidden size in FP32."""
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_sm80.distributed.ce_ring_all_reduce import init_ce_ring

    group = get_tp_group()
    if group.world_size < 2:
        return
    rows = model.vllm_config.scheduler_config.max_num_batched_tokens
    ring = init_ce_ring(group, rows * model.config.hidden_size * 4)
    logger.info_once(
        "DeepSeek-V4.1 sm_80: prefill-sized TP all-reduces run on the copy-engine "
        "ring (VLLM_SM80_ALLREDUCE=1): messages up to %d bytes, "
        "%.1f MiB of device memory per rank",
        ring.capacity_bytes,
        ring.device_bytes / 2**20,
        scope="global",
    )


class DeepseekV41ForCausalLM(
    target_argmax.ShardArgmaxLogits, upstream_vl.DeepseekV41ForCausalLM
):
    """The DeepSeek-V4.1 vision wrapper with the sm_80 text model.

    The vision tower and aligner stay upstream's (BF16, replicated: EXL3 runs
    them data-parallel, ``--mm-encoder-tp-mode data``); their encoder
    attention is the platform's ViT backend (FLASH_ATTN on sm_80)."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        backbone = self.language_model.model
        DeepseekV4Model.adopt(backbone)
        # Upstream builds the head unquantized (the base checkpoint's is
        # BF16); the EXL3 checkpoint's head is packed, so it is built with
        # the model's quantization config. Under pipeline parallelism only the
        # last stage has one (8-card fork).
        config = self.language_model.config
        pp = get_pp_group()
        if pp.is_last_rank:
            from vllm_sm80.kernels.exl3.quant import Exl3Config as _Exl3Config
            self.language_model.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=(
                    vllm_config.quant_config
                    if isinstance(vllm_config.quant_config, _Exl3Config)
                    else None
                ),
                prefix=f"{maybe_prefix(prefix, 'language_model')}.lm_head",
            )
        # The DSpark drafter on the last stage aliases the target's input
        # embedding (load_dspark_model), which upstream builds on the first
        # stage only (8-card fork).
        if not pp.is_first_rank and spec_decode_needs_target_embed(vllm_config):
            backbone.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{maybe_prefix(maybe_prefix(prefix, 'language_model'), 'model')}"
                ".embed_tokens",
            )
        if backbone._pp_kv_plan is not None:
            # The receive buffers also hold the forwarded kv-source inputs.
            make_empty = self.make_empty_intermediate_tensors

            def make_empty_with_kv(batch_size, dtype, device):
                tensors = make_empty(batch_size, dtype, device)
                backbone.add_pipeline_kv_slots(tensors, batch_size, dtype, device)
                return tensors

            self.make_empty_intermediate_tensors = make_empty_with_kv
            self.language_model.make_empty_intermediate_tensors = make_empty_with_kv
        Exl3HeadLogitsProcessor.adopt(self.language_model.logits_processor)


class DSparkDeepseekV4Model(upstream_dspark.DSparkDeepseekV4Model):
    """DSpark stages whose mHC runs ``ops/sm80_mhc.py`` and whose sm_80 draft
    layers write their context window rows themselves."""

    @classmethod
    def adopt(cls, model: upstream_dspark.DSparkDeepseekV4Model) -> None:
        assert type(model) is upstream_dspark.DSparkDeepseekV4Model, type(model)
        if model.use_sequence_parallel or model.use_native_mega_moe:
            raise ValueError(
                "DeepSeek-V4.1 DSpark on sm_80 runs without sequence "
                "parallelism or MegaMoE"
            )
        model.__class__ = cls
        _adopt_layers(model.layers, model.config)
        # Aliased from the target by the DSpark loader (load_dspark_model).
        model.embed_tokens = PPMissingLayer()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)
        residual = post_mix = res_mix = pre_mix = None
        for layer in self.layers:
            hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        hidden_states = mhc_post(hidden_states, residual, post_mix, res_mix)
        # The pre-norm head hidden: the last FFN pre-mix collapse
        # (compute_logits applies the norm).
        assert pre_mix is not None
        return hc_collapse_triton(hidden_states, pre_mix)

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        """sm_80 draft layers store their context KV through
        :meth:`DeepseekV41Sm80Attention.sm80_store_context_kv` (the target's
        rounding); other layers take upstream's insertion."""
        layers = list(self.layers)
        if not layers or not isinstance(layers[0].attn, DeepseekV41Sm80Attention):
            return super().precompute_and_store_context_kv(
                main_x, context_positions, context_slot_mappings
            )
        for i, layer in enumerate(layers):
            slot_mapping = (
                None if context_slot_mappings is None else context_slot_mappings[i]
            )
            layer.attn.sm80_store_context_kv(main_x, context_positions, slot_mapping)
        return None


class DSparkDeepseekV4ForCausalLM(upstream_dspark.DSparkDeepseekV4ForCausalLM):
    """The DeepSeek-V4.1 DSpark drafter with the sm_80 stages."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        DSparkDeepseekV4Model.adopt(self.model)
        # Aliased from the target by the DSpark loader (load_dspark_model).
        self.lm_head = PPMissingLayer()
        # Base logits through the target's EXL3 head; the Markov bias through
        # the upstream unquantized-head path, in the head dtype too.
        Exl3HeadLogitsProcessor.adopt(self.logits_processor)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocabulary shard of ``compute_logits`` (no all-gather,
        padding columns kept), for the per-rank greedy argmax
        (``vllm_sm80/spec_decode/shard_argmax.py``)."""
        return self.logits_processor(
            self.lm_head, self.model.norm(hidden_states), skip_gather=True
        )

    def load_weights(self, weights) -> set[str]:
        """Upstream ``load_weights``, without dropping the confidence head
        when one call does not carry it: the EXL3 loader passes one tensor
        per call and refuses a checkpoint whose head parameters stay unloaded.
        """
        confidence_head = self.model.confidence_head
        loaded = super().load_weights(weights)
        self.model.confidence_head = confidence_head
        return loaded
