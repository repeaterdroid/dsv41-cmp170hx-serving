"""CUDA-graph-safe runtime vLLM plugin hook applying Stage-4 DSpark distilled overlays (`DSV41_DSPARK_DIR`)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

logger = logging.getLogger("dsv41_loop")
_DSPARK_HOOKED = False


def register_dspark_runtime_hook(bundle_dir: str | Path | None = None) -> None:
    """Patch vLLM's `DSparkDeepseekV4ForCausalLM` to apply distilled DSpark weights/FiLM safely under CUDA Graphs."""
    global _DSPARK_HOOKED
    if _DSPARK_HOOKED:
        return
    bdir = str(bundle_dir or os.environ.get("DSV41_DSPARK_DIR", "")).strip()
    if not bdir:
        return
    p = Path(bdir)
    if not (p / "dspark_adapter.safetensors").is_file():
        raise FileNotFoundError(f"Missing dspark_adapter.safetensors in {p}")

    meta = json.loads((p / "dspark_config.json").read_text())
    tensors = load_safetensors(str(p / "dspark_adapter.safetensors"))
    target_depth = float(os.environ.get("DSV41_LOOP_DEPTH", "3"))
    cd_omega = float(os.environ.get("DSV41_LOOP_CD_OMEGA", "0.0"))

    import vllm.models.deepseek_v41.nvidia.dspark as dspark_mod  # type: ignore

    _DSPARK_HOOKED = True
    orig_load = dspark_mod.DSparkDeepseekV4ForCausalLM.load_weights
    orig_combine = dspark_mod.DSparkDeepseekV4Model.combine_hidden_states

    def _precompute_film(dist: dict[str, torch.Tensor], depth_val: float, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        df = torch.tensor(
            [[depth_val / 4.0, (depth_val - 1.0) / 3.0, cd_omega, depth_val * cd_omega]],
            dtype=torch.float32,
            device=dev,
        )
        h = F.silu(F.linear(df, dist["depth_cond.proj.0.weight"].float(), dist["depth_cond.proj.0.bias"].float()))
        h = F.silu(F.linear(h, dist["depth_cond.proj.2.weight"].float(), dist["depth_cond.proj.2.bias"].float()))
        gb = F.linear(h, dist["depth_cond.main_film.weight"].float(), dist["depth_cond.main_film.bias"].float())
        g, b = gb.chunk(2, dim=-1)
        return (1.0 + g).contiguous(), b.contiguous()

    def patched_load_weights(self: Any, weights: Any) -> set[str]:
        loaded = orig_load(self, weights)
        dev = self.model.main_norm.weight.device
        with torch.no_grad():
            self.model.main_norm.weight.copy_(tensors["main_norm"].to(dev, self.model.main_norm.weight.dtype))
            self.model.norm.weight.copy_(tensors["final_norm"].to(dev, self.model.norm.weight.dtype))
            self.model.markov_head.markov_w1.weight.copy_(
                tensors["markov_head.embed.weight"].to(dev, self.model.markov_head.markov_w1.weight.dtype)
            )
            self.model.markov_head.markov_w2.weight.copy_(
                tensors["markov_head.head.weight"].to(dev, self.model.markov_head.markov_w2.weight.dtype)
            )
            if self.model.confidence_head is not None and "confidence_head.proj.weight" in tensors:
                self.model.confidence_head.proj.weight.copy_(
                    tensors["confidence_head.proj.weight"].to(dev, self.model.confidence_head.proj.weight.dtype)
                )
            dist = {k: v.to(dev) for k, v in tensors.items()}
            self.model._dspark_distill_meta = meta
            self.model._dspark_distill_tensors = dist
            if "depth_cond.main_film.weight" in dist:
                self.model._dspark_film_static = _precompute_film(dist, target_depth, dev)
        logger.info("dsv41_loop loaded Stage-4 DSpark overlay from %s (target_depth=%.1f)", p, target_depth)
        return loaded

    def patched_combine(self: Any, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        out = orig_combine(self, aux_hidden_states)
        film = getattr(self, "_dspark_film_static", None)
        if film is not None:
            scale_1pg, bias_b = film
            out = (out.float() * scale_1pg + bias_b).to(out.dtype)
        dist = getattr(self, "_dspark_distill_tensors", None)
        delta_h = getattr(self, "_last_loop_delta_h", None)
        if (
            dist is not None
            and delta_h is not None
            and "loop_delta_proj.down.weight" in dist
            and "loop_delta_proj.up_main.weight" in dist
        ):
            dh = delta_h.float()
            dh = dh * torch.rsqrt(dh.square().mean(dim=-1, keepdim=True) + 1e-6)
            proj = F.silu(F.linear(dh, dist["loop_delta_proj.down.weight"].float()))
            out = (out.float() + F.linear(proj, dist["loop_delta_proj.up_main.weight"].float())).to(out.dtype)
        return out

    dspark_mod.DSparkDeepseekV4ForCausalLM.load_weights = patched_load_weights
    dspark_mod.DSparkDeepseekV4Model.combine_hidden_states = patched_combine
