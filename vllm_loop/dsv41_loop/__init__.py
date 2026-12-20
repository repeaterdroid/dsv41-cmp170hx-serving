"""DeepSeek-V4.1 recurrent-depth loop & LoopCD-Hidden plugin for vLLM."""

from .openai_control import (
    normalize_openai_loop_request,
    parse_loop_depth_spec,
    virtual_model_aliases,
)
from .math_ops import (
    ENTRY_EPS,
    LayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    entry_apply,
    grouped_wo_a_lora_delta,
    load_loop_bundle,
    loop_cd,
    lora_delta,
)

__all__ = [
    "ENTRY_EPS",
    "LayerLoRA",
    "LoopAdapterBundle",
    "WorkspaceEntryWeights",
    "entry_apply",
    "grouped_wo_a_lora_delta",
    "load_loop_bundle",
    "loop_cd",
    "lora_delta",
    "normalize_openai_loop_request",
    "parse_loop_depth_spec",
    "virtual_model_aliases",
]
