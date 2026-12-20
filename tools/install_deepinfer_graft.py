#!/usr/bin/env python3
"""Install SM-count-agnostic (70–108 SM) DeepInfer-SM80 v0.2 CUDA kernel grafts into a recipe tree.

Designed to run inside the `ghcr.io/morrowmake/vllm-cmp170hx@sha256:32ae8b0e91a6...`
container with `CUDA_VISIBLE_DEVICES=""` (CPU-only, zero GPU access) where:
  - `/opt/assembly/engine/vllm` is the base engine (`--engine-src` / `ENGINE_SRC`)
  - `/opt/assembly/plugin/vllm_sm80` is the base SM80 plugin (`--plugin-src` / `PLUGIN_SRC`)
  - `/deepinfer` is the read-only `HalfVulpes/Deepinfer-SM80` clone (`--deepinfer-src` / `DEEPINFER_SRC`)
  - `/target` is the serving recipe checkout (`--target` / `RECIPE_ROOT`)

Supports heterogeneous Ampere GA100 SM counts (`70–108 SMs` across CMP 170HX 70-SM / 76-SM / 80-SM
bins and A100 108-SM GPUs via runtime `cudaDevAttrMultiProcessorCount` Stream-K / Split-K dispatch).

Grafts installed (all toggleable at runtime via `VLLM_DEEPINFER_GRAFT=1|0`; default `0` for max decode
throughput, set `--deepinfer-graft` / `VLLM_DEEPINFER_GRAFT=1` for `+4.4%` 40K cold prefill):
  1. `_dsv41_dense_mxfp8.so`: 1x-HBM stream-K / split-K / wide-split-K / ksplit_nobarrier
     dense MXFP8 decode GEMMs (`dispatch_table.py`, `dsv41_dense_mxfp8.py`, `marlin.py`,
     `emulation.py`, `marlin_utils.py`, `marlin_utils_fp8.py`).
  2. `_dsv4_moe_C.abi3.so`: native SM80 MXFP4 routed-expert decode (`dsv4_mxfp4_decode.py`,
     `NI=576` TP=4 & `NI=2304` whole-expert) + split `moe_prefill.py` + `moe_split_align.py`
     + `fast_det_align.py` + unpadded `(5120, 576)` TP=4 `Mxfp4MoEMethod` (`mxfp4.py`,
     `marlin_moe.py`), pre-warming `_scales_ok` at load time outside CUDA graph capture.
  3. `_dsv41_r2_C.abi3.so`: native C++ Split-K grouped MXFP8 `wo_a` (`woa_mxfp8_splitk`
     hooked into `vllm_sm80/models/deepseek_v41/ops/sm80_wo_a_grouped.py` for `1 <= T <= 128`,
     falling back cleanly to Morrowmake's Triton `wo_a_grouped` for `T > 128`).
  4. Launcher updates (`start.sh`, `serve.sh`, `serve-loop.sh`) mounting all 3 `.so` files
     under `/opt/assembly/native/` and exporting audited DeepInfer v0.2 defaults when
     `VLLM_DEEPINFER_GRAFT=1`.
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import sys
from pathlib import Path

ENGINE_SRC = Path(os.environ.get("ENGINE_SRC", "/opt/assembly/engine/vllm"))
PLUGIN_SRC = Path(os.environ.get("PLUGIN_SRC", "/opt/assembly/plugin/vllm_sm80"))
DEEP_VLLM = Path(os.environ.get("DEEPINFER_SRC", "/deepinfer")) / "vllm_sm80_deepinfer/vllm"
TARGET = Path(os.environ.get("RECIPE_ROOT", "/target"))
PATCH_ENGINE = TARGET / "patches/engine/vllm"
PATCH_PLUGIN = TARGET / "patches/plugin/vllm_sm80"


def sub_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] expected 1 occurrence, found {cnt} for:\n{old[:300]}")
    return text.replace(old, new, 1)


def read_base_engine(rel: str) -> str:
    return (ENGINE_SRC / rel).read_text(encoding="utf-8")


def read_base_plugin(rel: str) -> str:
    return (PLUGIN_SRC / rel).read_text(encoding="utf-8")


def write_checked_py(dst: Path, content: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")
    py_compile.compile(str(dst), doraise=True)
    print(f"  [OK] wrote & byte-compiled {dst.relative_to(TARGET)}")


def install_new_deepinfer_modules() -> None:
    print("==> 1. Installing new DeepInfer-SM80 v0.2 Python modules...")
    # 1a. dispatch_table.py (verbatim)
    write_checked_py(
        PATCH_ENGINE / "model_executor/kernels/linear/mxfp8/dispatch_table.py",
        (DEEP_VLLM / "model_executor/kernels/linear/mxfp8/dispatch_table.py").read_text(encoding="utf-8"),
    )

    # 1b. dsv41_dense_mxfp8.py (add /opt/assembly/native/_dsv41_dense_mxfp8.so + VLLM_DEEPINFER_GRAFT gate)
    dense_src = (DEEP_VLLM / "model_executor/kernels/linear/mxfp8/dsv41_dense_mxfp8.py").read_text(encoding="utf-8")
    dense_src = sub_once(
        dense_src,
        '_CANDIDATE_LIBS = (\n    os.path.join(_HERE, "..", "..", "..", "..", "_dsv41_dense_mxfp8.so"),\n    os.path.join(_HERE, "_dsv41_dense_mxfp8.so"),\n)',
        '_CANDIDATE_LIBS = (\n    "/opt/assembly/native/_dsv41_dense_mxfp8.so",\n    os.path.join(_HERE, "..", "..", "..", "..", "_dsv41_dense_mxfp8.so"),\n    os.path.join(_HERE, "_dsv41_dense_mxfp8.so"),\n)',
        "dsv41_dense_mxfp8._CANDIDATE_LIBS",
    )
    dense_src = sub_once(
        dense_src,
        'def enabled() -> bool:\n    if "VLLM_DSV41_DENSE_MXFP8_DECODE" in os.environ:',
        'def enabled() -> bool:\n    if os.environ.get("VLLM_DEEPINFER_GRAFT", "1") == "0":\n        return False\n    if "VLLM_DSV41_DENSE_MXFP8_DECODE" in os.environ:',
        "dsv41_dense_mxfp8.enabled",
    )
    dense_src = sub_once(
        dense_src,
        """@lru_cache(maxsize=8)
def _eager_scratch(stream):
    return _make_scratch_buffers(stream.device, stream)


def _alloc_scratch_on_stream(device, stream):
    with torch.cuda.stream(stream):
        if torch.cuda.is_current_stream_capturing():
            return _make_scratch_buffers(device, stream)
        return _eager_scratch(stream)""",
        """_CAPTURE_POOL_SLOTS = 6
_CAPTURE_SCRATCH_POOL: dict[int | None, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
_CAPTURE_ACTIVE_STREAMS: dict[int | None, dict[int, tuple[int, torch.cuda.Stream]]] = {}


def _ensure_capture_pool(device: torch.device, stream: torch.cuda.Stream) -> None:
    dev_idx = device.index
    if dev_idx not in _CAPTURE_SCRATCH_POOL and not torch.cuda.is_current_stream_capturing():
        _CAPTURE_SCRATCH_POOL[dev_idx] = [
            _make_scratch_buffers(device, stream) for _ in range(_CAPTURE_POOL_SLOTS)
        ]


@lru_cache(maxsize=16)
def _eager_scratch(stream):
    _ensure_capture_pool(stream.device, stream)
    return _make_scratch_buffers(stream.device, stream)


def _alloc_scratch_on_stream(device, stream):
    with torch.cuda.stream(stream):
        if torch.cuda.is_current_stream_capturing():
            dev_idx = device.index
            pool = _CAPTURE_SCRATCH_POOL.get(dev_idx)
            if pool:
                active = _CAPTURE_ACTIVE_STREAMS.setdefault(dev_idx, {})
                ptr = stream.cuda_stream
                entry = active.get(ptr)
                if entry is not None and entry[1].is_capturing():
                    return pool[entry[0]]
                for k in [k for k, (_, es) in active.items() if not es.is_capturing()]:
                    del active[k]
                used = {slot for slot, _ in active.values()}
                for slot_idx in range(len(pool)):
                    if slot_idx not in used:
                        active[ptr] = (slot_idx, stream)
                        return pool[slot_idx]
            return _make_scratch_buffers(device, stream)
        return _eager_scratch(stream)""",
        "dsv41_dense_mxfp8.persistent_capture_scratch",
    )
    write_checked_py(
        PATCH_ENGINE / "model_executor/kernels/linear/mxfp8/dsv41_dense_mxfp8.py",
        dense_src,
    )

    # 1c. dsv4_mxfp4_decode.py (add /opt/assembly/native/*.so fallbacks + prepare_moe_scales + VLLM_DEEPINFER_GRAFT gate)
    moe_dec = (DEEP_VLLM / "model_executor/layers/fused_moe/dsv4_mxfp4_decode.py").read_text(encoding="utf-8")
    moe_dec = sub_once(
        moe_dec,
        'def enabled() -> bool:\n    return os.environ.get("VLLM_DSV4_MXFP4_DECODE", "0") == "1" and model_supported()',
        'def enabled() -> bool:\n    if os.environ.get("VLLM_DEEPINFER_GRAFT", "1") == "0":\n        return False\n    return os.environ.get("VLLM_DSV4_MXFP4_DECODE", "0") == "1" and model_supported()',
        "dsv4_mxfp4_decode.enabled",
    )
    moe_dec = sub_once(
        moe_dec,
        """        path = os.environ.get("VLLM_DSV41_R2_LIB")
        if not path:
            path = os.path.join(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                ),
                "_dsv41_r2_C.abi3.so",
            )""",
        """        path = os.environ.get("VLLM_DSV41_R2_LIB")
        if not path:
            for cand in (
                "/opt/assembly/native/_dsv41_r2_C.abi3.so",
                os.path.join(
                    os.path.dirname(
                        os.path.dirname(
                            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        )
                    ),
                    "_dsv41_r2_C.abi3.so",
                ),
            ):
                if os.path.isfile(cand):
                    path = cand
                    break
            else:
                path = "/opt/assembly/native/_dsv41_r2_C.abi3.so\"""",
        "dsv4_mxfp4_decode._ops_r2_path",
    )
    moe_dec = sub_once(
        moe_dec,
        """        path = os.environ.get("VLLM_DSV4_MXFP4_DECODE_LIB")
        if not path:
            path = os.path.join(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                ),
                "_dsv4_moe_C.abi3.so",
            )""",
        """        path = os.environ.get("VLLM_DSV4_MXFP4_DECODE_LIB")
        if not path:
            for cand in (
                "/opt/assembly/native/_dsv4_moe_C.abi3.so",
                os.path.join(
                    os.path.dirname(
                        os.path.dirname(
                            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        )
                    ),
                    "_dsv4_moe_C.abi3.so",
                ),
            ):
                if os.path.isfile(cand):
                    path = cand
                    break
            else:
                path = "/opt/assembly/native/_dsv4_moe_C.abi3.so\"""",
        "dsv4_mxfp4_decode._ops_path",
    )
    moe_dec = sub_once(
        moe_dec,
        """def warmup_device(dev: torch.device) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    _sync(dev)
    _counters(dev)


@lru_cache(maxsize=16)
def _eager_zeros(dev, stream, size):
    # Allocate and consume on the same stream. The caching allocator orders
    # reuse after queued work even if the LRU retires this entry immediately.
    with torch.cuda.stream(stream):
        return torch.zeros(size, dtype=torch.int32, device=dev)


def _zeros(dev, size):
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(size, dtype=torch.int32, device=dev)
        stream = torch.cuda.current_stream(dev)
        return _eager_zeros(stream.device, stream, size)""",
        """_CAPTURE_ZEROS: dict[tuple[int | None, int], torch.Tensor] = {}


def warmup_device(dev: torch.device) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    _sync(dev)
    _counters(dev)
    for sz in (_SYNC_SIZE, 2):
        k = (dev.index, sz)
        if k not in _CAPTURE_ZEROS:
            _CAPTURE_ZEROS[k] = torch.zeros(sz, dtype=torch.int32, device=dev)


@lru_cache(maxsize=16)
def _eager_zeros(dev, stream, size):
    # Allocate and consume on the same stream. The caching allocator orders
    # reuse after queued work even if the LRU retires this entry immediately.
    with torch.cuda.stream(stream):
        for sz in (_SYNC_SIZE, 2, size):
            k = (dev.index, sz)
            if k not in _CAPTURE_ZEROS:
                _CAPTURE_ZEROS[k] = torch.zeros(sz, dtype=torch.int32, device=dev)
        return torch.zeros(size, dtype=torch.int32, device=dev)


def _zeros(dev, size):
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            buf = _CAPTURE_ZEROS.get((dev.index, size))
            if buf is not None:
                return buf
            return torch.zeros(size, dtype=torch.int32, device=dev)
        stream = torch.cuda.current_stream(dev)
        return _eager_zeros(stream.device, stream, size)""",
        "dsv4_mxfp4_decode.persistent_capture_zeros",
    )
    moe_dec += """

def prepare_moe_scales(w1_scale: torch.Tensor | None, w2_scale: torch.Tensor | None) -> None:
    \"\"\"Pre-validate MXFP4 E8M0 scale bounds at weight-load time outside CUDA graph capture.\"\"\"
    if torch.cuda.is_current_stream_capturing():
        return
    for sc in (w1_scale, w2_scale):
        if isinstance(sc, torch.Tensor) and sc.is_cuda and sc.numel() > 0 and sc.element_size() == 1:
            _scales_ok(sc, 128)
            _scales_ok(sc, 254)
            warmup_device(sc.device)
"""
    write_checked_py(
        PATCH_ENGINE / "model_executor/layers/fused_moe/dsv4_mxfp4_decode.py",
        moe_dec,
    )

    # 1d. moe_prefill.py, moe_split_align.py, fast_det_align.py
    for fn in ("moe_prefill.py", "moe_split_align.py", "fast_det_align.py"):
        txt = (DEEP_VLLM / f"model_executor/layers/fused_moe/{fn}").read_text(encoding="utf-8")
        if fn == "moe_prefill.py":
            # In vllm@330c5bffee, ops.moe_wna16_marlin_gemm takes `a_scales` at arg[5],
            # shifting (sorted_token_ids, expert_ids, num_tokens_post_padded) from [8:11] to [9:12].
            txt = sub_once(
                txt,
                "        args[8:11] = [sorted_ids, expert_ids, ntpp]",
                "        _sidx = 9 if len(args) == 13 else 8\n        args[_sidx : _sidx + 3] = [sorted_ids, expert_ids, ntpp]",
                "moe_prefill.py:split_gemm_arg_offset",
            )
        write_checked_py(PATCH_ENGINE / f"model_executor/layers/fused_moe/{fn}", txt)


def patch_engine_files() -> None:
    print("==> 2. Patching container vLLM engine modules...")

    # 2a. vllm/model_executor/kernels/linear/mxfp8/marlin.py
    marlin_py = read_base_engine("model_executor/kernels/linear/mxfp8/marlin.py")
    marlin_py = sub_once(
        marlin_py,
        """        prepare_mxfp8_layer_for_marlin(layer)""",
        """        prepare_mxfp8_layer_for_marlin(layer)
        from . import dsv41_dense_mxfp8

        dsv41_dense_mxfp8.prepare(layer)""",
        "marlin.py:prepare",
    )
    marlin_py = sub_once(
        marlin_py,
        """        return apply_mxfp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=None,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )""",
        """        if getattr(layer, "_dense_mxfp8_ok", False):
            from . import dsv41_dense_mxfp8

            out = dsv41_dense_mxfp8.try_apply(
                x,
                layer,
                layer.output_size_per_partition,
                layer.input_size_per_partition,
                bias,
            )
            if out is not None:
                return out
        return apply_mxfp8_marlin_linear(
            input=x,
            prepared_layer=layer,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=None,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )""",
        "marlin.py:apply_weights",
    )
    write_checked_py(PATCH_ENGINE / "model_executor/kernels/linear/mxfp8/marlin.py", marlin_py)

    # 2b. vllm/model_executor/layers/quantization/utils/marlin_utils.py
    mu = read_base_engine("model_executor/layers/quantization/utils/marlin_utils.py")
    mu = sub_once(
        mu,
        """    if not is_workspace_manager_initialized():
        return marlin_make_workspace_new(device, MARLIN_MAX_BLOCKS_PER_SM)

    return current_workspace_manager().get_persistent(
        ("marlin_locks", current_stream()),
        (num_compute_units(device.index) * MARLIN_MAX_BLOCKS_PER_SM,),
        torch.int,
        zero_init=True,
    )""",
        """    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing() or not is_workspace_manager_initialized():
            return marlin_make_workspace_new(device, MARLIN_MAX_BLOCKS_PER_SM)

        stream = current_stream()
        manager = current_workspace_manager()
        try:
            return manager.get_persistent(
                ("marlin_locks", stream),
                (num_compute_units(device.index) * MARLIN_MAX_BLOCKS_PER_SM,),
                torch.int,
                zero_init=True,
            )
        except AssertionError:
            if not manager.is_locked():
                raise
            return marlin_make_workspace_new(device, MARLIN_MAX_BLOCKS_PER_SM)""",
        "marlin_utils.py:get_marlin_workspace",
    )
    write_checked_py(PATCH_ENGINE / "model_executor/layers/quantization/utils/marlin_utils.py", mu)

    # 2c. vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py
    mu8 = read_base_engine("model_executor/layers/quantization/utils/marlin_utils_fp8.py")
    mu8 = sub_once(
        mu8,
        """def apply_mxfp8_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    workspace: torch.Tensor | None,
    size_n: int,
    size_k: int,
    bias: torch.Tensor | None = None,
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
) -> torch.Tensor:
    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (size_n,)""",
        """def get_dequant_mxfp8_scratch(
    dev: torch.device,
    size_n: int,
    size_k: int,
    weight: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    return torch.empty((size_n, size_k), dtype=torch.bfloat16, device=dev), False


def apply_mxfp8_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    workspace: torch.Tensor | None,
    size_n: int,
    size_k: int,
    bias: torch.Tensor | None = None,
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
    out: torch.Tensor | None = None,
    *,
    prepared_layer=None,
) -> torch.Tensor:
    import os

    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (size_n,)

    if (
        reshaped_x.shape[0] >= 768
        and bias is None
        and reshaped_x.dtype == torch.bfloat16
        and reshaped_x.shape[1] == size_k
        and os.environ.get("VLLM_DEEPINFER_GRAFT", "1") != "0"
        and os.environ.get("VLLM_DSV41_PREFILL_MXFP8_CUBLAS", "0") == "1"
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as dense

        if dense.eligible(prepared_layer, input, weight, weight_scale, size_k, size_n):
            from vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode import _ops_r2

            r2 = _ops_r2()
            if r2 is not None and hasattr(r2, "dequant_marlin_mxfp8"):
                w_bf16, cached = get_dequant_mxfp8_scratch(
                    reshaped_x.device, size_n, size_k, weight, weight_scale
                )
                if not cached:
                    r2.dequant_marlin_mxfp8(weight, weight_scale, w_bf16, size_n, size_k)
                if (
                    out is not None
                    and out.dtype == torch.bfloat16
                    and out.is_contiguous()
                    and out.numel() == reshaped_x.shape[0] * size_n
                ):
                    torch.mm(reshaped_x, w_bf16.t(), out=out.view(reshaped_x.shape[0], size_n))
                    return out.reshape(out_shape)
                output = torch.mm(reshaped_x, w_bf16.t())
                return output.reshape(out_shape)""",
        "marlin_utils_fp8.py:apply_mxfp8_marlin_linear",
    )
    write_checked_py(PATCH_ENGINE / "model_executor/layers/quantization/utils/marlin_utils_fp8.py", mu8)

    # 2d. vllm/model_executor/layers/quantization/mxfp4.py
    mx4 = read_base_engine("model_executor/layers/quantization/mxfp4.py")
    mx4 = sub_once(
        mx4,
        """        return mxfp4_round_up_hidden_size_and_intermediate_size(
            self.mxfp4_backend,
            hidden_size,
            intermediate_size_per_partition,
            activation=self.moe.activation,
        )""",
        """        # Keep DeepSeek-V4.1 TP=4 NI=576 unpadded (instead of padding 576 -> 640)
        # so native SM80 _dsv4_moe2 (NI=576) & moe_prefill run with -11% HBM traffic.
        if (
            os.getenv("VLLM_DEEPINFER_GRAFT", "1") != "0"
            and self.mxfp4_backend == Mxfp4MoeBackend.MARLIN
            and (hidden_size, intermediate_size_per_partition) == (5120, 576)
            and act_dtype == torch.bfloat16
            and moe_parallel_config.tp_size == 4
            and moe_parallel_config.ep_size == 1
            and not moe_parallel_config.use_ep
            and current_platform.is_cuda()
            and (
                os.getenv("VLLM_DSV4_MXFP4_DECODE") == "1"
                or os.getenv("VLLM_DSV41_MOE_PREFILL_SPLIT") == "1"
            )
        ):
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            hf = getattr(getattr(config, "model_config", None), "hf_config", None)
            if getattr(hf, "model_type", None) in ("deepseek_v4", "deepseek_v41"):
                return hidden_size, intermediate_size_per_partition
        return mxfp4_round_up_hidden_size_and_intermediate_size(
            self.mxfp4_backend,
            hidden_size,
            intermediate_size_per_partition,
            activation=self.moe.activation,
        )""",
        "mxfp4.py:maybe_roundup_sizes",
    )
    mx4 = sub_once(
        mx4,
        """        # Build quant config
        self._build_moe_kernel(layer)""",
        """        # Build quant config
        self._build_moe_kernel(layer)
        if not uses_triton_weight_format and os.getenv("VLLM_DEEPINFER_GRAFT", "1") != "0":
            from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode

            dsv4_mxfp4_decode.prepare_moe_scales(
                getattr(layer, "w13_weight_scale", None),
                getattr(layer, "w2_weight_scale", None),
            )""",
        "mxfp4.py:prepare_moe_scales",
    )
    write_checked_py(PATCH_ENGINE / "model_executor/layers/quantization/mxfp4.py", mx4)

    # 2e. vllm/model_executor/layers/fused_moe/experts/marlin_moe.py
    mm = read_base_engine("model_executor/layers/fused_moe/experts/marlin_moe.py")
    mm = sub_once(
        mm,
        "import math\nfrom collections.abc import Callable",
        "import math\nimport os\nfrom collections.abc import Callable",
        "marlin_moe.py:import_os",
    )
    mm = sub_once(
        mm,
        """from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)""",
        """from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe import (
    dsv4_mxfp4_decode as _dsv4_mxfp4_decode,
)""",
        "marlin_moe.py:import_dsv4_mxfp4_decode",
    )
    mm = sub_once(
        mm,
        """    input_dtype: torch.dtype | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    mul_topk_weights_in_gemm2: bool = True,
) -> torch.Tensor:
    assert hidden_states.ndim == 2""",
        """    input_dtype: torch.dtype | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    mul_topk_weights_in_gemm2: bool = True,
    _block_lists: list | None = None,
) -> torch.Tensor:
    assert hidden_states.ndim == 2""",
        "marlin_moe.py:_fused_sig",
    )
    mm = sub_once(
        mm,
        """    elif input_dtype == torch.float8_e4m3fn:
        gate_up_input, a_scales1 = marlin_quant_input(hidden_states, input_dtype)

    intermediate_cache1 = ops.moe_wna16_marlin_gemm(""",
        """    elif input_dtype == torch.float8_e4m3fn:
        gate_up_input, a_scales1 = marlin_quant_input(hidden_states, input_dtype)

    from functools import partial

    gemm = ops.moe_wna16_marlin_gemm
    if _block_lists is not None:
        from vllm.model_executor.layers.fused_moe import moe_prefill as pp

        gemm = partial(pp.split_gemm, _block_lists)

    intermediate_cache1 = gemm(""",
        "marlin_moe.py:gemm1",
    )
    mm = sub_once(
        mm,
        """    elif input_dtype == torch.float8_e4m3fn:
        intermediate_cache2, a_scales2 = marlin_quant_input(
            intermediate_cache2, input_dtype
        )

    output = ops.moe_wna16_marlin_gemm(""",
        """    elif input_dtype == torch.float8_e4m3fn:
        intermediate_cache2, a_scales2 = marlin_quant_input(
            intermediate_cache2, input_dtype
        )

    output = gemm(""",
        "marlin_moe.py:gemm2",
    )
    mm = sub_once(
        mm,
        """    M, K = hidden_states.size()
    E = w1.size(0)
    topk = topk_ids.size(1)

    # Check constraints.""",
        """    M, K = hidden_states.size()
    E = w1.size(0)
    topk = topk_ids.size(1)

    if M == 0:
        return output if output is not None else torch.empty_like(hidden_states)

    valid = None
    original_ids = topk_ids

    # Check constraints.""",
        "marlin_moe.py:bound_ids",
    )
    mm = sub_once(
        mm,
        """    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids,
        block_size_m,
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )

    assert activation is not None
    moe_output = _fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=bias1,
        bias2=bias2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_topk=topk,
        quant_type=quant_type,
        apply_router_weight_on_input=apply_router_weight_on_input,
        expert_map=expert_map,
        block_size_m=block_size_m,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        activation=activation,
        activation_func=activation_func,
        activation_config=activation_config,
        input_global_scale1=input_global_scale1,
        input_global_scale2=input_global_scale2,
        global_scale1=global_scale1,
        global_scale2=global_scale2,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
        workspace=workspace,
        intermediate_cache13=intermediate_cache13,
        intermediate_cache2=intermediate_cache2,
        output=None,
        input_dtype=input_dtype,
        mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
    ).view(-1, topk, K)

    if output is None:
        output = torch.empty_like(hidden_states)

    if moe_sum is None:
        if expert_map is not None:
            ops.moe_sum(moe_output, output, topk_ids, expert_map)
            return output
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        return moe_sum(moe_output, output, topk_ids, expert_map)""",
        """    prefill_block_lists = None
    if (
        mul_topk_weights_in_gemm2
        and input_dtype is None
        and os.getenv("VLLM_DEEPINFER_GRAFT", "1") != "0"
        and os.getenv("VLLM_DSV41_MOE_PREFILL_SPLIT", "0") == "1"
    ):
        from vllm.model_executor.layers.fused_moe import moe_prefill as pp

        if pp.eligible(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids,
            quant_type,
            bias1,
            bias2,
            expert_map,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            apply_router_weight_on_input=apply_router_weight_on_input,
        ):
            prefill_block_lists = pp.lists(topk_ids, w1.size(0), expert_map)

    if prefill_block_lists is not None:
        _, sorted_token_ids, expert_ids, num_tokens_post_padded = prefill_block_lists[0]
    else:
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )

    assert activation is not None
    moe_output = None
    if (
        prefill_block_lists is None
        and input_dtype is None
        and hidden_states.is_cuda
        and hidden_states.size(0) <= 192
        and K == 5120
        and quant_type == scalar_types.float4_e2m1f
        and expert_map is None
        and _dsv4_mxfp4_decode.enabled()
    ):
        if intermediate_cache13 is None:
            intermediate_cache13 = torch.empty(
                (hidden_states.size(0) * topk * max(2 * w2.size(1) * 16, K),),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        if intermediate_cache2 is None:
            intermediate_cache2 = torch.empty(
                (hidden_states.size(0) * topk * w2.size(1) * 16,),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        moe_output = _dsv4_mxfp4_decode.try_run(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=original_ids,
            quant_type=quant_type,
            bias1=bias1,
            bias2=bias2,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            block_size_m=block_size_m,
            activation=activation,
            activation_func=activation_func,
            activation_config=activation_config,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            intermediate_cache13=intermediate_cache13,
            intermediate_cache2=intermediate_cache2,
            moe_sum=moe_sum,
            output=output,
            global_num_experts=global_num_experts,
            mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
            workspace=workspace,
        )
        if moe_output is not None:
            moe_output, summed = moe_output
            if summed:
                return moe_output
            moe_output = moe_output.view(-1, topk, K)
    if moe_output is None:
        if (
            hidden_states.is_cuda
            and expert_map is None
            and quant_type == scalar_types.float4_e2m1f
            and K == 5120
            and topk_ids.dtype in (torch.int32, torch.int64)
        ):
            valid = (topk_ids >= 0) & (topk_ids < E)
            topk_ids = topk_ids.masked_fill(~valid, 0)
            topk_weights = topk_weights.masked_fill(~valid, 0.0)
        moe_output = _fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=bias1,
            bias2=bias2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            num_topk=topk,
            quant_type=quant_type,
            apply_router_weight_on_input=apply_router_weight_on_input,
            expert_map=expert_map,
            block_size_m=block_size_m,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            activation=activation,
            activation_func=activation_func,
            activation_config=activation_config,
            input_global_scale1=input_global_scale1,
            input_global_scale2=input_global_scale2,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            workspace=workspace,
            intermediate_cache13=intermediate_cache13,
            intermediate_cache2=intermediate_cache2,
            output=None,
            input_dtype=input_dtype,
            mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
            _block_lists=prefill_block_lists,
        ).view(-1, topk, K)

        if valid is not None:
            moe_output.masked_fill_(~valid.unsqueeze(-1), 0)
    topk_ids = original_ids
    if output is None:
        output = torch.empty_like(hidden_states)

    if moe_sum is None:
        if expert_map is not None:
            ops.moe_sum(moe_output, output, topk_ids, expert_map)
            return output
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        res = moe_sum(moe_output, output, topk_ids, expert_map)
        return output if res is None else res""",
        "marlin_moe.py:fused_marlin_moe_dispatch",
    )
    write_checked_py(PATCH_ENGINE / "model_executor/layers/fused_moe/experts/marlin_moe.py", mm)


def patch_plugin_files() -> None:
    print("==> 3. Patching vllm_sm80 plugin modules (woa_mxfp8_splitk C++ hook)...")
    woa = read_base_plugin("models/deepseek_v41/ops/sm80_wo_a_grouped.py")
    woa_helper = '''
_WOA_BF16_MUL_CACHE: dict[int, tuple[weakref.ref, bool]] = {}
_CPP_WOA_SCRATCH: dict[tuple[int | None, int], tuple[torch.Tensor, torch.Tensor]] = {}
_CPP_WOA_CAPTURE: dict[int | None, tuple[torch.Tensor, torch.Tensor]] = {}


def _woa_scale_bf16_ok(scale: torch.Tensor) -> bool | None:
    key = scale.data_ptr()
    entry = _WOA_BF16_MUL_CACHE.get(key)
    if entry is not None and entry[0]() is scale:
        return entry[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    s = scale.view(torch.uint8)
    ok = bool(((s >= 1) & (s <= 134)).all().item())
    _WOA_BF16_MUL_CACHE[key] = (
        weakref.ref(scale, lambda _: _WOA_BF16_MUL_CACHE.pop(key, None)),
        ok,
    )
    return ok


def _ensure_cpp_woa_scratch(
    device: torch.device, groups: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    stream = torch.cuda.current_stream(device)
    skey = (device.index, stream.cuda_stream)
    need_part = 256 * max(groups, 2) * 1024
    need_cnt = 16 * max(groups, 2) * 16
    buf = _CPP_WOA_SCRATCH.get(skey)
    if buf is not None and buf[0].numel() >= need_part and buf[1].numel() >= need_cnt:
        return buf
    if torch.cuda.is_current_stream_capturing():
        cap = _CPP_WOA_CAPTURE.get(device.index)
        if cap is not None and cap[0].numel() >= need_part and cap[1].numel() >= need_cnt:
            return cap
        return None
    with torch.cuda.stream(stream):
        part = torch.empty(need_part, dtype=torch.float32, device=device)
        cnt = torch.zeros(need_cnt, dtype=torch.int32, device=device)
    _CPP_WOA_SCRATCH[skey] = (part, cnt)
    cap = _CPP_WOA_CAPTURE.get(device.index)
    if cap is None or cap[0].numel() < need_part or cap[1].numel() < need_cnt:
        _CPP_WOA_CAPTURE[device.index] = (
            torch.empty(need_part, dtype=torch.float32, device=device),
            torch.zeros(need_cnt, dtype=torch.int32, device=device),
        )
    return (part, cnt)


def _try_woa_cpp(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, out_2d: torch.Tensor
) -> bool:
    import os

    if (
        os.environ.get("VLLM_DEEPINFER_GRAFT", "1") == "0"
        or os.environ.get("VLLM_DSV41_WOA_CPP", "1") != "1"
    ):
        return False
    rows, groups, inputs = x.shape
    outputs = weight.shape[0]
    if not (
        1 <= rows <= 128
        and inputs == 4096
        and outputs == groups * 1024
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(0) % 8 == 0
        and x.stride(1) % 8 == 0
        and x.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and scale.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and scale.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    ):
        return False
    bf16_mul = _woa_scale_bf16_ok(scale)
    if bf16_mul is None:
        return False
    from vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode import _ops_r2

    r2 = _ops_r2()
    if r2 is None or not hasattr(r2, "woa_mxfp8_splitk"):
        return False
    scr = _ensure_cpp_woa_scratch(x.device, groups)
    if scr is None:
        return False
    part, cnt = scr
    sp = 16 if rows <= 6 else 8 if rows <= 32 else 4 if rows <= 64 else 2
    if part.numel() < sp * rows * groups * 1024 or cnt.numel() < ((rows + 15) >> 4) * groups * 16:
        return False
    r2.woa_mxfp8_splitk(
        x,
        weight.view(torch.uint8),
        scale.view(torch.uint8),
        bf16_mul,
        sp,
        part,
        cnt,
        out_2d.view(rows, groups, 1024),
    )
    return True
'''
    woa = sub_once(
        woa,
        "def wo_a_grouped(\n    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor\n) -> torch.Tensor:",
        woa_helper + "\n\ndef wo_a_grouped(\n    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor\n) -> torch.Tensor:",
        "sm80_wo_a_grouped.py:helper",
    )
    woa = sub_once(
        woa,
        """    out = torch.empty(rows, outputs, dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    bm, mt, bn, bk, warps, stages = config_for(rows)""",
        """    out = torch.empty(rows, outputs, dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    if _try_woa_cpp(x, weight, scale, out):
        return out
    bm, mt, bn, bk, warps, stages = config_for(rows)""",
        "sm80_wo_a_grouped.py:dispatch",
    )
    woa = sub_once(
        woa,
        """        layer.register_buffer(
            "wo_a_scales", scale.view(torch.uint8).contiguous(), persistent=False
        )""",
        """        layer.register_buffer(
            "wo_a_scales", scale.view(torch.uint8).contiguous(), persistent=False
        )
        if layer.wo_a_scales.is_cuda and not torch.cuda.is_current_stream_capturing():
            _woa_scale_bf16_ok(layer.wo_a_scales)
            _ensure_cpp_woa_scratch(layer.wo_a_scales.device, self.groups)""",
        "sm80_wo_a_grouped.py:prewarm",
    )
    write_checked_py(PATCH_PLUGIN / "models/deepseek_v41/ops/sm80_wo_a_grouped.py", woa)


def patch_launchers() -> None:
    print("==> 4. Updating start.sh, serve.sh, and serve-loop.sh in /target...")
    # 4a. start.sh: mount the 3 DeepInfer .so files into /opt/assembly/native/
    start_sh = (TARGET / "start.sh").read_text(encoding="utf-8")
    if "_dsv4_moe_C.abi3.so" not in start_sh:
        start_sh = sub_once(
            start_sh,
            """    f="$SCRIPT_DIR/patches/native/fitq/_exl3_fitq.abi3.so"
    if [ -f "$f" ]; then
        printf -- '-v %s:/opt/assembly/native/_exl3_fitq.abi3.so:ro\\n' "$f"
    fi""",
            """    f="$SCRIPT_DIR/patches/native/fitq/_exl3_fitq.abi3.so"
    if [ -f "$f" ]; then
        printf -- '-v %s:/opt/assembly/native/_exl3_fitq.abi3.so:ro\\n' "$f"
    fi
    local _di_so
    for _di_so in _dsv4_moe_C.abi3.so _dsv41_dense_mxfp8.so _dsv41_r2_C.abi3.so; do
        f="$SCRIPT_DIR/patches/native/deepinfer/$_di_so"
        if [ -f "$f" ]; then
            printf -- '-v %s:/opt/assembly/native/%s:ro\\n' "$f" "$_di_so"
        fi
    done""",
            "start.sh:patch_mounts",
        )
        (TARGET / "start.sh").write_text(start_sh, encoding="utf-8")
        print("  [OK] updated start.sh")

    # 4b. serve.sh & serve-loop.sh: export DeepInfer v0.2 audited defaults when .so is mounted
    env_snippet = """        if [ -f /opt/assembly/native/_exl3_fitq.abi3.so ]; then
          export VLLM_CMP_MOE_FITQ_LIB=${VLLM_CMP_MOE_FITQ_LIB-/opt/assembly/native/_exl3_fitq.abi3.so}
        fi
        # DeepInfer-SM80 v0.2 kernel graft (toggle with VLLM_DEEPINFER_GRAFT=1|0; default 0 for max decode tok/s, 1 for +4.4% 40K cold prefill):
        export VLLM_DEEPINFER_GRAFT=${VLLM_DEEPINFER_GRAFT-0}
        if [ "${VLLM_DEEPINFER_GRAFT}" != "0" ]; then
          if [ -f /opt/assembly/native/_dsv4_moe_C.abi3.so ]; then
            export VLLM_DSV4_MXFP4_DECODE_LIB=${VLLM_DSV4_MXFP4_DECODE_LIB-/opt/assembly/native/_dsv4_moe_C.abi3.so}
            export VLLM_DSV4_MXFP4_DECODE=${VLLM_DSV4_MXFP4_DECODE-1}
            export VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=${VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS-192}
            export VLLM_DSV4_MXFP4_DQ=${VLLM_DSV4_MXFP4_DQ-3}
            export VLLM_DSV4_MXFP4_FUSED_ACT=${VLLM_DSV4_MXFP4_FUSED_ACT-1}
            export VLLM_DSV4_MXFP4_BM16_MIN_TOKENS=${VLLM_DSV4_MXFP4_BM16_MIN_TOKENS-32}
            export VLLM_DSV41_MOE_PREFILL_SPLIT=${VLLM_DSV41_MOE_PREFILL_SPLIT-1}
          fi
          if [ -f /opt/assembly/native/_dsv41_dense_mxfp8.so ]; then
            export VLLM_DSV41_DENSE_MXFP8_LIB=${VLLM_DSV41_DENSE_MXFP8_LIB-/opt/assembly/native/_dsv41_dense_mxfp8.so}
            export VLLM_DSV41_DENSE_MXFP8=${VLLM_DSV41_DENSE_MXFP8-1}
            export VLLM_DSV41_DENSE_MXFP8_DECODE=${VLLM_DSV41_DENSE_MXFP8_DECODE-1}
            export VLLM_DSV41_DENSE_KSPLIT_NOBAR=${VLLM_DSV41_DENSE_KSPLIT_NOBAR-1}
            export VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=${VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD-0}
          fi
          if [ -f /opt/assembly/native/_dsv41_r2_C.abi3.so ]; then
            export VLLM_DSV41_R2_LIB=${VLLM_DSV41_R2_LIB-/opt/assembly/native/_dsv41_r2_C.abi3.so}
            export VLLM_DSV41_WOA_CPP=${VLLM_DSV41_WOA_CPP-1}
          fi
        fi"""
    old_block = """        if [ -f /opt/assembly/native/_exl3_fitq.abi3.so ]; then
          export VLLM_CMP_MOE_FITQ_LIB=${VLLM_CMP_MOE_FITQ_LIB-/opt/assembly/native/_exl3_fitq.abi3.so}
        fi"""
    for sname in ("serve.sh", "serve-loop.sh"):
        sp = TARGET / sname
        stxt = sp.read_text(encoding="utf-8")
        if "VLLM_DEEPINFER_GRAFT" not in stxt:
            stxt = sub_once(stxt, old_block, env_snippet, f"{sname}:deepinfer_env")
            sp.write_text(stxt, encoding="utf-8")
            print(f"  [OK] updated {sname}")


def main() -> None:
    global ENGINE_SRC, PLUGIN_SRC, DEEP_VLLM, TARGET, PATCH_ENGINE, PATCH_PLUGIN
    ap = argparse.ArgumentParser(description="Install DeepInfer-SM80 v0.2 kernel grafts into a recipe tree.")
    ap.add_argument("--target", default=str(TARGET), help="Path to serving recipe checkout (default: $RECIPE_ROOT or /target)")
    ap.add_argument("--engine-src", default=str(ENGINE_SRC), help="Base vLLM engine tree inside container")
    ap.add_argument("--plugin-src", default=str(PLUGIN_SRC), help="Base vllm_sm80 plugin tree inside container")
    ap.add_argument("--deepinfer-src", default=os.environ.get("DEEPINFER_SRC", "/deepinfer"), help="Read-only Deepinfer-SM80 checkout")
    args = ap.parse_args()

    ENGINE_SRC = Path(args.engine_src)
    PLUGIN_SRC = Path(args.plugin_src)
    DEEP_VLLM = Path(args.deepinfer_src) / "vllm_sm80_deepinfer/vllm"
    TARGET = Path(args.target)
    PATCH_ENGINE = TARGET / "patches/engine/vllm"
    PATCH_PLUGIN = TARGET / "patches/plugin/vllm_sm80"

    install_new_deepinfer_modules()
    patch_engine_files()
    patch_plugin_files()
    patch_launchers()
    print("==> ALL DEEPINFER GRAFT FILES INSTALLED & BYTE-COMPILED CLEANLY!")


if __name__ == "__main__":
    main()
