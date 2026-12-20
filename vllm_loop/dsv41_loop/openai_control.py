"""OpenAI-protocol dynamic loop depth controller for `dsv41_loop`.

Allows any OpenAI-compatible client, IDE/agent harness (Cursor, Claude Code, Cline,
Roo Code, Continue, OpenWebUI, LiteLLM), or raw HTTP / `curl` request to control
recurrent loop depth `T in {0 (stock, 0 LoRA), 1, 2, ..., max_depth}` per request
without custom client SDKs:

1. Virtual model IDs advertised on `GET /v1/models`:
     - `<model>`         -> server default (`DSV41_LOOP_DEPTH`, e.g. `T=3`)
     - `<model>-stock`   -> `T=0` (pure stock base model, 0 LoRA weights active)
     - `<model>-t1`      -> `T=1` (1 core pass)
     - `<model>-t2`      -> `T=2` (2 core passes)
     - `<model>-t3`      -> `T=3` (3 core passes)
     - `<model>-auto`    -> couples standard OpenAI `reasoning_effort` to `T`
                            (`none/minimal -> 1`, `low/medium -> 2`, `high/xhigh/max -> 3`)

2. Orthogonal `reasoning_effort` suffix (`"<effort>@t<N>"` or `"<effort>@stock"`):
     - e.g. `"reasoning_effort": "low@t3"` (concise CoT + 3 recurrent core passes)
     - e.g. `"reasoning_effort": "high@t1"` (extended CoT + 1 core pass)
     - e.g. `"reasoning_effort": "none@stock"` (no CoT + pure stock base)
   The `@t<N>` tag is stripped cleanly before DeepSeek-V4.1's Jinja chat template
   evaluates `reasoning_effort`.

3. Explicit JSON body parameter (`extra_body={"loop_depth": 0|1|2|3|"stock"|"auto"}`,
   `vllm_xargs={"loop_depth": ...}`, or `chat_template_kwargs={"loop_depth": ...}`).

4. HTTP Request Header (`X-Loop-Depth: 0|1|2|3|stock|auto` or `X-DSV41-Loop-Depth`).
   Every response returns `X-Loop-Depth: <0..max_depth>` and `X-Loop-Mode: stock|t1|t2|t3`.

Multiprocess execution guarantees (when `DSV41_LOOP_DYNAMIC_DEPTH=1`):
- Automatic Prefix Caching (APC) safety: stamps `request.cache_salt` with `:dsv41_t<T>`
  so KV + per-pass SWA prefix blocks are isolated across depths while preserving 100%
  prefix-cache reuse within each depth.
- Depth-homogeneous micro-batching (`Sm80Step`): concurrent requests of different depths
  are scheduled in round-robin depth-homogeneous micro-batches (zero starvation, zero
  cross-depth batch mixing).
- CUDA Graph safety (`GPUModelRunner`): batches at `T == max_depth` execute the captured
  `FULL_DECODE_ONLY` CUDA graphs at full speed; batches dynamically overridden to
  `T != max_depth` (`0, 1, 2`) automatically set `need_eager=True` across all TPxPP ranks.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger("dsv41_loop.openai_control")

LOOP_DEPTH_XARG_KEY = "dsv41_loop_depth"
_HEADER_NAMES = ("x-loop-depth", "x-dsv41-loop-depth")
_EFFORT_AUTO_MAP: dict[str, int] = {
    "none": 1,
    "minimal": 1,
    "low": 2,
    "medium": 2,
    "high": 3,
    "xhigh": 4,
    "max": 4,
}
_SUFFIX_TAG_RE = re.compile(r"^(.*?)(?:@|\+)(stock|auto|t\d+|\d+)$", re.IGNORECASE)
_BARE_TAG_RE = re.compile(r"^@?(stock|auto|t\d+)$", re.IGNORECASE)

_VALID_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
_OPENAI_PATCHED = False
_PROTOCOL_PATCHED = False
_SCHED_PATCHED = False
_RUNNER_PATCHED = False


def parse_loop_depth_spec(
    raw: Any,
    *,
    max_depth: int,
    default_depth: int,
    reasoning_effort: str | None = None,
) -> int:
    """Parse a user loop depth spec (`0..max_depth`, `'stock'`, `'t0'..'t3'`, `'auto'`) -> int."""
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    if isinstance(raw, bool):
        raise ValueError(f"Invalid loop_depth boolean {raw!r}; expected 0..{max_depth}, 'stock', or 'auto'")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, float) and raw.is_integer():
        val = int(raw)
    elif isinstance(raw, str):
        s = raw.strip().lower()
        if s.startswith("@"):
            s = s[1:].strip()
        if s in ("stock", "base", "t0", "0"):
            val = 0
        elif s == "auto":
            if reasoning_effort:
                eff = reasoning_effort.strip().lower()
                target = _EFFORT_AUTO_MAP.get(eff, default_depth)
            else:
                target = default_depth
            return max(1, min(int(max_depth), int(target)))
        elif s.startswith("t") and s[1:].isdigit():
            val = int(s[1:])
        elif s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            val = int(s)
        else:
            raise ValueError(
                f"Invalid loop_depth {raw!r}; expected 0..{max_depth}, 'stock', 't0'..'t{max_depth}', or 'auto'"
            )
    else:
        raise ValueError(
            f"Invalid loop_depth {raw!r}; expected 0..{max_depth}, 'stock', 't0'..'t{max_depth}', or 'auto'"
        )

    if not (0 <= val <= max_depth):
        raise ValueError(
            f"loop_depth={val} out of range [0, {max_depth}] (0='stock', max configured depth={max_depth})"
        )
    return val


def virtual_model_aliases(base_name: str, max_depth: int) -> list[tuple[str, str]]:
    """Return `(alias_model_id, spec)` virtual models advertised on `/v1/models`."""
    out: list[tuple[str, str]] = [(f"{base_name}-stock", "stock")]
    for d in range(1, max_depth + 1):
        out.append((f"{base_name}-t{d}", f"t{d}"))
    out.append((f"{base_name}-auto", "auto"))
    return out


def match_virtual_model(
    requested_model: str | None,
    base_names: Iterable[str],
    max_depth: int,
) -> tuple[str, str] | None:
    """If `requested_model` is a virtual loop alias of any `base_name`, return `(base_name, spec)`."""
    if not requested_model:
        return None
    base_set = list(base_names)
    if requested_model in base_set:
        return None
    # Sort longest base name first so prefix matching is unambiguous.
    for base in sorted(base_set, key=len, reverse=True):
        prefix = f"{base}-"
        if not requested_model.startswith(prefix):
            continue
        tail = requested_model[len(prefix) :].strip().lower()
        if tail in ("stock", "t0", "auto"):
            return base, tail
        if tail.startswith("t") and tail[1:].isdigit():
            d = int(tail[1:])
            if 0 <= d <= max_depth:
                return base, tail
    return None


def split_reasoning_effort_tag(
    reasoning_effort: str | None,
) -> tuple[str | None, str | None]:
    """Split optional `@tN` / `@stock` / `@auto` suffix from `reasoning_effort`.

    Examples:
        `"low@t3"`     -> `("low", "t3")`
        `"high@stock"` -> `("high", "stock")`
        `"@t2"`        -> `(None, "t2")`
        `"t2"`         -> `(None, "t2")`
        `"high"`       -> `("high", None)`
    """
    if reasoning_effort is None:
        return None, None
    raw = str(reasoning_effort).strip()
    if not raw:
        return None, None
    m = _SUFFIX_TAG_RE.match(raw)
    if m:
        clean_eff = m.group(1).strip() or None
        return clean_eff, m.group(2).lower()
    m_bare = _BARE_TAG_RE.match(raw)
    if m_bare:
        return None, m_bare.group(1).lower()
    return raw, None


def format_loop_mode(depth: int) -> str:
    return "stock" if depth == 0 else f"t{depth}"


def apply_depth_cache_salt(existing_salt: str | None, depth: int) -> str:
    """Append a `validate_cache_salt`-compliant depth tag (`<=128` chars, no `@`, `/`, `\\`, NUL)."""
    tag = f"dsv41_t{depth}"
    if not existing_salt:
        return tag
    if existing_salt.endswith((f":{tag}", tag)):
        return existing_salt
    combined = f"{existing_salt}:{tag}"
    if len(combined) > 128:
        keep = 128 - len(tag) - 1
        combined = f"{existing_salt[:keep]}:{tag}"
    return combined


def normalize_openai_loop_request(
    request: Any,
    raw_request: Any | None,
    *,
    base_model_names: Iterable[str],
    max_depth: int,
    default_depth: int,
    effort_auto_default: bool = False,
) -> int:
    """Resolve `loop_depth` across all 4 OpenAI surfaces and mutate `request` in-place.

    Precedence (highest -> lowest):
      1. HTTP header `X-Loop-Depth` / `X-DSV41-Loop-Depth`
      2. JSON body `loop_depth` (`extra_body`, `vllm_xargs`, or `chat_template_kwargs`)
      3. `reasoning_effort` tag (`"<effort>@t<N>"`, `"<effort>@stock"`, `"@t<N>"`)
      4. Virtual model suffix (`<base>-stock`, `<base>-t1..3`, `<base>-auto`)
      5. `DSV41_LOOP_EFFORT_AUTO=1` (if set and `reasoning_effort` is provided)
      6. `default_depth` (`DSV41_LOOP_DEPTH`)
    """
    # 1. Strip any `@tN` tag from `reasoning_effort` first so `auto` sees clean effort
    raw_eff = getattr(request, "reasoning_effort", None)
    clean_eff, eff_depth_spec = split_reasoning_effort_tag(raw_eff)
    if clean_eff is not None and clean_eff.lower() not in _VALID_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning_effort {raw_eff!r}; base effort must be one of {sorted(_VALID_REASONING_EFFORTS)}"
        )
    if clean_eff is not None:
        clean_eff = clean_eff.lower()
    if raw_eff is not None and clean_eff != raw_eff:
        request.reasoning_effort = clean_eff

    # 2. Rewrite virtual model alias `<base>-tN` / `<base>-stock` / `<base>-auto` -> `<base>`
    model_depth_spec: str | None = None
    matched = match_virtual_model(getattr(request, "model", None), base_model_names, max_depth)
    if matched is not None:
        base_name, model_depth_spec = matched
        request.model = base_name

    # 3. Extract explicit JSON body `loop_depth`
    body_spec: Any = None
    extra_dict = getattr(request, "model_extra", None)
    if isinstance(extra_dict, dict) and "loop_depth" in extra_dict:
        body_spec = extra_dict.get("loop_depth")

    ct_kwargs = getattr(request, "chat_template_kwargs", None)
    if isinstance(ct_kwargs, dict) and "loop_depth" in ct_kwargs:
        ct_copy = dict(ct_kwargs)
        popped = ct_copy.pop("loop_depth")
        request.chat_template_kwargs = ct_copy or None
        if body_spec is None:
            body_spec = popped

    xargs = getattr(request, "vllm_xargs", None)
    if isinstance(xargs, dict):
        if "loop_depth" in xargs and body_spec is None:
            xargs_copy = dict(xargs)
            body_spec = xargs_copy.pop("loop_depth")
            request.vllm_xargs = xargs_copy
        elif LOOP_DEPTH_XARG_KEY in xargs and body_spec is None:
            body_spec = xargs[LOOP_DEPTH_XARG_KEY]

    # 4. Extract HTTP header `X-Loop-Depth`
    header_spec: str | None = None
    if raw_request is not None and hasattr(raw_request, "headers"):
        for hname in _HEADER_NAMES:
            hval = raw_request.headers.get(hname)
            if hval is not None and str(hval).strip():
                header_spec = str(hval).strip()
                break

    # 5. Resolve according to precedence
    chosen_spec: Any = None
    for candidate in (header_spec, body_spec, eff_depth_spec, model_depth_spec):
        if candidate is not None:
            chosen_spec = candidate
            break

    if chosen_spec is None:
        if effort_auto_default and clean_eff is not None:
            chosen_spec = "auto"
        else:
            chosen_spec = default_depth

    resolved_depth = parse_loop_depth_spec(
        chosen_spec,
        max_depth=max_depth,
        default_depth=default_depth,
        reasoning_effort=clean_eff,
    )

    # 6. Stamp `vllm_xargs["dsv41_loop_depth"]` -> flows into `SamplingParams.extra_args`
    new_xargs = dict(getattr(request, "vllm_xargs", None) or {})
    new_xargs[LOOP_DEPTH_XARG_KEY] = int(resolved_depth)
    request.vllm_xargs = new_xargs

    # 7. Stamp `cache_salt` so APC isolates KV & SWA blocks per loop depth
    if hasattr(request, "cache_salt"):
        request.cache_salt = apply_depth_cache_salt(request.cache_salt, resolved_depth)

    # 8. Record on `raw_request.state` for response headers (`X-Loop-Depth`, `X-Loop-Mode`)
    if raw_request is not None and hasattr(raw_request, "state"):
        raw_request.state.dsv41_loop_depth = int(resolved_depth)

    return resolved_depth


def extract_request_loop_depth(request_obj: Any, default_depth: int) -> int:
    """Extract `dsv41_loop_depth` from a Scheduler `Request` or `NewRequestData`."""
    sp = getattr(request_obj, "sampling_params", None)
    if sp is None:
        return default_depth
    extra = getattr(sp, "extra_args", None)
    if not extra:
        return default_depth
    val = extra.get(LOOP_DEPTH_XARG_KEY)
    return default_depth if val is None else int(val)


def relax_openai_protocol_schemas() -> None:
    """Allow `reasoning_effort='low@t3'` and top-level `loop_depth` on OpenAI request models."""
    global _PROTOCOL_PATCHED
    if _PROTOCOL_PATCHED:
        return
    try:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        eff_field = ChatCompletionRequest.model_fields.get("reasoning_effort")
        if eff_field is not None and eff_field.annotation != (str | None):
            eff_field.annotation = str | None
            ChatCompletionRequest.model_rebuild(force=True)
        _PROTOCOL_PATCHED = True
    except Exception as exc:
        logger.debug("dsv41_loop: relax_openai_protocol_schemas skipped (%s)", exc)


def install_openai_hooks(*, max_depth: int, default_depth: int) -> None:
    """Install virtual models, request normalizers, and `X-Loop-Depth` response headers."""
    global _OPENAI_PATCHED
    relax_openai_protocol_schemas()
    if _OPENAI_PATCHED:
        return
    effort_auto_default = os.environ.get("DSV41_LOOP_EFFORT_AUTO", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    try:
        from http import HTTPStatus
        from vllm.entrypoints.openai import api_server
        from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
        from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
        from vllm.entrypoints.openai.models.serving import OpenAIModelRegistry
        from vllm.entrypoints.serve import create_error_response
        from vllm.entrypoints.serve.engine.protocol import ModelCard, ModelPermission
    except Exception as exc:
        logger.debug("dsv41_loop: OpenAI entrypoints not imported in this process (%s)", exc)
        return

    _OPENAI_PATCHED = True

    # 1. Advertise virtual models (`<base>-stock`, `<base>-t1..N`, `<base>-auto`) on `/v1/models`
    orig_show_models = OpenAIModelRegistry.show_available_models
    orig_is_base = OpenAIModelRegistry.is_base_model

    async def patched_show_available_models(self: Any) -> Any:
        model_list = await orig_show_models(self)
        max_model_len = self.model_config.max_model_len
        existing_ids = {card.id for card in model_list.data}
        for base_model in self.base_model_paths:
            for alias_id, _spec in virtual_model_aliases(base_model.name, max_depth):
                if alias_id not in existing_ids:
                    model_list.data.append(
                        ModelCard(
                            id=alias_id,
                            max_model_len=max_model_len,
                            root=base_model.model_path,
                            parent=base_model.name,
                            permission=[ModelPermission()],
                        )
                    )
                    existing_ids.add(alias_id)
        return model_list

    def patched_is_base_model(self: Any, model_name: str) -> bool:
        if orig_is_base(self, model_name):
            return True
        base_names = [m.name for m in self.base_model_paths]
        return match_virtual_model(model_name, base_names, max_depth) is not None

    OpenAIModelRegistry.show_available_models = patched_show_available_models
    OpenAIModelRegistry.is_base_model = patched_is_base_model

    # 2. Wrap `OpenAIServingChat.create_chat_completion` & `OpenAIServingCompletion.create_completion`
    orig_create_chat = OpenAIServingChat.create_chat_completion
    orig_create_comp = OpenAIServingCompletion.create_completion

    async def patched_create_chat_completion(
        self: Any, request: Any, raw_request: Any | None = None
    ) -> Any:
        base_names = [m.name for m in self.models.base_model_paths]
        try:
            normalize_openai_loop_request(
                request,
                raw_request,
                base_model_names=base_names,
                max_depth=max_depth,
                default_depth=default_depth,
                effort_auto_default=effort_auto_default,
            )
        except ValueError as exc:
            return create_error_response(
                message=str(exc),
                err_type="BadRequestError",
                status_code=HTTPStatus.BAD_REQUEST,
                param="loop_depth",
            )
        return await orig_create_chat(self, request, raw_request)

    async def patched_create_completion(
        self: Any, request: Any, raw_request: Any | None = None
    ) -> Any:
        base_names = [m.name for m in self.models.base_model_paths]
        try:
            normalize_openai_loop_request(
                request,
                raw_request,
                base_model_names=base_names,
                max_depth=max_depth,
                default_depth=default_depth,
                effort_auto_default=effort_auto_default,
            )
        except ValueError as exc:
            return create_error_response(
                message=str(exc),
                err_type="BadRequestError",
                status_code=HTTPStatus.BAD_REQUEST,
                param="loop_depth",
            )
        return await orig_create_comp(self, request, raw_request)

    OpenAIServingChat.create_chat_completion = patched_create_chat_completion
    OpenAIServingCompletion.create_completion = patched_create_completion

    # 3. Wrap `api_server.build_app` to inject `X-Loop-Depth` & `X-Loop-Mode` HTTP response headers
    orig_build_app = api_server.build_app

    def patched_build_app(*args: Any, **kwargs: Any) -> Any:
        app = orig_build_app(*args, **kwargs)

        @app.middleware("http")
        async def _dsv41_loop_header_middleware(request: Any, call_next: Any) -> Any:
            response = await call_next(request)
            depth = getattr(getattr(request, "state", None), "dsv41_loop_depth", None)
            if depth is not None:
                response.headers["X-Loop-Depth"] = str(depth)
                response.headers["X-Loop-Mode"] = format_loop_mode(int(depth))
            return response

        return app

    api_server.build_app = patched_build_app
    logger.info(
        "dsv41_loop OpenAI dynamic loop controller active (max_depth=%d, default_depth=%d, effort_auto=%s)",
        max_depth,
        default_depth,
        effort_auto_default,
    )


def install_scheduler_hooks(*, default_depth: int) -> None:
    """Keep every scheduled micro-batch depth-homogeneous with round-robin fairness."""
    global _SCHED_PATCHED
    if _SCHED_PATCHED:
        return
    try:
        from vllm_sm80.sched.step import Sm80Step
    except Exception as exc:
        logger.debug("dsv41_loop: Sm80Step not available in this process (%s)", exc)
        return

    _SCHED_PATCHED = True
    orig_init = Sm80Step.__init__
    orig_skip = Sm80Step.skip
    orig_admit = Sm80Step.admit
    # Side table keyed by `id(step)` since `Sm80Step` uses `__slots__`.
    step_target_depths: dict[int, int] = {}
    orig_finish = Sm80Step.finish

    def _choose_step_depth(scheduler: Any) -> int | None:
        curr_step = getattr(scheduler, "current_step", 0)
        seen: list[int] = []
        for req in getattr(scheduler, "running", ()):
            if curr_step < getattr(req, "next_decode_eligible_step", 0):
                continue
            d = extract_request_loop_depth(req, default_depth)
            if d not in seen:
                seen.append(d)
        waiting = getattr(scheduler, "waiting", None)
        if waiting:
            try:
                first_wait = next(iter(waiting))
                d_w = extract_request_loop_depth(first_wait, default_depth)
                if d_w not in seen:
                    seen.append(d_w)
            except StopIteration:
                pass
        if not seen:
            return None
        if len(seen) == 1:
            return seen[0]
        idx = int(getattr(scheduler, "num_executed_steps", 0)) % len(seen)
        return seen[idx]

    def patched_init(self: Any, scheduler: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, scheduler, *args, **kwargs)
        target = _choose_step_depth(scheduler)
        if target is not None:
            step_target_depths[id(self)] = target

    def patched_skip(self: Any, request: Any) -> bool:
        if orig_skip(self, request):
            return True
        req_d = extract_request_loop_depth(request, default_depth)
        key = id(self)
        target = step_target_depths.get(key)
        if target is None:
            step_target_depths[key] = req_d
            return False
        return req_d != target

    def patched_admit(
        self: Any, request: Any, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        req_d = extract_request_loop_depth(request, default_depth)
        key = id(self)
        target = step_target_depths.get(key)
        if target is None:
            step_target_depths[key] = req_d
        elif req_d != target:
            return 0
        return orig_admit(self, request, num_computed_tokens, num_new_tokens)

    def patched_finish(self: Any, *args: Any, **kwargs: Any) -> None:
        step_target_depths.pop(id(self), None)
        return orig_finish(self, *args, **kwargs)

    Sm80Step.__init__ = patched_init
    Sm80Step.skip = patched_skip
    Sm80Step.admit = patched_admit
    Sm80Step.finish = patched_finish
    logger.info(
        "dsv41_loop Scheduler depth-homogeneous micro-batching active (default_depth=%d)",
        default_depth,
    )


def install_worker_runner_hooks(*, max_depth: int, default_depth: int) -> None:
    """Bind per-step `loop_depth` onto `DeepseekV4Model` and force eager when `T != max_depth`."""
    global _RUNNER_PATCHED
    if _RUNNER_PATCHED:
        return
    try:
        import vllm.v1.worker.gpu.model_runner as mr_mod
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except Exception as exc:
        logger.debug("dsv41_loop: GPUModelRunner not imported in this process (%s)", exc)
        return

    _RUNNER_PATCHED = True
    per_depth_cg = os.environ.get("DSV41_LOOP_PER_DEPTH_CUDAGRAPHS", "1").strip().lower() not in ("0", "false", "no")
    orig_add_requests = GPUModelRunner.add_requests
    orig_finish_requests = GPUModelRunner.finish_requests
    orig_execute_model = GPUModelRunner.execute_model
    orig_capture_model = getattr(GPUModelRunner, "capture_model", None)
    orig_dispatch_cg = mr_mod.dispatch_cg_and_sync_dp

    def _req_depth_map(runner: Any) -> dict[str, int]:
        table = getattr(runner, "_dsv41_req_depths", None)
        if table is None:
            table = {}
            runner._dsv41_req_depths = table
        return table

    def _find_loop_backbone(model: Any) -> Any | None:
        if model is None:
            return None
        if hasattr(model, "_dsv41_loop_cfg"):
            return model
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "_dsv41_loop_cfg"):
            return inner
        lm = getattr(model, "language_model", None)
        if lm is not None:
            lm_inner = getattr(lm, "model", lm)
            if hasattr(lm_inner, "_dsv41_loop_cfg"):
                return lm_inner
        return None

    def patched_add_requests(self: Any, scheduler_output: Any) -> None:
        table = _req_depth_map(self)
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()):
            d = extract_request_loop_depth(new_req, default_depth)
            table[new_req.req_id] = max(0, min(int(max_depth), int(d)))
        return orig_add_requests(self, scheduler_output)

    def patched_finish_requests(self: Any, scheduler_output: Any) -> None:
        table = _req_depth_map(self)
        for req_id in getattr(scheduler_output, "finished_req_ids", ()) or ():
            table.pop(req_id, None)
        return orig_finish_requests(self, scheduler_output)

    # Track whether the currently executing target runner step requires eager mode (`step_depth != max_depth`).
    active_eager_managers: set[int] = set()

    def patched_dispatch_cg_and_sync_dp(
        cudagraph_manager: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if cudagraph_manager is not None and id(cudagraph_manager) in active_eager_managers:
            kwargs["need_eager"] = True
        return orig_dispatch_cg(cudagraph_manager, *args, **kwargs)

    def patched_execute_model(
        self: Any,
        scheduler_output: Any,
        intermediate_tensors: Any = None,
        dummy_run: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Register new requests up front so `step_depth` is known BEFORE `dispatch_cg_and_sync_dp`.
        if not dummy_run:
            table = _req_depth_map(self)
            for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()):
                d = extract_request_loop_depth(new_req, default_depth)
                table[new_req.req_id] = max(0, min(int(max_depth), int(d)))
            sched_tokens = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
            if sched_tokens:
                first_req_id = next(iter(sched_tokens))
                step_depth = table.get(first_req_id, default_depth)
            else:
                step_depth = default_depth
        else:
            step_depth = max_depth

        backbone = _find_loop_backbone(getattr(self, "model", None))
        prev_depth = getattr(backbone, "_dsv41_active_depth", None) if backbone is not None else None
        if backbone is not None:
            backbone._dsv41_active_depth = step_depth

        orig_cg_mgr = getattr(self, "cudagraph_manager", None)
        depth_mgrs: dict[int, Any] | None = getattr(self, "_dsv41_depth_cg_managers", None)
        swapped_cg = False
        if (not dummy_run) and (orig_cg_mgr is not None):
            if backbone is None:
                # Non-loop PP stage (e.g. PP0 stem layers 0..23): depth-invariant, always use base CUDA graph!
                force_eager = False
            elif depth_mgrs is not None and step_depth in depth_mgrs:
                if depth_mgrs[step_depth] is not orig_cg_mgr:
                    self.cudagraph_manager = depth_mgrs[step_depth]
                    swapped_cg = True
                force_eager = False
            else:
                force_eager = (step_depth != max_depth)
        else:
            force_eager = False

        active_cg_mgr = getattr(self, "cudagraph_manager", None)
        if force_eager and active_cg_mgr is not None:
            active_eager_managers.add(id(active_cg_mgr))
        try:
            return orig_execute_model(
                self,
                scheduler_output,
                intermediate_tensors,
                dummy_run,
                *args,
                **kwargs,
            )
        finally:
            if force_eager and active_cg_mgr is not None:
                active_eager_managers.discard(id(active_cg_mgr))
            if swapped_cg:
                self.cudagraph_manager = orig_cg_mgr
            if backbone is not None:
                backbone._dsv41_active_depth = prev_depth

    def patched_capture_model(self: Any, *c_args: Any, **c_kwargs: Any) -> Any:
        assert orig_capture_model is not None
        profile_only = bool(c_kwargs.get("profile_only", False))
        base_mgr = getattr(self, "cudagraph_manager", None)
        backbone = _find_loop_backbone(getattr(self, "model", None))
        if (
            profile_only
            or (not per_depth_cg)
            or base_mgr is None
            or backbone is None
            or not getattr(base_mgr, "needs_capture", lambda: False)()
        ):
            return orig_capture_model(self, *c_args, **c_kwargs)

        orig_mgr_capture = base_mgr.capture
        mgr_cls = type(base_mgr)

        def capture_all_depths(*m_args: Any, **m_kwargs: Any) -> Any:
            prev_d = getattr(backbone, "_dsv41_active_depth", None)
            try:
                # 1. Capture max_depth first on base_mgr (allocates shared output buffers & global graph pool).
                backbone._dsv41_active_depth = max_depth
                res = orig_mgr_capture(*m_args, **m_kwargs)
                depth_map: dict[int, Any] = {int(max_depth): base_mgr}

                # 2. Capture depth pools d = 0 .. max_depth - 1 while workspace is still unlocked,
                #    sharing base_mgr's static output buffers and global CUDA graph pool.
                for d in range(0, int(max_depth)):
                    dmgr = mgr_cls(
                        base_mgr.vllm_config,
                        base_mgr.device,
                        base_mgr.cudagraph_mode,
                        decode_query_len=base_mgr.decode_query_len,
                        lora_capture_cases=base_mgr.lora_capture_cases,
                        varlen_decode=base_mgr.varlen_decode,
                        ubatch_runner=base_mgr.ubatch_runner,
                    )
                    dmgr.hidden_states = base_mgr.hidden_states
                    dmgr.aux_hidden_states = base_mgr.aux_hidden_states
                    dmgr.intermediate_tensors = base_mgr.intermediate_tensors
                    backbone._dsv41_active_depth = d
                    cb_kwargs = dict(m_kwargs)
                    cb_kwargs["progress_bar_desc"] = f"Capturing CUDA graphs (T={d})"
                    dmgr.capture(*m_args, **cb_kwargs)
                    depth_map[d] = dmgr
                    logger.info(
                        "dsv41_loop captured %d FULL CUDA graphs for dynamic loop depth T=%d",
                        len(getattr(dmgr, "graphs", {})),
                        d,
                    )

                self._dsv41_depth_cg_managers = depth_map
                return res
            finally:
                backbone._dsv41_active_depth = prev_d

        base_mgr.capture = capture_all_depths
        try:
            return orig_capture_model(self, *c_args, **c_kwargs)
        finally:
            if getattr(base_mgr, "capture", None) is capture_all_depths:
                base_mgr.capture = orig_mgr_capture

    mr_mod.dispatch_cg_and_sync_dp = patched_dispatch_cg_and_sync_dp
    GPUModelRunner.add_requests = patched_add_requests
    GPUModelRunner.finish_requests = patched_finish_requests
    GPUModelRunner.execute_model = patched_execute_model
    if orig_capture_model is not None:
        GPUModelRunner.capture_model = patched_capture_model
    logger.info(
        "dsv41_loop GPUModelRunner dynamic depth hook active (captured_cg_depths=%s, default_depth=%d)",
        f"0..{max_depth}" if per_depth_cg else str(max_depth),
        default_depth,
    )

