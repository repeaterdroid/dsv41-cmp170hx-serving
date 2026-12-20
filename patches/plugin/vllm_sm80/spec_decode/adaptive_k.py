# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-adaptive speculative draft count (host-side).

Picks the number of draft tokens to *verify* per scheduler step from the
number of requests the server holds (``by_load``), optionally refined by the
recent per-draft acceptance of the running requests (``accept``), and can ask
the drafter to draft only that width (``draft_by_load``). Everything here is
pure Python running on the scheduler's CPU thread: nothing is trimmed on the
device, so it composes with attention backends (e.g. the DSA indexer) that
reject vLLM's device-side ``enable_adaptive_verification``.

Because decode runs under uniform-batch full CUDA graphs, the choice is made
once per step for the whole batch and is always one of the draft counts that
have captured graphs.

The settings are the ``adaptive_k`` key of ``--speculative-config``, which
``vllm_sm80.engine_args`` moves to ``additional_config["sm80"]["adaptive_k"]``;
:func:`config_of` is the one reader of them.
"""

from dataclasses import dataclass, field
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# Keys accepted in the ``adaptive_k`` speculative-config mapping.
_CONFIG_KEYS = frozenset({"by_load", "draft_by_load", "accept", "log_interval"})


@dataclass
class AdaptiveKConfig:
    """Validated form of the ``adaptive_k`` speculative-config mapping."""

    # The verification width for 1, 2, ... requests in the server; the last
    # entry covers every larger count.
    by_load: tuple[int, ...]
    # Draft counts that may be chosen, and therefore the counts that decode
    # CUDA graphs must be captured for. Always sorted.
    allowed: tuple[int, ...]
    log_interval: int = 0
    # Also draft only the width the next step verifies (the drafter must
    # support per-width drafting; otherwise it drafts its full block and the
    # scheduler still verifies the load width).
    draft_by_load: bool = False
    # Also weigh recent draft acceptance (acceptance-aware depth).
    # accept_costs[i] is the relative step cost of verifying allowed[i]
    # drafts; the step takes the depth (at most the load width) that
    # maximises expected tokens per unit cost over the batch.
    accept: bool = False
    accept_costs: tuple[float, ...] = ()
    # Costs for steps of two or more requests (empty: accept_costs).
    accept_costs_multi: tuple[float, ...] = ()
    accept_hysteresis: float = 0.03
    accept_prior: float = 0.75
    accept_decay: float = 0.9
    accept_strength: float = 2.0
    # 8-card fork (accept.step_cost): the step time as base + per_row * rows,
    # rows = requests of the step * (1 + depth), in place of the per-depth
    # cost tables: a decode step's time grows with its rows, so the best depth
    # depends on how many requests the step holds. The second pair is for a
    # step of one request (under pipeline parallelism it crosses the stages
    # one after the other, so its base is larger).
    accept_step_cost: tuple[float, float] | None = None
    accept_step_cost_single: tuple[float, float] | None = None
    # 8-card fork (accept.max_rows): rows a step may hold; a depth that would
    # exceed it at the step's request count is not a candidate (the fused
    # attention and MoE kernels serve up to this many rows).
    accept_max_rows: int = 0
    # 8-card fork (accept.tail_from, accept.tail_prior): the drafts past
    # ``tail_from`` are modelled apart from the first ones. A DSpark block's
    # 6th and 7th drafts are accepted very differently by content (after a
    # fully accepted round ~95% on code, ~15% on JSON), which one per-draft
    # rate cannot say: a request learns its own tail rate from the rounds that
    # verified past ``tail_from``, starting from ``tail_prior``. 0: one rate.
    accept_tail_from: int = 0
    accept_tail_prior: float = 0.8
    # A fully accepted round of exactly tail_from drafts multiplies the
    # request's tail rejections by this, so a request whose tail failed tries
    # it again after a run of full rounds (about every 20 at 0.97).
    accept_tail_forget: float = 0.97
    # A block drafted past tail_from is also less accurate in its first
    # drafts than a tail_from-wide one (measured on code: 0.58/0.47/0.38
    # accepted at positions 3-5 against 0.65/0.51/0.44), so the rounds
    # verified past tail_from keep a per-draft rate of their own, and a
    # request stays this many verified rounds on one side of tail_from before
    # it may cross again (a round verified at tail_from from a wider block
    # has the wider block's accuracy without its tail).
    accept_tail_dwell: int = 3
    # The weight of tail_prior, in observed drafts: small, so that a request's
    # first wide rounds settle its tail rate (a request whose tail fails
    # leaves after the dwell instead of after ten rounds).
    accept_tail_strength: float = 0.5

    def step_cost(self, k: int, num_reqs: int) -> float | None:
        """Modelled time of a step of ``num_reqs`` requests at depth ``k``,
        or None without ``accept.step_cost``."""
        pair = self.accept_step_cost
        if pair is None:
            return None
        if num_reqs <= 1 and self.accept_step_cost_single is not None:
            pair = self.accept_step_cost_single
        return pair[0] + pair[1] * max(num_reqs, 1) * (k + 1)

    def k_for_load(self, num_reqs: int) -> int:
        """Verification width for ``num_reqs`` requests."""
        return self.by_load[min(max(num_reqs, 1), len(self.by_load)) - 1]

    def max_reqs_for(self, k: int, max_num_reqs: int) -> int:
        """Largest request count at which ``k`` is verified, so decode CUDA
        graphs for ``k`` are needed only up to it; 0 when ``k`` is never
        picked."""
        if k not in self.allowed:
            return 0
        if k <= self.by_load[-1]:
            return max_num_reqs
        # A step verifies at most the load width, so depth k runs only while
        # the load width is at least k (exactly the load width without the
        # acceptance-aware choice, which then only lists load widths).
        widest = 0
        for n, value in enumerate(self.by_load, start=1):
            if value >= k:
                widest = n
        return min(widest, max_num_reqs)

    @classmethod
    def from_dict(cls, raw: Any, num_speculative_tokens: int) -> "AdaptiveKConfig":
        """Build from the user mapping.

        ``num_speculative_tokens`` is the hard upper bound: it sizes the
        drafter's buffers and the widest captured decode graph, so no load
        width can exceed it.

        Every count in ``1..num_speculative_tokens`` is legal for both drafter
        families, because the count is applied to *verification*: an
        autoregressive drafter (MTP) proposes into a fixed-width buffer, and a
        DFlash block drafter emits its whole block in one fixed-shape pass
        unless ``draft_by_load`` gives it one graph set per width. In both
        cases a step verifies a prefix of the drafts and discards the tail,
        which is what keeps this CUDA-graph-safe.
        """
        if not isinstance(raw, dict):
            raise ValueError(
                "speculative_config.adaptive_k must be a mapping, e.g. "
                '{"by_load": [7, 5, 3]}.'
            )
        if "by_load" not in raw:
            raise ValueError(
                "speculative_config.adaptive_k needs by_load (the draft count "
                "for 1, 2, ... requests, the last covering the rest); the "
                "acceptance-EMA policy (min/max/ema/margin/quantile/allowed) "
                "has been removed."
            )
        unknown = set(raw) - _CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"Unknown adaptive_k keys {sorted(unknown)}; "
                f"expected a subset of {sorted(_CONFIG_KEYS)}."
            )
        if num_speculative_tokens <= 0:
            raise ValueError(
                "adaptive_k requires num_speculative_tokens > 0 (it is the "
                "maximum draft count and sizes the drafter's buffers)."
            )

        log_interval = int(raw.get("log_interval", 0))
        if log_interval < 0:
            raise ValueError("adaptive_k.log_interval must be >= 0.")

        raw_by_load = raw["by_load"]
        if not isinstance(raw_by_load, (list, tuple)) or not raw_by_load:
            raise ValueError(
                "adaptive_k.by_load must be a non-empty list of draft "
                "counts (for 1, 2, ... requests; the last covers the rest)."
            )
        by_load = tuple(int(k) for k in raw_by_load)
        illegal = sorted({k for k in by_load if not 1 <= k <= num_speculative_tokens})
        if illegal:
            raise ValueError(
                f"adaptive_k.by_load contains {illegal}, outside "
                f"[1, num_speculative_tokens={num_speculative_tokens}]."
            )
        allowed = tuple(sorted(set(by_load)))
        accept_kwargs: dict[str, Any] = {}
        raw_accept = raw.get("accept")
        if raw_accept is not None:
            if not isinstance(raw_accept, dict):
                raise ValueError("adaptive_k.accept must be a mapping.")
            # The acceptance-aware choice may pick any depth from the
            # shallowest load width up to the deepest one.
            allowed = tuple(range(min(by_load), max(by_load) + 1))
            # 8-card fork: accept.depths names the depths instead (each needs
            # capture sizes that are multiples of depth + 1), accept.step_cost
            # a rows-based step time in place of the cost tables.
            raw_depths = raw_accept.get("depths")
            if raw_depths is not None:
                allowed = tuple(sorted({int(k) for k in raw_depths} | set(by_load)))
                if not 1 <= allowed[0] or allowed[-1] > num_speculative_tokens:
                    raise ValueError(
                        f"adaptive_k.accept.depths {list(allowed)} outside "
                        f"[1, num_speculative_tokens={num_speculative_tokens}]."
                    )

            def cost_pair(key: str) -> tuple[float, float] | None:
                pair = raw_accept.get(key)
                if pair is None:
                    return None
                if len(pair) != 2 or float(pair[0]) < 0 or float(pair[1]) <= 0:
                    raise ValueError(
                        f"adaptive_k.accept.{key} must be [base, per_row] with "
                        f"base >= 0 and per_row > 0, got {pair}."
                    )
                return float(pair[0]), float(pair[1])

            step_cost = cost_pair("step_cost")
            step_cost_single = cost_pair("step_cost_single")
            costs = tuple(float(c) for c in raw_accept.get("costs", ()))
            if step_cost is not None:
                # The per-depth tables are not read with a rows-based cost.
                costs = costs or tuple(1.0 for _ in allowed)
            if len(costs) != len(allowed) or min(costs, default=0.0) <= 0:
                raise ValueError(
                    f"adaptive_k.accept.costs needs one positive cost per "
                    f"draft count {list(allowed)}, got {list(costs)}."
                )
            costs_multi = tuple(
                float(c) for c in raw_accept.get("costs_multi", ()) or ()
            )
            if costs_multi and (
                len(costs_multi) != len(allowed) or min(costs_multi) <= 0
            ):
                raise ValueError(
                    f"adaptive_k.accept.costs_multi needs one positive cost "
                    f"per draft count {list(allowed)}, got {list(costs_multi)}."
                )
            hysteresis = float(raw_accept.get("hysteresis", 0.03))
            prior = float(raw_accept.get("prior", 0.75))
            decay = float(raw_accept.get("decay", 0.9))
            if not 0.0 <= hysteresis < 1.0:
                raise ValueError("adaptive_k.accept.hysteresis must be in [0, 1).")
            if not 0.0 < prior < 1.0 or not 0.0 <= decay < 1.0:
                raise ValueError(
                    "adaptive_k.accept.prior must be in (0, 1) and decay in [0, 1)."
                )
            accept_kwargs = dict(
                accept=True,
                accept_costs=costs,
                accept_costs_multi=costs_multi,
                accept_hysteresis=hysteresis,
                accept_prior=prior,
                accept_decay=decay,
                accept_step_cost=step_cost,
                accept_step_cost_single=step_cost_single,
                accept_max_rows=int(raw_accept.get("max_rows", 0)),
                accept_tail_from=int(raw_accept.get("tail_from", 0)),
                accept_tail_prior=float(raw_accept.get("tail_prior", 0.8)),
                accept_tail_forget=float(raw_accept.get("tail_forget", 0.97)),
                accept_tail_dwell=int(raw_accept.get("tail_dwell", 3)),
                accept_tail_strength=float(raw_accept.get("tail_strength", 0.5)),
            )
        return cls(
            by_load=by_load,
            allowed=allowed,
            log_interval=log_interval,
            draft_by_load=bool(raw.get("draft_by_load", False)),
            **accept_kwargs,
        )


@dataclass
class AdaptiveKPolicy:
    """Per-request acceptance counts and the per-step depth choice."""

    config: AdaptiveKConfig
    # Histogram of chosen k, for the periodic summary log line.
    _k_counts: dict[int, int] = field(default_factory=dict)
    _steps_since_log: int = 0
    # req_id -> number of in-flight steps whose "drafts" were the scheduler's
    # ``[-1] * k`` uniform-decode padding rather than real proposals. Those are
    # rejected by construction, so their result is not evidence about
    # acceptance; see :meth:`mark_padded`.
    _pending_padded: dict[str, int] = field(default_factory=dict)
    # Acceptance-aware depth: per request, decayed counts of accepted drafts
    # and of rejections (a geometric model of per-draft acceptance; a step
    # whose drafts were all accepted adds successes and no failure, so no
    # censoring correction is needed). A request's depth depends only on its
    # own history and on the batch it runs in: new requests start from the
    # fixed configured prior and the hysteresis reference is per request, so
    # an identical request run alone repeats exactly whatever ran before it.
    _acc_s: dict[str, float] = field(default_factory=dict)
    _acc_f: dict[str, float] = field(default_factory=dict)
    _accept_last: dict[str, int] = field(default_factory=dict)
    # 8-card fork: per request, decayed counts of accepted tail drafts and of
    # tail rejections (accept.tail_from).
    _tail_s: dict[str, float] = field(default_factory=dict)
    _tail_f: dict[str, float] = field(default_factory=dict)
    # ... and of the first tail_from drafts of the rounds verified past it.
    _wide_s: dict[str, float] = field(default_factory=dict)
    _wide_f: dict[str, float] = field(default_factory=dict)
    # Verified rounds since the request last crossed tail_from.
    _tail_rounds: dict[str, int] = field(default_factory=dict)
    # Model-wide observed counts, for the log line only (never read by the
    # choice).
    _obs_s: float = 0.0
    _obs_f: float = 0.0

    # ---------------------------------------------------------------- feedback

    def mark_padded(self, req_id: str) -> None:
        """Note that this step's "drafts" for ``req_id`` are padding.

        The scheduler pads a request that re-enters decode with
        ``[-1] * k`` placeholder drafts so the batch stays uniform and inside
        its captured CUDA graph. Those placeholders are always rejected, so
        counting the result would be a fabricated zero-acceptance sample that
        drags the depth down for several steps. Count them here and skip the
        matching :meth:`observe`; a request's outputs arrive in the order its
        steps were scheduled, so a counter is enough even with pipeline
        parallelism or async scheduling putting several steps in flight.
        """
        self._pending_padded[req_id] = self._pending_padded.get(req_id, 0) + 1

    def observe(self, req_id: str, num_draft_tokens: int, num_accepted: int) -> None:
        """Record one verification result for a request.

        ``num_accepted`` is the number of *draft* tokens accepted (the bonus
        token is not a draft), so it lies in ``[0, num_draft_tokens]``.
        """
        if num_draft_tokens <= 0:
            return
        pending_padded = self._pending_padded.get(req_id)
        if pending_padded:
            # Placeholder drafts: no information about acceptance.
            if pending_padded == 1:
                del self._pending_padded[req_id]
            else:
                self._pending_padded[req_id] = pending_padded - 1
            return

        if self.config.accept:
            accepted = min(max(num_accepted, 0), num_draft_tokens)
            rejected = 1.0 if accepted < num_draft_tokens else 0.0
            d = self.config.accept_decay
            tail_from = self.config.accept_tail_from
            if tail_from:
                self._tail_rounds[req_id] = self._tail_rounds.get(req_id, 0) + 1
            if tail_from and num_draft_tokens > tail_from:
                # The round verified past tail_from: the tail's drafts count in
                # the tail's own rate (only when the round reached them), the
                # first tail_from in the wide blocks' per-draft rate.
                if accepted >= tail_from:
                    self._tail_s[req_id] = (
                        d * self._tail_s.get(req_id, 0.0) + accepted - tail_from
                    )
                    self._tail_f[req_id] = d * self._tail_f.get(req_id, 0.0) + rejected
                    rejected = 0.0
                accepted = min(accepted, tail_from)
                self._wide_s[req_id] = d * self._wide_s.get(req_id, 0.0) + accepted
                self._wide_f[req_id] = d * self._wide_f.get(req_id, 0.0) + rejected
            else:
                if tail_from and num_draft_tokens == tail_from and not rejected:
                    forget = self.config.accept_tail_forget
                    for counts in (self._tail_f, self._wide_f):
                        if req_id in counts:
                            counts[req_id] *= forget
                self._acc_s[req_id] = d * self._acc_s.get(req_id, 0.0) + accepted
                self._acc_f[req_id] = d * self._acc_f.get(req_id, 0.0) + rejected
            gd = 0.999
            self._obs_s = gd * self._obs_s + accepted
            self._obs_f = gd * self._obs_f + rejected

    def forget(self, req_id: str) -> None:
        self._pending_padded.pop(req_id, None)
        self._acc_s.pop(req_id, None)
        self._acc_f.pop(req_id, None)
        self._accept_last.pop(req_id, None)
        self._tail_s.pop(req_id, None)
        self._tail_f.pop(req_id, None)
        self._wide_s.pop(req_id, None)
        self._wide_f.pop(req_id, None)
        self._tail_rounds.pop(req_id, None)

    # ------------------------------------------------- acceptance-aware depth

    def accept_prior(self) -> float:
        """The fixed per-draft acceptance new requests start from (config,
        never adapted at run time: a model-wide running mean would make a
        request's depth depend on the requests before it)."""
        return self.config.accept_prior

    def observed_acceptance(self) -> float:
        """Model-wide observed per-draft acceptance (logging only)."""
        total = self._obs_s + self._obs_f
        return self._obs_s / total if total else float("nan")

    def accept_rate(self, req_id: str) -> float:
        """This request's per-draft acceptance, shrunk towards the fixed
        prior."""
        a = self.config.accept_strength
        p0 = self.accept_prior()
        s = self._acc_s.get(req_id, 0.0)
        f = self._acc_f.get(req_id, 0.0)
        return (s + a * p0) / (s + f + a)

    @staticmethod
    def expected_tokens(p: float, k: int) -> float:
        """Tokens a step commits at depth k (bonus included) when each draft
        is accepted with probability p given the earlier ones were."""
        p = min(max(p, 0.0), 0.999)
        return (1.0 - p ** (k + 1)) / (1.0 - p)

    def tail_rate(self, req_id: str) -> float:
        """This request's acceptance of a draft past ``accept_tail_from``
        given the drafts before it were accepted, shrunk towards the prior."""
        a = self.config.accept_tail_strength
        s = self._tail_s.get(req_id, 0.0)
        f = self._tail_f.get(req_id, 0.0)
        return (s + a * self.config.accept_tail_prior) / (s + f + a)

    def expected_request_tokens(self, req_id: str, k: int) -> float:
        """Tokens ``req_id`` is expected to commit at depth ``k``: one
        per-draft rate, or with ``accept_tail_from`` that rate up to it and
        the request's tail rate past it."""
        p = self.accept_rate(req_id)
        tail_from = self.config.accept_tail_from
        if not tail_from:
            return self.expected_tokens(p, k)
        # The wide blocks' per-draft rate, shrunk towards the request's own
        # narrow rate until wide rounds say otherwise.
        a = self.config.accept_strength
        s = self._wide_s.get(req_id, 0.0)
        f = self._wide_f.get(req_id, 0.0)
        wide = min(max((s + a * p) / (s + f + a), 0.0), 0.999)
        if k <= tail_from:
            # A narrow block is at least as accurate as a wide one, and while
            # a request verifies wide rounds its narrow rate is not updated.
            return self.expected_tokens(max(p, wide), k)
        p = wide
        q = min(max(self.tail_rate(req_id), 0.0), 0.999)
        tail = sum(q**j for j in range(1, k - tail_from + 1))
        return self.expected_tokens(p, tail_from) + p**tail_from * tail

    def select_by_acceptance(self, req_ids: list[str], cap: int) -> int:
        """The depth (a captured count, at most ``cap``, the load width) that
        maximises the batch's expected tokens per unit step cost. Keeps the
        current depth unless another beats it by the hysteresis margin."""
        cfg = self.config
        if cfg.accept_step_cost is not None:
            # 8-card fork: the step's modelled time at its own request count,
            # and no depth whose rows pass accept.max_rows.
            n = len(req_ids)
            candidates = [
                (k, cfg.step_cost(k, n))
                for k in cfg.allowed
                if k <= cap
                and (not cfg.accept_max_rows or n * (k + 1) <= cfg.accept_max_rows)
            ]
        else:
            table = (
                cfg.accept_costs_multi
                if len(req_ids) > 1 and cfg.accept_costs_multi
                else cfg.accept_costs
            )
            candidates = [(k, cost) for k, cost in zip(cfg.allowed, table) if k <= cap]
        if not candidates or not req_ids:
            return cap
        scores = {
            k: sum(self.expected_request_tokens(r, k) for r in req_ids) / cost
            for k, cost in candidates
        }
        best = max(scores, key=lambda k: (scores[k], -k))
        # Hysteresis against the depth these requests last ran at (only when
        # they agree on one; a request's own history, never another's).
        lasts = {self._accept_last.get(r) for r in req_ids}
        last = lasts.pop() if len(lasts) == 1 else None
        if (
            last is not None
            and last in scores
            and last != best
            and scores[best] <= scores[last] * (1.0 + cfg.accept_hysteresis)
        ):
            best = last
        tail_from = cfg.accept_tail_from
        if tail_from and last is not None and (best > tail_from) != (last > tail_from):
            # Crossing tail_from: only after the dwell, else the best depth on
            # the side these requests are on.
            if min(self._tail_rounds.get(r, 0) for r in req_ids) < cfg.accept_tail_dwell:
                side = [k for k in scores if (k > tail_from) == (last > tail_from)]
                best = max(side, key=lambda k: (scores[k], -k)) if side else best
            if (best > tail_from) != (last > tail_from):
                for r in req_ids:
                    self._tail_rounds[r] = 0
        for r in req_ids:
            self._accept_last[r] = best
        return best

    # ------------------------------------------------------------------ policy

    def snap(self, k: int) -> int:
        """Round ``k`` down to the nearest draft count that has a CUDA graph."""
        best = self.config.allowed[0]
        for value in self.config.allowed:
            if value > k:
                break
            best = value
        return best

    # ----------------------------------------------------------------- logging

    def record_choice(self, k: int) -> None:
        self._k_counts[k] = self._k_counts.get(k, 0) + 1
        self._steps_since_log += 1

    def maybe_log(self) -> None:
        interval = self.config.log_interval
        if not interval or self._steps_since_log < interval:
            return
        total = sum(self._k_counts.values()) or 1
        hist = " ".join(
            f"k={k}:{n}({100 * n / total:.0f}%)"
            for k, n in sorted(self._k_counts.items())
        )
        mean_k = sum(k * n for k, n in self._k_counts.items()) / total
        if self.config.accept:
            logger.info(
                "Adaptive SD: %d steps, mean k=%.2f, per-draft acceptance "
                "observed=%.3f (prior %.2f), %s",
                total,
                mean_k,
                self.observed_acceptance(),
                self.accept_prior(),
                hist,
            )
        else:
            logger.info("Adaptive SD: %d steps, mean k=%.2f, %s", total, mean_k, hist)
        self._k_counts.clear()
        self._steps_since_log = 0


# ----------------------------------------------------------------- settings


def config_of(vllm_config: Any) -> AdaptiveKConfig | None:
    """The validated adaptive-k settings of ``vllm_config``, or None when
    load-adaptive depth is off (no ``adaptive_k`` setting, or no speculative
    decoding)."""
    from vllm_sm80.config import section

    raw = section(vllm_config).get("adaptive_k")
    spec = getattr(vllm_config, "speculative_config", None)
    if raw is None or spec is None:
        return None
    return AdaptiveKConfig.from_dict(raw, spec.num_speculative_tokens)


def check_settings(vllm_config: Any) -> None:
    """Refuse adaptive_k beside another per-step width rule, validate it, and
    drop it under data parallelism (the fork platform's
    ``apply_config_platform_defaults``, before upstream's own data-parallel
    check of dynamic speculative decoding)."""
    from vllm_sm80.config import SECTION, section

    if section(vllm_config).get("adaptive_k") is None:
        return
    spec = vllm_config.speculative_config
    if spec is None:
        raise ValueError("adaptive_k needs speculative decoding (--speculative-config)")
    if spec.uses_dynamic_speculative_decoding():
        raise ValueError(
            "adaptive_k and num_speculative_tokens_per_batch_size both "
            "choose the per-step draft count; enable only one."
        )
    if spec.enable_adaptive_verification:
        raise ValueError(
            "adaptive_k (host-side) and enable_adaptive_verification "
            "(device-side) both size the verification budget; enable "
            "only one."
        )
    config_of(vllm_config)  # raises on invalid settings
    if vllm_config.parallel_config.data_parallel_size > 1:
        logger.warning_once(
            "Load-adaptive speculative decoding is not supported "
            "with data parallelism because data-parallel ranks can select "
            "different speculative-token counts, causing DP divergence "
            "and deadlocks. Disabling adaptive_k and falling back to "
            "static num_speculative_tokens=%d.",
            spec.num_speculative_tokens,
        )
        settings = dict(section(vllm_config))
        del settings["adaptive_k"]
        vllm_config.additional_config = {
            **vllm_config.additional_config,
            SECTION: settings,
        }


def adaptive_k_decode_tiers(
    vllm_config: Any, default_max_graph_size: int
) -> tuple[int, list[tuple[int, int]]] | None:
    """``(max_cudagraph_capture_size, decode_tiers)`` for
    ``VllmConfig._set_cudagraph_sizes`` under load-adaptive depth, or None.

    Each draft count is verified only up to its request count, and the widest
    batch runs at the last (configured) depth, so the graph ceiling is sized
    from that depth. This keeps the mixed graph set of the configured depth
    unchanged."""
    config = config_of(vllm_config)
    if config is None:
        return None
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    base_query_len = config.by_load[-1] + 1
    max_cudagraph_capture_size = min(
        max_num_seqs * base_query_len * 2, default_max_graph_size
    )
    decode_tiers = [
        (k + 1, tier_max_reqs)
        for k in config.allowed
        if (tier_max_reqs := config.max_reqs_for(k, max_num_seqs)) > 0
    ]
    return max_cudagraph_capture_size, decode_tiers
