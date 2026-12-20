#!/usr/bin/env python3
"""Write patched copies of three plugin files into the 8-card checkout's patches/ tree:

  distributed/ce_ring_all_reduce.py        prefill timeline (VLLM_CMP_PREFILL_PROF=<dir in the container>)
  models/deepseek_v41/sm80_split_reduce.py marks of a split layer call for that timeline
  models/deepseek_v41/sm80_engram.py       VLLM_CMP_ENGRAM_READ_THREADS (default 8, the image's value)

All three are inert without their variable. Usage: patch_pfprof.py IMAGE_PLUGIN_DIR CHECKOUT
"""
import pathlib
import sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2]) / "patches" / "plugin" / "vllm_sm80"


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:60], text.count(old))
    return text.replace(old, new)


# ---------------------------------------------------------------- ce_ring_all_reduce.py
p = "distributed/ce_ring_all_reduce.py"
t = (src / p).read_text()
t = sub(t, "import ctypes\n", "import ctypes\nimport json\nimport os\n")
t = sub(t, "FLAG_STRIDE_BYTES = 128\n", '''FLAG_STRIDE_BYTES = 128


class _Profile:
    """8-card fork, diagnostic (VLLM_CMP_PREFILL_PROF=<dir>): a CUDA-event timeline of the
    owner sums and of the split prefill layers, one JSON line per sum or layer call in
    <dir>/pf-<pid>.jsonl; times are ms since this process's first mark."""

    def __init__(self, directory: str):
        self.file = open(os.path.join(directory, f"pf-{os.getpid()}.jsonl"), "a", buffering=1 << 16)
        self.epoch = None
        self.pending: list = []
        self.left = int(os.environ.get("VLLM_CMP_PREFILL_PROF_MAX", "400000"))

    def mark(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream())
        if self.epoch is None:
            self.epoch = event
        return event

    def add(self, record: dict, marks: list) -> None:
        if self.left <= 0:
            return
        self.pending.append((record, marks))
        done = 0
        for rec, evs in self.pending:
            if not all(e.query() for _, e in evs):
                break
            rec["t"] = {name: round(self.epoch.elapsed_time(e), 4) for name, e in evs}
            self.file.write(json.dumps(rec) + "\\n")
            done += 1
        if done:
            del self.pending[:done]
            self.left -= done
            self.file.flush()


_PROFILE: _Profile | None = None
_PROFILE_READ = False


def profile() -> _Profile | None:
    global _PROFILE, _PROFILE_READ
    if not _PROFILE_READ:
        _PROFILE_READ = True
        directory = os.environ.get("VLLM_CMP_PREFILL_PROF", "")
        if directory:
            os.makedirs(directory, exist_ok=True)
            _PROFILE = _Profile(directory)
    return _PROFILE
''')
old_ops = '''    ready0 = (_ready_slot(world) + 1) * FLAG_STRIDE_BYTES
    peers = [(rank + o) % world for o in range(1, world)]
    for q in peers:  # my slots in q's buffer: q has freed them
        backend.set_flag(flags[q] + ready0 + _slot_index(world, q, rank) * FLAG_STRIDE_BYTES, epoch)
    for q in peers:
        yield from backend.wait_flag(
            flags[rank] + ready0 + _slot_index(world, rank, q) * FLAG_STRIDE_BYTES, epoch)
    for q in peers:
        k = _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, inp + q * shard_bytes, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
    parts = []
    for s in range(world):
        if s == rank:
            parts.append(inp + rank * shard_bytes)
            continue
        k = _slot_index(world, s, rank)
        yield from backend.wait_flag(flags[rank] + k * FLAG_STRIDE_BYTES, epoch)
        parts.append(scratch[rank] + k * slot_bytes)
    mine = out + rank * shard_bytes
    backend.sum_round(mine, parts, shard_numel, dtype)
    gather = world - 1
    for q in peers:
        k = gather + _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, mine, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
    for s in peers:
        k = gather + _slot_index(world, s, rank)
        yield from backend.wait_flag(flags[rank] + k * FLAG_STRIDE_BYTES, epoch)
        backend.copy(out + s * shard_bytes, scratch[rank] + k * slot_bytes, shard_bytes)
'''
new_ops = '''    mark = getattr(backend, "mark", None)  # the prefill timeline (profile()), else None
    ready0 = (_ready_slot(world) + 1) * FLAG_STRIDE_BYTES
    peers = [(rank + o) % world for o in range(1, world)]
    if mark:
        mark("start")
    for q in peers:  # my slots in q's buffer: q has freed them
        backend.set_flag(flags[q] + ready0 + _slot_index(world, q, rank) * FLAG_STRIDE_BYTES, epoch)
    for q in peers:
        yield from backend.wait_flag(
            flags[rank] + ready0 + _slot_index(world, rank, q) * FLAG_STRIDE_BYTES, epoch)
    if mark:
        mark("ready")
    for i, q in enumerate(peers):
        k = _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, inp + q * shard_bytes, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
        if mark:
            mark(f"out{i}")
    parts = []
    for s in range(world):
        if s == rank:
            parts.append(inp + rank * shard_bytes)
            continue
        k = _slot_index(world, s, rank)
        yield from backend.wait_flag(flags[rank] + k * FLAG_STRIDE_BYTES, epoch)
        parts.append(scratch[rank] + k * slot_bytes)
        if mark:
            mark(f"in{len(parts) - 1}")
    mine = out + rank * shard_bytes
    backend.sum_round(mine, parts, shard_numel, dtype)
    if mark:
        mark("sum")
    gather = world - 1
    for i, q in enumerate(peers):
        k = gather + _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, mine, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
        if mark:
            mark(f"gout{i}")
    for i, s in enumerate(peers):
        k = gather + _slot_index(world, s, rank)
        yield from backend.wait_flag(flags[rank] + k * FLAG_STRIDE_BYTES, epoch)
        if mark:
            mark(f"gin{i}")
        backend.copy(out + s * shard_bytes, scratch[rank] + k * slot_bytes, shard_bytes)
    if mark:
        mark("done")
'''
t = sub(t, old_ops, new_ops)
old_run = '''        backend = DeviceBackend(self._memcpy, self._kernels, error_buffer(t.device))
        for _ in ops(backend, self.world, self.rank, self.epoch, t.data_ptr(), out.data_ptr(),
                     shard_numel * t.element_size(), shard_numel, t.dtype,
                     self.scratch, self.flags, self.slot_bytes):
            raise RuntimeError("a device wait yielded")
        return out
'''
new_run = '''        backend = DeviceBackend(self._memcpy, self._kernels, error_buffer(t.device))
        prof = profile()
        if prof is not None:
            marks: list = []
            backend.mark = lambda name: marks.append((name, prof.mark()))
        for _ in ops(backend, self.world, self.rank, self.epoch, t.data_ptr(), out.data_ptr(),
                     shard_numel * t.element_size(), shard_numel, t.dtype,
                     self.scratch, self.flags, self.slot_bytes):
            raise RuntimeError("a device wait yielded")
        if prof is not None and marks:
            prof.add({"kind": "sum", "op": ops.__name__, "rank": self.rank, "epoch": self.epoch,
                      "bytes": t.numel() * t.element_size(), "dtype": str(t.dtype)}, marks)
        return out
'''
t = sub(t, old_run, new_run)
(dst / p).parent.mkdir(parents=True, exist_ok=True)
(dst / p).write_text(t)

# ---------------------------------------------------------------- sm80_split_reduce.py
p = "models/deepseek_v41/sm80_split_reduce.py"
t = (src / p).read_text()
t = sub(t, "from vllm_sm80 import capture\n", "from vllm_sm80 import capture\nfrom vllm_sm80.distributed import ce_ring_all_reduce\n")
old_body = '''    attn, ffn, ops = layer.attn, layer.ffn, layer._mhc_ops
    attn_out = attn.attend(positions, x)
    halves = (slice(0, cut), slice(cut, attn_out.shape[0]))
    side = side_stream(attn_out.device)
    # wo_b(B) is issued before wo_b(A)'s sum is awaited: it runs beside it.
    wo_b = [side.issue(attn.reduce_wo_b, attn.wo_b_partial(attn_out[h])) for h in halves]
    mixes = layer._mixes(False)
    moe: list[_Pending] = []
    mhc: list[tuple[torch.Tensor, ...]] = []
    for h, attn_sum in zip(halves, wo_b):
        res_h, post_h, comb_h, x_h, pre_h, _ = ops.mhc_fused_post_pre_delayed(
            attn_sum.wait(),
'''
new_body = '''    attn, ffn, ops = layer.attn, layer.ffn, layer._mhc_ops
    # 8-card fork, diagnostic: the prefill timeline (VLLM_CMP_PREFILL_PROF), else no marks.
    prof = ce_ring_all_reduce.profile()
    marks: list = []

    def mark(name: str) -> None:
        if prof is not None:
            marks.append((name, prof.mark()))

    mark("t0")
    attn_out = attn.attend(positions, x)
    mark("attend")
    halves = (slice(0, cut), slice(cut, attn_out.shape[0]))
    side = side_stream(attn_out.device)
    # wo_b(B) is issued before wo_b(A)'s sum is awaited: it runs beside it.
    wo_b = []
    for i, h in enumerate(halves):
        partial = attn.wo_b_partial(attn_out[h])
        mark(f"wo_b{i}")
        wo_b.append(side.issue(attn.reduce_wo_b, partial))
    mixes = layer._mixes(False)
    moe: list[_Pending] = []
    mhc: list[tuple[torch.Tensor, ...]] = []
    for i, (h, attn_sum) in enumerate(zip(halves, wo_b)):
        attn_summed = attn_sum.wait()
        mark(f"wsum{i}")
        res_h, post_h, comb_h, x_h, pre_h, _ = ops.mhc_fused_post_pre_delayed(
            attn_summed,
'''
t = sub(t, old_body, new_body)
old_tail = '''        ids = None if input_ids is None else input_ids[h]
        moe.append(side.issue(ffn.reduce, ffn.forward_partial(x_h, ids)))
        mhc.append((res_h, post_h, comb_h, pre_h))
    out = torch.cat([m.wait() for m in moe])
    residual, post_mix, res_mix, ffn_pre = (torch.cat(parts) for parts in zip(*mhc))
    return out, residual, post_mix, res_mix, ffn_pre
'''
new_tail = '''        mark(f"mhc{i}")
        ids = None if input_ids is None else input_ids[h]
        ffn_partial = ffn.forward_partial(x_h, ids)
        mark(f"ffn{i}")
        moe.append(side.issue(ffn.reduce, ffn_partial))
        mhc.append((res_h, post_h, comb_h, pre_h))
    outs = [m.wait() for m in moe]
    mark("msum")
    out = torch.cat(outs)
    residual, post_mix, res_mix, ffn_pre = (torch.cat(parts) for parts in zip(*mhc))
    mark("end")
    if prof is not None:
        prof.add({"kind": "layer", "layer": int(getattr(attn, "layer_id", -1)),
                  "rows": int(x.shape[0]), "cut": int(cut)}, marks)
    return out, residual, post_mix, res_mix, ffn_pre
'''
t = sub(t, old_tail, new_tail)
(dst / p).parent.mkdir(parents=True, exist_ok=True)
(dst / p).write_text(t)

# ---------------------------------------------------------------- sm80_engram.py
p = "models/deepseek_v41/sm80_engram.py"
t = (src / p).read_text()
t = sub(t, "READ_THREADS = 8\n",
        "# 8-card fork: VLLM_CMP_ENGRAM_READ_THREADS overrides the image's 8.\n"
        'READ_THREADS = int(os.environ.get("VLLM_CMP_ENGRAM_READ_THREADS", "8"))\n')
(dst / p).write_text(t)
print("patched:", ", ".join(sorted(str(f.relative_to(dst)) for f in dst.rglob("*.py"))))
