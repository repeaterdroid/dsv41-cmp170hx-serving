#!/usr/bin/env python3
"""Host simulation of the owner sum (round_once_ops) of a patched ce_ring_all_reduce.py, with and
without the token order: random interleavings of the ranks' streams, several sums in a row.

Checks: every rank ends with the FP32 sum in rank order (emulate_owner); no interleaving stalls;
with tokens, a copy into a destination never starts before the previous copy into it has ended
(logical time: every stream has a clock, a copy takes a random time, a wait ends at the flag's time).

  sim_tokens.py PATH_TO_ce_ring_all_reduce.py
"""
import importlib.util
import os
import random
import sys

import numpy as np
import torch


def load(path, tokens):
    os.environ["VLLM_CMP_CE_TOKENS"] = "1" if tokens else "0"
    spec = importlib.util.spec_from_file_location(f"ce_ring_{int(tokens)}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Mem:
    """Flat fake memory: regions of bytes at made-up addresses."""

    def __init__(self):
        self.regions = []   # (base, np.uint8 array)
        self.next = 1 << 20

    def alloc(self, nbytes):
        base = self.next
        self.next += (nbytes + (1 << 20)) // (1 << 20) * (1 << 20) + (1 << 20)
        self.regions.append((base, np.zeros(nbytes, np.uint8)))
        return base

    def view(self, addr, nbytes):
        for base, arr in self.regions:
            if base <= addr and addr + nbytes <= base + len(arr):
                return arr[addr - base: addr - base + nbytes]
        raise KeyError(hex(addr))


class Backend:
    """One rank's stream in logical time: operations run in order, each at the stream's clock; a
    copy takes a random time; a satisfied wait moves the clock to the time the flag was stored."""

    def __init__(self, mem, rank, world, sim, start):
        self.mem, self.rank, self.world, self.sim, self.clock = mem, rank, world, sim, start

    def _dest_rank(self, addr):
        for r, (lo, hi) in enumerate(self.sim.scratch_ranges):
            if lo <= addr < hi:
                return r
        return None

    def copy(self, dst, src, nbytes):
        self.mem.view(dst, nbytes)[:] = self.mem.view(src, nbytes)
        d = self._dest_rank(dst)
        if d is not None and d != self.rank:
            begin = self.clock
            self.clock += random.uniform(0.8, 1.6)
            self.sim.copies.append((self.rank, d, begin, self.clock))

    def set_flag(self, ptr, value):
        self.mem.view(ptr, 4).view(np.uint32)[0] = value
        self.sim.flag_time[ptr] = self.clock

    def wait_flag(self, ptr, value):
        while self.mem.view(ptr, 4).view(np.uint32)[0] < value:
            yield
        self.clock = max(self.clock, self.sim.flag_time.get(ptr, 0.0))

    def sum_round(self, dst, parts, n, dtype):
        acc = self.mem.view(parts[0], 4 * n).view(np.float32).copy()
        for p in parts[1:]:
            acc = acc + self.mem.view(p, 4 * n).view(np.float32)
        self.mem.view(dst, 4 * n).view(np.float32)[:] = acc
        self.clock += 0.05


class Sim:
    pass


def run(mod, world, numel_per_shard, sums, seed):
    random.seed(seed)
    rng = np.random.default_rng(seed)
    mem, sim = Mem(), Sim()
    shard_bytes = 4 * numel_per_shard
    slot_bytes = -(-shard_bytes // mod.SCRATCH_ALIGN) * mod.SCRATCH_ALIGN
    steps = 2 * (world - 1)
    scratch = [mem.alloc(slot_bytes * steps) for _ in range(world)]
    sim.scratch_ranges = [(s, s + slot_bytes * steps) for s in scratch]
    flags = [mem.alloc(mod.flag_bytes(world)) for _ in range(world)]
    worst = 0
    clocks = [0.0] * world
    for epoch in range(1, sums + 1):
        sim.copies, sim.flag_time = [], {}
        inputs = [rng.standard_normal(world * numel_per_shard).astype(np.float32) for _ in range(world)]
        inp = [mem.alloc(world * shard_bytes) for _ in range(world)]
        out = [mem.alloc(world * shard_bytes) for _ in range(world)]
        for r in range(world):
            mem.view(inp[r], world * shard_bytes).view(np.float32)[:] = inputs[r]
        # every rank reaches the call at its own time (compute before the sum differs per rank)
        backs = [Backend(mem, r, world, sim, clocks[r] + random.uniform(0.0, 3.0)) for r in range(world)]
        gens = [mod.round_once_ops(backs[r], world, r, epoch, inp[r], out[r], shard_bytes,
                                   numel_per_shard, torch.float32, scratch, flags, slot_bytes)
                for r in range(world)]
        live = set(range(world))
        spins = 0
        while live:
            spins += 1
            if spins > 100000:
                raise RuntimeError(f"stall: world {world} epoch {epoch} seed {seed} live {sorted(live)}")
            r = random.choice(sorted(live))
            try:
                next(gens[r])                 # runs to its next unsatisfied wait
            except StopIteration:
                live.discard(r)
        clocks = [b.clock for b in backs]
        want = mod.emulate_owner([torch.from_numpy(x) for x in inputs]).numpy()
        for r in range(world):
            got = mem.view(out[r], world * shard_bytes).view(np.float32)
            if not np.array_equal(got, want):
                raise RuntimeError(f"wrong sum on rank {r}: world {world} epoch {epoch} seed {seed}")
        # overlaps: a copy into a destination that begins before the previous one into it has ended
        for d in range(world):
            into = sorted((c for c in sim.copies if c[1] == d), key=lambda c: c[2])
            for x, y in zip(into, into[1:]):
                if y[2] < x[3] - 1e-9:
                    worst += 1
    return worst


def main():
    path = sys.argv[1]
    for tokens in (False, True):
        mod = load(path, tokens)
        total = 0
        for world in (2, 3, 4, 8):
            for seed in range(200):
                total += run(mod, world, 64, 5, seed)
        print(f"tokens {'on ' if tokens else 'off'}: all sums correct, no stall; copies that started while the "
              f"previous copy into the same card was still running: {total}")
        if tokens and total:
            raise SystemExit("token order violated")


if __name__ == "__main__":
    main()
