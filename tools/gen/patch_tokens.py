#!/usr/bin/env python3
"""Add the collision-free copy order to the owner sum of ce_ring_all_reduce.py (the 8-card checkout's
patched copy, which already carries the prefill timeline marks): VLLM_CMP_CE_TOKENS=1.

Usage: patch_tokens.py SRC DST
"""
import sys

t = open(sys.argv[1]).read()


def sub(text, old, new):
    assert text.count(old) == 1, (old[:60], text.count(old))
    return text.replace(old, new)


t = sub(t, '''def flag_bytes(world: int) -> int:
    # Ring: one flag per step plus its ready flag. Owner sum (round_once_ops):
    # the same step flags (reduce-scatter, then all-gather, indexed by the
    # sender's offset) plus one ready flag per receiver, after the ring's.
    return (_ready_slot(world) + world) * FLAG_STRIDE_BYTES
''', '''def flag_bytes(world: int) -> int:
    # Ring: one flag per step plus its ready flag. Owner sum (round_once_ops):
    # the same step flags (reduce-scatter, then all-gather, indexed by the
    # sender's offset) plus one ready flag per receiver, after the ring's.
    # 8-card fork: then one token flag per owner-sum copy after a rank's first.
    return (_ready_slot(world) + world + 2 * world - 3) * FLAG_STRIDE_BYTES


# 8-card fork, VLLM_CMP_CE_TOKENS=1: the owner sum's copies in a collision-free order (after
# darkmaniac7's change to the GNmac recipe's owner sum, cmp.wiki, 2026-11-09). A rank makes
# 2 (world - 1) copies per sum, numbered n = 0 ..: its shards to ranks +1, +2, ..., then its
# summed shard to the same ranks. Into any destination the copies arrive in that same numbering
# (copy n comes from the rank n mod (world - 1) + 1 before it), so two ranks that drift apart send
# into one destination at once and share its link. With tokens, a rank's copy n waits until the
# copy n - 1 into the same destination has completed: its sender then stores the sum's epoch into
# this rank's token flag n. Same data, same sums bit for bit; only the copies' order in time and
# the flag traffic change.
_TOKENS = os.environ.get("VLLM_CMP_CE_TOKENS", "0") == "1"


def _token_flag(world: int, n: int) -> int:
    """Byte offset, in a rank's flag block, of the token of its copy ``n`` (1 .. 2 world - 3)."""
    return (_ready_slot(world) + world + n - 1) * FLAG_STRIDE_BYTES


def _token_target(world: int, sender: int, n: int) -> int:
    """The rank whose copy ``n`` follows ``sender``'s copy ``n - 1`` into the same destination."""
    return (sender - 1) % world if n % (world - 1) else (sender - 2) % world
''')
t = sub(t, '''    for i, q in enumerate(peers):
        k = _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, inp + q * shard_bytes, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
        if mark:
            mark(f"out{i}")
''', '''    tokens = _TOKENS
    for i, q in enumerate(peers):
        k = _slot_index(world, rank, q)
        if tokens and i:
            yield from backend.wait_flag(flags[rank] + _token_flag(world, i), epoch)
        backend.copy(scratch[q] + k * slot_bytes, inp + q * shard_bytes, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
        if tokens:
            backend.set_flag(
                flags[_token_target(world, rank, i + 1)] + _token_flag(world, i + 1), epoch)
        if mark:
            mark(f"out{i}")
''')
t = sub(t, '''    for i, q in enumerate(peers):
        k = gather + _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, mine, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
        if mark:
            mark(f"gout{i}")
''', '''    for i, q in enumerate(peers):
        k = gather + _slot_index(world, rank, q)
        n = gather + i
        if tokens:
            yield from backend.wait_flag(flags[rank] + _token_flag(world, n), epoch)
        backend.copy(scratch[q] + k * slot_bytes, mine, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
        if tokens and n + 1 <= 2 * world - 3:
            backend.set_flag(
                flags[_token_target(world, rank, n + 1)] + _token_flag(world, n + 1), epoch)
        if mark:
            mark(f"gout{i}")
''')
open(sys.argv[2], "w").write(t)
print("ok")
