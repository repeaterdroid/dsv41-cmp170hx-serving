#!/usr/bin/env python3
"""8-card fork, decode indexer of the index layers above the candidate source (24, 28, 32, 36): a 64-column
tile that holds no candidate block is not scored (VLLM_CMP_INDEX_SKIP_TILES, default 1).

The kernel scored every visible column and then replaced the scores of the columns outside the candidate blocks
by the mask value. A tile without a candidate block therefore ended as "mask value where visible, -inf beyond":
that is now written without the key loads and the dot products. The stored scores, block maxima and histograms
are the same bit for bit.

Usage: patch_ds_indexskip.py IMAGE_sm80_attn_pipeline.py OUT_sm80_attn_pipeline.py"""
import sys

t = open(sys.argv[1]).read()
NL = chr(10)


def sub(old, new):
    global t
    assert t.count(old) == 1, (old[:70], t.count(old))
    t = t.replace(old, new)


sub("                              SOURCE: tl.constexpr, SEARCH_STEPS: tl.constexpr, B: tl.constexpr):" + NL,
    "                              SOURCE: tl.constexpr, SEARCH_STEPS: tl.constexpr, B: tl.constexpr," + NL +
    "                              SKIP: tl.constexpr):" + NL)
old = (
    "            cols = seg * B + tile * 64 + tl.arange(0, 64)" + NL +
    "            total = tl.full((64,), float('-inf'), tl.float32)" + NL +
    "            if seg * B + tile * 64 < visible:" + NL +
    "                total = score_tile(q, w, req, cache, bt, t, cols, visible," + NL +
    "                    qs, qh, ws, kb, ke, bts, E, H, D, HPR, 64)" + NL +
    "            if MASK:" + NL +
    "                # Candidate IDs are sorted and -1 padded. Binary search the" + NL +
    "                # sorted valid prefix using -1 as +infinity, without a mask spool." + NL +
    "                block = cols // CB" + NL +
    "                lo = tl.full((64,), 0, tl.int32)" + NL +
    "                hi = tl.full((64,), CK, tl.int32)" + NL +
    "                for _ in range(SEARCH_STEPS):" + NL +
    "                    mid = (lo + hi) // 2" + NL +
    "                    value = tl.load(candidates + t * cs + mid, mid < CK, -1)" + NL +
    "                    value = tl.where(value < 0, 2147483647, value)" + NL +
    "                    less = value < block" + NL +
    "                    lo = tl.where(less, mid + 1, lo)" + NL +
    "                    hi = tl.where(less, hi, mid)" + NL +
    "                found = tl.load(candidates + t * cs + lo, lo < CK, -1) == block" + NL +
    "                total = tl.where((cols < visible) & ~found, -3.4028234663852886e38, total)" + NL)
new = (
    "            cols = seg * B + tile * 64 + tl.arange(0, 64)" + NL +
    "            total = tl.full((64,), float('-inf'), tl.float32)" + NL +
    "            if MASK:" + NL +
    "                # Candidate IDs are sorted and -1 padded. Binary search the" + NL +
    "                # sorted valid prefix using -1 as +infinity, without a mask spool." + NL +
    "                block = cols // CB" + NL +
    "                lo = tl.full((64,), 0, tl.int32)" + NL +
    "                hi = tl.full((64,), CK, tl.int32)" + NL +
    "                for _ in range(SEARCH_STEPS):" + NL +
    "                    mid = (lo + hi) // 2" + NL +
    "                    value = tl.load(candidates + t * cs + mid, mid < CK, -1)" + NL +
    "                    value = tl.where(value < 0, 2147483647, value)" + NL +
    "                    less = value < block" + NL +
    "                    lo = tl.where(less, mid + 1, lo)" + NL +
    "                    hi = tl.where(less, hi, mid)" + NL +
    "                found = tl.load(candidates + t * cs + lo, lo < CK, -1) == block" + NL +
    "                if seg * B + tile * 64 < visible:" + NL +
    "                    # 8-card fork (VLLM_CMP_INDEX_SKIP_TILES): a tile without a candidate block ends as" + NL +
    "                    # the mask value on its visible columns whatever they score, so it is not scored." + NL +
    "                    if SKIP and tl.max(found.to(tl.int32), 0) == 0:" + NL +
    "                        total = tl.where(cols < visible, tl.full((64,), -3.4028234663852886e38, tl.float32)," + NL +
    "                                         tl.full((64,), float('-inf'), tl.float32))" + NL +
    "                    else:" + NL +
    "                        total = score_tile(q, w, req, cache, bt, t, cols, visible," + NL +
    "                            qs, qh, ws, kb, ke, bts, E, H, D, HPR, 64)" + NL +
    "                total = tl.where((cols < visible) & ~found, -3.4028234663852886e38, total)" + NL +
    "            elif seg * B + tile * 64 < visible:" + NL +
    "                total = score_tile(q, w, req, cache, bt, t, cols, visible," + NL +
    "                    qs, qh, ws, kb, ke, bts, E, H, D, HPR, 64)" + NL)
sub(old, new)
sub("        cfg.is_candidate_source, cfg.candidate_topk_blocks.bit_length()," + NL +
    "        SEGMENT, num_warps=4, enable_fp_fusion=False)" + NL,
    "        cfg.is_candidate_source, cfg.candidate_topk_blocks.bit_length()," + NL +
    "        SEGMENT, _SKIP_TILES, num_warps=4, enable_fp_fusion=False)" + NL)
sub("from vllm.triton_utils import tl, triton" + NL,
    "from vllm.triton_utils import tl, triton" + NL + NL +
    "# 8-card fork: see _index_score_stats_kernel." + NL +
    'import os as _os' + NL +
    '_SKIP_TILES = _os.environ.get("VLLM_CMP_INDEX_SKIP_TILES", "1") == "1"' + NL)
open(sys.argv[2], "w").write(t)
print("ok")
