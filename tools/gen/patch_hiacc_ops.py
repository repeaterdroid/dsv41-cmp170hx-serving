#!/usr/bin/env python3
"""Route the EXL3 MoE prefill "try" calls to the hiacc library when VLLM_CMP_MOE_PREFILL_HIACC names it.
Usage: patch_hiacc_ops.py SRC_OPS_PY DST_OPS_PY"""
import sys

t = open(sys.argv[1]).read()


def sub(text, old, new):
    assert text.count(old) == 1, (old[:50], text.count(old))
    return text.replace(old, new)


t = sub(t, "import importlib\n", "import importlib\nimport os\n")
old = '''        op = (
            torch.ops._exl3_C.moe_out_prefill_try_mixed
            if mixed
            else torch.ops._exl3_C.moe_out_prefill_try
        )
'''
new = '''        hiacc = _hiacc_prefill_ops()
        if hiacc:
            op = hiacc[1] if mixed else hiacc[0]
        else:
            op = (
                torch.ops._exl3_C.moe_out_prefill_try_mixed
                if mixed
                else torch.ops._exl3_C.moe_out_prefill_try
            )
'''
t = sub(t, old, new)
old = "def moe_out_prefill_v2(\n"
new = '''# 8-card fork: VLLM_CMP_MOE_PREFILL_HIACC=<path of _exl3_hiacc.abi3.so> sends the calls
# moe_out_prefill_try[_mixed] would take to that library's operators (the same schemas and
# workspace): the expert GEMMs multiply the high FP16 half of each activation only and accumulate
# over K in the tensor core's FP32 accumulator (after darkmaniac7's change to the GNmac recipe).
# Half the tensor-core work; not bit-equal to moe_out_prefill_try. Unset: the image's operators.
_HIACC_PREFILL: tuple | None = None


def _hiacc_prefill_ops() -> tuple:
    global _HIACC_PREFILL
    if _HIACC_PREFILL is None:
        path = os.environ.get("VLLM_CMP_MOE_PREFILL_HIACC", "")
        if not path:
            _HIACC_PREFILL = ()
        else:
            torch.ops.load_library(path)
            ops = torch.ops._exl3_hiacc
            _HIACC_PREFILL = (ops.moe_out_prefill_hiacc, ops.moe_out_prefill_hiacc_mixed)
            logger.info("EXL3 MoE prefill: hiacc operators from %s (VLLM_CMP_MOE_PREFILL_HIACC)", path)
    return _HIACC_PREFILL


def moe_out_prefill_v2(
'''
t = sub(t, old, new)
assert "logger = init_logger(__name__)" in t
open(sys.argv[2], "w").write(t)
print("ok")
