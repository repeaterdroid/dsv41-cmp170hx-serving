#!/usr/bin/env python3
"""Generate the hiacc variant of Morrowmake's EXL3 MoE prefill kernel (moe_prefill_try.cu, Apache-2.0)
as a library of its own: moe_prefill_hiacc.cu / .h, operators _exl3_hiacc::moe_out_prefill_hiacc,
moe_out_prefill_hiacc_mixed and moe_workspace_size_prefill_hiacc (the schemas of the _try operators).

hiacc (after darkmaniac7's change to the GNmac recipe, cmp.wiki, 2026-11-09): the expert GEMMs
multiply the high FP16 half of each activation only and accumulate over K in the tensor core's FP32
accumulator, where the original runs a low and a high MMA per k16 step and adds each k16 partial in
FP32. Half the tensor-core work; not bit-equal to moe_out_prefill_try.

  gen_hiacc.py CSRC_EXL3_DIR [--full]

--full: the low halves are also neither computed, stored nor streamed into the GEMM blocks' shared
memory (half the operand traffic); the same results as without it.
"""
import pathlib
import sys

NL = chr(10)
d = pathlib.Path(sys.argv[1])
cu = (d / "moe_prefill_try.cu").read_text()
h = (d / "moe_prefill_try.h").read_text()


def sub(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


cu = sub(cu, NL.join((
    "          float d[4];",
    "          mma(a[j], bg[2], bg[3], zero, d);",
    "          mma(a[j], bg[0], bg[1], d, d);",
    "#pragma unroll",
    "          for (int i = 0; i < 4; ++i) sum[j][g][i] = __fadd_rn(sum[j][g][i], d[i]);",
    "")), NL.join((
    "          // hiacc: the high FP16 operand only, accumulated over K in the MMA's FP32 accumulator.",
    "          mma(a[j], bg[0], bg[1], sum[j][g], sum[j][g]);",
    "")))
if "--full" in sys.argv:
    # The low halves are not used any more: do not compute or store them, and do not stream them
    # into the GEMM blocks' shared memory. The operand rows and the stages keep their layout (the
    # low half's place stays unwritten, and no MMA reads it).
    cu = sub(cu, "      copy16_to(b_dst + stage + 8192, src0 + S::kK, size0);" + NL, "")
    cu = sub(cu, "      copy16_to(b_dst + stage + 12288, src1 + S::kK, size1);" + NL, "")
    cu = sub(cu, "  uint32_t l[4];" + NL, "")
    cu = sub(cu, "    l[q] = pack_halves(__float2half_rn(__fsub_rn(y0, __half2float(h0)))," + NL +
             "                       __float2half_rn(__fsub_rn(y1, __half2float(h1))));" + NL, "")
    cu = sub(cu, "  *reinterpret_cast<uint4*>(lo) = make_uint4(l[0], l[1], l[2], l[3]);" + NL,
             "  (void)lo;" + NL)
    cu = sub(cu, "        out[C::kIntermediate + k] = __float2half_rn(__fsub_rn(y, __half2float(h)));" + NL, "")
for a, b in (("prefill_try", "prefill_hiacc"), ("_exl3_C", "_exl3_hiacc")):
    cu, h = cu.replace(a, b), h.replace(a, b)
(d / "moe_prefill_hiacc.cu").write_text(cu)
(d / "moe_prefill_hiacc.h").write_text(h)
b = (d / "build_standalone.py").read_text()
start = b.index("SOURCES = (")
end = b.index(")" + NL, start) + 2
b = b[:start] + 'SOURCES = ("moe_prefill_hiacc.cu",)' + NL + b[end:]
b = sub(b, 'NAME = "_exl3_C"', 'NAME = "_exl3_hiacc"')
(d / "build_hiacc.py").write_text(b)
print("generated moe_prefill_hiacc.cu, moe_prefill_hiacc.h, build_hiacc.py" + (" (full)" if "--full" in sys.argv else ""))
