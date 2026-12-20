#!/usr/bin/env python3
"""Assemble & verify `${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-hybrid-hyb6mx-34t3-fp8`.

Combines (zero weight copies, container-path symlinks only):
  - 6 untouched native 4.25 bpw MXFP4 prose-anchor routed-expert layers
    (`L09, L24, L25, L26, L28, L29` -> 6 * 2,304 = 13,824 `.weight`/`.scale` tensors)
    from `/models/DeepSeek-V4.1-Flash-1017-engram` (`Mxfp4MoEMethod` -> `MarlinExperts` on sm_80)
  - 34 uniform 3.00 bpw FITQ 1.0 SyAv `t3` (`Codebook = 5`) routed-expert layers
    (`L00..08, L10..23, L27, L30..39` -> 34 * 4,608 = 156,672 tensors)
    from `/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw/shards/Lxx-fitq-t3.safetensors`
  - 1,617 exact FP8/BF16 non-routed tensors (`attn.*`, `shared_experts.*`, `compressor.*`,
    `head`, `embed`, `vision.*`, `mtp.*` non-routed) from `/models/DeepSeek-V4.1-Flash-1017-engram`
  - 4,608 3-layer DSpark MTP speculative draft routed-expert tensors (`mtp.0..2.ffn.experts.*`)
    from `/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/model-0004{2,3}-of-00043.safetensors`

Zero GPU required (`CUDA_VISIBLE_DEVICES=""`). Preserves `all40-t3` (`DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8`) untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

FITQ_MAGIC = 0x46495451  # "FITQ" (.a4nx scalar I32)
LAYER_EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")
MXFP4_EXPERT_KEY_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(weight|scale)$")
DEFAULT_MXFP4_LAYERS = (9, 24, 25, 26, 28, 29)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> tuple[dict, int, int]:
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        hdr_len = struct.unpack("<Q", prefix)[0]
        header = json.loads(f.read(hdr_len))
    return header, 8 + hdr_len, size


def verify_fitq_shard(shard_path: Path, layer_idx: int, expected_bytes: int | None) -> list[str]:
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing FITQ shard for L{layer_idx:02d}: {shard_path}")
    actual_bytes = shard_path.stat().st_size
    if expected_bytes is not None and actual_bytes != expected_bytes:
        raise ValueError(
            f"Size mismatch on {shard_path.name}: got {actual_bytes}, expected {expected_bytes}"
        )
    header, data_start, _ = read_safetensors_header(shard_path)
    keys = sorted(k for k in header if k != "__metadata__")
    expected_prefix = f"layers.{layer_idx}.ffn.experts."
    if len(keys) != 384 * 3 * 4:
        raise ValueError(
            f"{shard_path.name}: expected {384 * 3 * 4} tensors, got {len(keys)}"
        )
    a4nx_offsets: list[int] = []
    for k in keys:
        if not k.startswith(expected_prefix):
            raise ValueError(f"{shard_path.name}: unexpected tensor key {k}")
        if k.endswith(".a4nx"):
            entry = header[k]
            if entry["dtype"] != "I32" or entry["shape"] != []:
                raise ValueError(f"{shard_path.name}: invalid .a4nx entry {k}: {entry}")
            a4nx_offsets.append(data_start + entry["data_offsets"][0])
    if len(a4nx_offsets) != 384 * 3:
        raise ValueError(f"{shard_path.name}: expected 1152 .a4nx markers, got {len(a4nx_offsets)}")
    with shard_path.open("rb") as f:
        for off in (a4nx_offsets[0], a4nx_offsets[len(a4nx_offsets) // 2], a4nx_offsets[-1]):
            f.seek(off)
            val = struct.unpack("<I", f.read(4))[0]
            if val != FITQ_MAGIC:
                raise ValueError(
                    f"{shard_path.name}: corrupt .a4nx magic 0x{val:08X} != 0x{FITQ_MAGIC:08X}"
                )
    return keys


def main() -> None:
    models_root = os.environ.get("MODELS_ROOT", "./models")
    fitq_default = os.environ.get(
        "FITQ_SHARDS_HOST",
        "/mnt/nvme_data/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw",
    )
    ap = argparse.ArgumentParser(
        description="Zero-copy hybrid hyb6mx-34t3 (6x MXFP4 + 34x FITQ 3.0bpw + exact FP8) assembler."
    )
    ap.add_argument(
        "--fitq-host-dir",
        default=fitq_default,
    )
    ap.add_argument(
        "--fitq-container-dir",
        default="/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw",
    )
    ap.add_argument(
        "--official-host-dir",
        default=f"{models_root}/DeepSeek-V4.1-Flash-1017",
    )
    ap.add_argument(
        "--official-container-dir",
        default="/models/DeepSeek-V4.1-Flash-1017-engram",
    )
    ap.add_argument(
        "--ref-hybrid-dir",
        default=f"{models_root}/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8",
    )
    ap.add_argument(
        "--out-dir",
        default=f"{models_root}/DeepSeek-V4.1-Flash-1017-hybrid-hyb6mx-34t3-fp8",
    )
    ap.add_argument(
        "--mxfp4-layers",
        default="9,24,25,26,28,29",
        help="Comma-separated target layer indices to keep in untouched native 4.25bpw MXFP4.",
    )
    args = ap.parse_args()

    mxfp4_layers = sorted({int(x.strip()) for x in args.mxfp4_layers.split(",") if x.strip()})
    mxfp4_set = set(mxfp4_layers)
    fitq_layers = [l for l in range(40) if l not in mxfp4_set]
    assert len(mxfp4_layers) + len(fitq_layers) == 40

    fitq_host = Path(args.fitq_host_dir).resolve()
    off_host = Path(args.official_host_dir).resolve()
    ref_dir = Path(args.ref_hybrid_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    manifest_path = fitq_host / "manifest.json"
    fitq_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sizes: dict[str, int] = {}
    for item in fitq_manifest.get("shards", fitq_manifest.get("files", [])):
        if isinstance(item, dict) and "file" in item and "bytes" in item:
            expected_sizes[Path(item["file"]).name] = int(item["bytes"])

    # 1. Verify the 34 FITQ 3.00 bpw shards
    fitq_weight_map: dict[str, str] = {}
    fitq_total_bytes = 0
    for layer_idx in fitq_layers:
        shard_name = f"L{layer_idx:02d}-fitq-t3.safetensors"
        shard_path = fitq_host / "shards" / shard_name
        keys = verify_fitq_shard(shard_path, layer_idx, expected_sizes.get(shard_name))
        fitq_total_bytes += shard_path.stat().st_size
        for k in keys:
            fitq_weight_map[k] = shard_name

    assert len(fitq_weight_map) == len(fitq_layers) * 384 * 3 * 4

    # 2. Verify the 6 native MXFP4 layers directly against official safetensors headers
    off_index = json.loads((off_host / "model.safetensors.index.json").read_text(encoding="utf-8"))
    off_wm: dict[str, str] = off_index["weight_map"]
    mxfp4_weight_map: dict[str, str] = {}
    mxfp4_shards_to_check: set[str] = set()
    for k, fname in off_wm.items():
        m = LAYER_EXPERT_RE.match(k)
        if m and int(m.group(1)) in mxfp4_set:
            if not MXFP4_EXPERT_KEY_RE.match(k):
                raise ValueError(f"Unexpected official MXFP4 expert tensor key: {k}")
            mxfp4_weight_map[k] = fname
            mxfp4_shards_to_check.add(fname)

    assert len(mxfp4_weight_map) == len(mxfp4_layers) * 384 * 3 * 2, (
        f"Expected {len(mxfp4_layers) * 2304} MXFP4 expert tensors, got {len(mxfp4_weight_map)}"
    )
    mxfp4_total_bytes = 0
    hdr_cache: dict[str, dict] = {}
    for sname in sorted(mxfp4_shards_to_check):
        spath = off_host / sname
        if not spath.is_file():
            raise FileNotFoundError(f"Missing official MXFP4 shard: {spath}")
        hdr, _, _ = read_safetensors_header(spath)
        hdr_cache[sname] = hdr
    for k, sname in mxfp4_weight_map.items():
        if k not in hdr_cache[sname]:
            raise ValueError(f"Official shard {sname} missing expected key {k}")
        offs = hdr_cache[sname][k]["data_offsets"]
        mxfp4_total_bytes += int(offs[1]) - int(offs[0])

    print(
        f"[assemble_hyb6mx_34t3] Verified {len(mxfp4_layers)} native MXFP4 layers {mxfp4_layers} "
        f"({len(mxfp4_weight_map)} tensors, {mxfp4_total_bytes / (1024**3):.2f} GiB) + "
        f"{len(fitq_layers)} FITQ-3.0bpw t3 layers ({len(fitq_weight_map)} tensors, "
        f"{fitq_total_bytes / (1024**3):.2f} GiB)"
    )

    # 3. Merge with exact FP8/BF16 non-routed + DSpark MTP draft tensors from ref_dir
    ref_index = json.loads((ref_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ref_wm: dict[str, str] = ref_index["weight_map"]
    kept_wm: dict[str, str] = {}
    for k, fname in ref_wm.items():
        if LAYER_EXPERT_RE.match(k):
            continue
        kept_wm[k] = fname

    assert len(kept_wm) == 1617 + 4608, len(kept_wm)
    merged_wm = dict(sorted({**kept_wm, **fitq_weight_map, **mxfp4_weight_map}.items()))
    assert len(merged_wm) == len(kept_wm) + len(fitq_weight_map) + len(mxfp4_weight_map)

    # 4. Populate output directory cleanly
    out_dir.mkdir(parents=True, exist_ok=True)
    needed_shard_names = set(merged_wm.values())
    for existing in out_dir.glob("*.safetensors"):
        if existing.name not in needed_shard_names or existing.is_symlink():
            existing.unlink()

    skip_copy = {"config.json", "hybrid-build.json", "model.safetensors.index.json"}
    for item in sorted(ref_dir.iterdir()):
        if item.name in skip_copy or item.name.endswith(".safetensors"):
            continue
        dst = out_dir / item.name
        if item.is_symlink():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(os.readlink(item), dst)
        elif item.is_file():
            shutil.copy2(item, dst)

    ref_links = {
        p.name: os.readlink(p)
        for p in ref_dir.glob("*.safetensors")
        if p.is_symlink()
    }
    linked_files: list[str] = []
    for fname in sorted(needed_shard_names):
        dst = out_dir / fname
        if fname.endswith("-fitq-t3.safetensors"):
            target = f"{args.fitq_container_dir}/shards/{fname}"
        elif fname.endswith("-of-00048.safetensors"):
            target = f"{args.official_container_dir}/{fname}"
        else:
            target = ref_links[fname]
        os.symlink(target, dst)
        linked_files.append(target)

    # 5. Write index, config.json (routing MXFP4 layers to deepseek_v4_fp8), and hybrid-build.json
    new_index = {
        "metadata": {
            "format": "hybrid-hyb6mx-34t3-fp8",
            "total_size": fitq_total_bytes + mxfp4_total_bytes + 11530714440,
        },
        "weight_map": merged_wm,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    cfg = json.loads((ref_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg["quantization_config"]
    mx_alt = "|".join(str(l) for l in mxfp4_layers)
    mx_rule = {
        "match": f"^layers\\.({mx_alt})\\.ffn\\.experts(\\.|$)",
        "method": "deepseek_v4_fp8",
    }
    old_rules = [
        r for r in qcfg["module_quantization"]["rules"]
        if not (r.get("method") == "deepseek_v4_fp8" and "\\.ffn\\.experts" in r.get("match", ""))
    ]
    qcfg["module_quantization"]["rules"] = [mx_rule] + old_rules
    qcfg["source_expert_layers"] = mxfp4_layers
    eff_bpw = round((len(mxfp4_layers) * 4.25 + len(fitq_layers) * 3.00) / 40.0, 4)
    qcfg["fitq_export"] = {
        "preset": "hyb6mx-34t3",
        "repo_t3": "Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw",
        "repo_mxfp4": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "format": "FITQ 1.0 SyAv (34x t3 3.00bpw) + Native MXFP4 (6x 4.25bpw)",
        "codebook": "SyAv (5) + Native MXFP4",
        "avg_bits": eff_bpw,
        "native_mxfp4_layers": mxfp4_layers,
        "fitq_t3_layers": fitq_layers,
        "t2p5_layers": [],
        "non_routed": "exact deepseek_v4_fp8 + bf16",
        "dspark_mtp_draft_layers": "mtp.0..2 (4.0 bpw mul1)",
    }
    cfg["quantization_config"] = qcfg
    (out_dir / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )

    build_info = {
        "format": "hybrid-build/2-hyb6mx-34t3",
        "mxfp4_layers": mxfp4_layers,
        "fitq_t3_layers": fitq_layers,
        "effective_routed_bpw": eff_bpw,
        "tensors": {
            "native_mxfp4_routed": len(mxfp4_weight_map),
            "fitq_t3_routed": len(fitq_weight_map),
            "fp8_bf16_non_routed": 1617,
            "dspark_mtp_draft_routed": 4608,
            "total": len(merged_wm),
        },
        "bytes": {
            "native_mxfp4_routed": mxfp4_total_bytes,
            "fitq_t3_routed": fitq_total_bytes,
            "fp8_bf16_non_routed": 11530714440,
        },
        "files": linked_files,
    }
    (out_dir / "hybrid-build.json").write_text(
        json.dumps(build_info, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[assemble_hyb6mx_34t3] SUCCESS -> {out_dir} "
        f"({len(merged_wm)} tensors across {len(linked_files)} symlinks; avg_routed_bpw={eff_bpw:.4f})"
    )


if __name__ == "__main__":
    main()
