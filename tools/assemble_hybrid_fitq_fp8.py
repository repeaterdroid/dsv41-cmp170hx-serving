#!/usr/bin/env python3
"""Assemble & verify `${MODELS_ROOT}/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8`.

Combines:
  - 40/40 target routed-expert shards (`layers.0..39.ffn.experts.*`, 184,320 tensors,
    FITQ 1.0 SyAv `Codebook = 5`, `3.00 bpw`) from `/mnt/nvme_data/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw`
    (container path `/models/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw/shards/Lxx-fitq-t3.safetensors`)
  - Exact FP8/BF16 non-routed shards (`attn.*`, `shared_experts.*`, `compressor.*`, `head`, `embed`,
    `vision.*`, `mtp.*` non-routed; 1,617 tensors) from `/models/DeepSeek-V4.1-Flash-1017-engram`
  - 3-layer DSpark MTP speculative draft routed-expert shards (`mtp.0..2.ffn.experts.*`, 4,608 tensors)
    from `/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/model-0004{2,3}-of-00043.safetensors`

Zero GPU required (`CUDA_VISIBLE_DEVICES=""`). Refuses incomplete downloads cleanly.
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
    # Spot-check first, middle, and last .a4nx markers == 0x46495451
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
        description="Zero-copy hybrid all40-t3 (40x FITQ 3.0bpw + exact FP8) assembler."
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
        "--ref-hybrid-dir",
        default=f"{models_root}/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8",
    )
    ap.add_argument(
        "--out-dir",
        default=f"{models_root}/DeepSeek-V4.1-Flash-1017-hybrid-fitq-3bpw-fp8",
    )
    args = ap.parse_args()

    fitq_host = Path(args.fitq_host_dir).resolve()
    ref_dir = Path(args.ref_hybrid_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    manifest_path = fitq_host / "manifest.json"
    if not manifest_path.is_file():
        sys.exit(f"[assemble_hybrid_fitq_fp8] Missing {manifest_path}")
    fitq_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sizes: dict[str, int] = {}
    for item in fitq_manifest.get("shards", fitq_manifest.get("files", [])):
        if isinstance(item, dict) and "file" in item and "bytes" in item:
            expected_sizes[Path(item["file"]).name] = int(item["bytes"])

    # 1. Verify all 40 FITQ shards on disk
    fitq_weight_map: dict[str, str] = {}
    fitq_total_bytes = 0
    missing_layers: list[int] = []
    for layer_idx in range(40):
        shard_name = f"L{layer_idx:02d}-fitq-t3.safetensors"
        shard_path = fitq_host / "shards" / shard_name
        if not shard_path.is_file():
            missing_layers.append(layer_idx)
            continue
        keys = verify_fitq_shard(shard_path, layer_idx, expected_sizes.get(shard_name))
        fitq_total_bytes += shard_path.stat().st_size
        for k in keys:
            fitq_weight_map[k] = shard_name

    if missing_layers:
        sys.exit(
            f"[assemble_hybrid_fitq_fp8] Download still in progress: missing {len(missing_layers)}/40 shards "
            f"(layers {missing_layers[:10]}{'...' if len(missing_layers) > 10 else ''})"
        )

    assert len(fitq_weight_map) == 40 * 384 * 3 * 4, len(fitq_weight_map)
    print(
        f"[assemble_hybrid_fitq_fp8] Verified all 40/40 FITQ-3.0bpw shards "
        f"({len(fitq_weight_map)} tensors, {fitq_total_bytes / (1024**3):.2f} GiB)"
    )

    # 2. Load reference hybrid index & replace target routed experts 1:1 with FITQ-3.0bpw
    ref_index = json.loads((ref_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ref_wm: dict[str, str] = ref_index["weight_map"]

    kept_wm: dict[str, str] = {}
    dropped_target_exl3 = 0
    for k, fname in ref_wm.items():
        if LAYER_EXPERT_RE.match(k):
            dropped_target_exl3 += 1
            continue
        kept_wm[k] = fname

    assert dropped_target_exl3 == 40 * 384 * 3 * 4, dropped_target_exl3
    merged_wm = dict(sorted({**kept_wm, **fitq_weight_map}.items()))
    assert len(merged_wm) == len(ref_wm), (len(merged_wm), len(ref_wm))

    # 3. Prepare output directory cleanly
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale .safetensors symlinks not in merged_wm
    needed_shard_names = set(merged_wm.values())
    for existing in out_dir.glob("*.safetensors"):
        if existing.name not in needed_shard_names or existing.is_symlink():
            existing.unlink()

    # Copy all non-safetensors metadata/tokenizer/template files from ref_dir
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

    # 4. Create container-path symlinks for every referenced safetensors shard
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
        else:
            if fname not in ref_links:
                raise RuntimeError(f"Reference symlink target not found for {fname}")
            target = ref_links[fname]
            if "EXL3-2.9bpw" in target and fname not in (
                "model-00042-of-00043.safetensors",
                "model-00043-of-00043.safetensors",
            ):
                raise RuntimeError(
                    f"Refusing unexpected EXL3 shard symlink {fname} -> {target}"
                )
        os.symlink(target, dst)
        linked_files.append(target)

    # 5. Write `model.safetensors.index.json`, `config.json`, and `hybrid-build.json`
    new_index = {
        "metadata": {
            "format": "hybrid-fitq-3.0bpw-fp8",
            "total_size": fitq_total_bytes + 11530714440,
        },
        "weight_map": merged_wm,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    cfg = json.loads((ref_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config", {})
    qcfg["fitq_export"] = {
        "repo": "Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw",
        "format": "FITQ 1.0",
        "codebook": "SyAv (5)",
        "marker": "a4nx (0x46495451)",
        "avg_bits": 3.0,
        "target_routed_layers": "0..39 (40/40)",
        "non_routed": "exact deepseek_v4_fp8 + bf16",
        "dspark_mtp_draft_layers": "mtp.0..2 (4.0 bpw mul1)",
    }
    cfg["quantization_config"] = qcfg
    (out_dir / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )

    build_info = {
        "format": "hybrid-build/1-fitq",
        "fitq_export": args.fitq_container_dir,
        "sources": [
            "/models/DeepSeek-V4.1-Flash-1017-engram",
            "/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw (mtp.0..2 draft only)",
        ],
        "exl3_modules": "^(layers|mtp)\\.\\d+\\.ffn\\.experts(\\.|$)",
        "drop": "\\.engram\\.embed\\.",
        "method": "deepseek_v4_fp8",
        "inputs_sha256": {
            f"{args.fitq_container_dir}/manifest.json": sha256_file(manifest_path),
            f"{ref_dir}/model.safetensors.index.json": sha256_file(
                ref_dir / "model.safetensors.index.json"
            ),
        },
        "tensors": {
            "fitq_target_routed_L00_L39": len(fitq_weight_map),
            "fp8_bf16_non_routed": 1617,
            "dspark_mtp_draft_routed": len(merged_wm) - len(fitq_weight_map) - 1617,
            "total": len(merged_wm),
        },
        "bytes": {
            "fitq_target_routed_L00_L39": fitq_total_bytes,
            "fp8_bf16_non_routed": 11530714440,
        },
        "files": linked_files,
    }
    (out_dir / "hybrid-build.json").write_text(
        json.dumps(build_info, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[assemble_hybrid_fitq_fp8] SUCCESS -> {out_dir} "
        f"({len(merged_wm)} tensors across {len(linked_files)} shard symlinks; 0 EXL3 target layers!)"
    )


if __name__ == "__main__":
    main()

