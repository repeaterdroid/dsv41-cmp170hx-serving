#!/usr/bin/env python3
"""Zero-copy serving view assembler for official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (40x Native MXFP4).

Constructs a lightweight symlink + hardlink serving directory for `vllm-cmp170hx` on `8x CMP 170HX`
(`TP=4 x PP=2`, `131,072` context, `2.41M` FP8 MLA KV tokens, `188.8 GiB` host-SSD Engram):

1. Strips the 4 SSD-loaded Engram lookup keys (`layers.1.engram.embed.{weight,scale}` and
   `layers.14.engram.embed.{weight,scale}`) from `model.safetensors.index.json` (`96,085 -> 96,081`
   keys) so `--load-format auto` loads all 40x native MXFP4 + FP8 + BF16 shards cleanly without
   attempting to map `188.8 GiB` of host-SSD Engram tables into GPU HBM2e (`model-engram-L01.safetensors`
   and `model-engram-L14.safetensors` remain mounted separately at `/models/DeepSeek-V4.1-Flash-1017-engram`
   for `os.pread` / host-RAM Engram streaming).
2. Symlinks all non-Engram base `.safetensors` shards and tokenizer/config metadata to the container
   mount path (`/models/DeepSeek-V4.1-Flash-1214/<file>` by default, or host paths with `--link-mode host`),
   requiring `+0 MiB` duplicate weight copies.
3. Optionally applies verified weight overlays with full SHA256 + byte-size + safetensors header
   shape/dtype validation and zero-copy hardlinking (`os.link`, with automatic cross-device symlink fallback):
   - `--s4b-drafter`: `overlay-s4b-drafter.safetensors` + `s4b-index-delta.json` (`2,386` `mtp.0..2`
     tensors, `7.85 GB`, MIT License; `+4.5 pp` `c=8` DSpark draft acceptance `60.5% -> 65.1%`,
     `294.4 / 677.5 / 892.2 tok/s` @ `180 W/card`, `957.2 tok/s` @ `200 W/card`, `+0 MiB` VRAM).
   - `--ou-overlay`: `overlay-ou.safetensors` + `ou-index-delta.json` (`124` FP8 `wo_b` / projections
     from OpenUncensored basis edit with unbiased stochastic rounding, `1.70 GB`).

CPU-only (`CUDA_VISIBLE_DEVICES=""`); zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

ENGRAM_SSD_KEYS = (
    "layers.1.engram.embed.scale",
    "layers.1.engram.embed.weight",
    "layers.14.engram.embed.scale",
    "layers.14.engram.embed.weight",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", prefix)[0]
        raw = f.read(hdr_len)
        if len(raw) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    return json.loads(raw.decode("utf-8"))


def parse_sha256sums(sums_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not sums_path.is_file():
        return out
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            digest = parts[0].lower()
            fname = parts[-1].lstrip("*")
            out[Path(fname).name] = digest
    return out


def verify_and_apply_overlay(
    *,
    label: str,
    delta_path: Path,
    overlay_dir: Path,
    weight_map: dict[str, str],
    sums_map: dict[str, str],
    skip_sha256: bool,
) -> dict[str, Any]:
    if not delta_path.is_file():
        raise FileNotFoundError(f"[{label}] Missing index delta JSON: {delta_path}")

    if not skip_sha256 and delta_path.name in sums_map:
        actual_delta_sha = sha256_file(delta_path)
        if actual_delta_sha != sums_map[delta_path.name]:
            raise ValueError(
                f"[{label}] SHA256 mismatch on {delta_path.name}: "
                f"got {actual_delta_sha}, expected {sums_map[delta_path.name]}"
            )

    delta = json.loads(delta_path.read_text(encoding="utf-8"))
    overlay_fname = str(delta["overlay_file"])
    overlay_path = overlay_dir / overlay_fname
    if not overlay_path.is_file():
        raise FileNotFoundError(f"[{label}] Missing overlay safetensors file: {overlay_path}")

    expected_bytes = int(delta["overlay_bytes"])
    actual_bytes = overlay_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"[{label}] Size mismatch on {overlay_fname}: got {actual_bytes}, expected {expected_bytes}"
        )

    expected_sha = str(delta["overlay_sha256"]).lower()
    if overlay_fname in sums_map and sums_map[overlay_fname] != expected_sha:
        raise ValueError(
            f"[{label}] Conflicting SHA256 between {delta_path.name} ({expected_sha}) "
            f"and SHA256SUMS ({sums_map[overlay_fname]})"
        )

    verified_sha: str | None = None
    if not skip_sha256:
        print(f"[assemble_1214] Verifying SHA256 of {overlay_fname} ({actual_bytes / (1024**3):.2f} GiB)...")
        verified_sha = sha256_file(overlay_path)
        if verified_sha != expected_sha:
            raise ValueError(
                f"[{label}] SHA256 mismatch on {overlay_fname}: got {verified_sha}, expected {expected_sha}"
            )

    remap: dict[str, dict[str, Any]] = delta["remap"]
    expected_tensors = int(delta.get("tensors", len(remap)))
    if len(remap) != expected_tensors:
        raise ValueError(
            f"[{label}] Delta remap count {len(remap)} != declared tensors {expected_tensors}"
        )

    header = read_safetensors_header(overlay_path)
    hdr_keys = {k for k in header if k != "__metadata__"}
    if hdr_keys != set(remap.keys()):
        missing = sorted(set(remap.keys()) - hdr_keys)[:5]
        extra = sorted(hdr_keys - set(remap.keys()))[:5]
        raise ValueError(
            f"[{label}] Safetensors header mismatch in {overlay_fname}: "
            f"missing={missing}, extra={extra}"
        )

    for tname, spec in remap.items():
        if tname not in weight_map:
            raise KeyError(f"[{label}] Overlay tensor {tname!r} not present in base 1214 weight_map")
        hentry = header[tname]
        if "dtype" in spec and hentry["dtype"] != spec["dtype"]:
            raise ValueError(
                f"[{label}] Dtype mismatch on {tname}: header={hentry['dtype']} vs delta={spec['dtype']}"
            )
        if "shape" in spec and list(hentry["shape"]) != list(spec["shape"]):
            raise ValueError(
                f"[{label}] Shape mismatch on {tname}: header={hentry['shape']} vs delta={spec['shape']}"
            )
        weight_map[tname] = overlay_fname

    print(
        f"[assemble_1214] Verified overlay '{label}' ({overlay_fname}): "
        f"{len(remap)}/{len(remap)} tensors matched"
        + (f", sha256={verified_sha[:16]}..." if verified_sha else " (sha256 skipped)")
    )
    return {
        "label": label,
        "delta_file": delta_path.name,
        "overlay_file": overlay_fname,
        "overlay_path": overlay_path,
        "overlay_bytes": actual_bytes,
        "overlay_sha256": expected_sha,
        "sha256_verified": not skip_sha256,
        "remapped_tensors": len(remap),
    }


def place_hardlink_or_symlink(src: Path, dst: Path, link_target_fallback: str) -> str:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        os.symlink(link_target_fallback, dst)
        return "symlink"


def default_out_dir(base_dir: Path, s4b: bool, ou: bool) -> Path:
    suffix = "-serve"
    if ou:
        suffix += "-ou"
    if s4b:
        suffix += "-s4b"
    return base_dir.parent / f"{base_dir.name}{suffix}"


def main() -> None:
    nvme_root = os.environ.get("NVME_MODELS_1214", "/mnt/nvme_data/models_1214")
    default_base = os.environ.get("MXFP4_1214_HOST", f"{nvme_root}/DeepSeek-V4.1-Flash-1214")
    default_overlay = os.environ.get("OVERLAY_1214_DIR", f"{nvme_root}/s4b-overlay")

    ap = argparse.ArgumentParser(
        description=(
            "Assemble zero-copy symlink/hardlink serving views for official "
            "deepseek-ai/DeepSeek-V4.1-Flash-1214 (40x native MXFP4 + SSD Engram + optional S4b/OU overlays)."
        )
    )
    ap.add_argument(
        "--base-dir",
        default=default_base,
        help="Host directory of unpacked DeepSeek-V4.1-Flash-1214 checkpoint.",
    )
    ap.add_argument(
        "--container-base-dir",
        default="/models/DeepSeek-V4.1-Flash-1214",
        help="Container mount path of --base-dir (used when --link-mode=container).",
    )
    ap.add_argument(
        "--link-mode",
        choices=("container", "host"),
        default="container",
        help="'container' creates symlinks targeting --container-base-dir; 'host' targets host absolute paths.",
    )
    ap.add_argument(
        "--overlay-dir",
        default=default_overlay,
        help="Host directory holding overlay-s4b-drafter.safetensors / overlay-ou.safetensors & *-index-delta.json.",
    )
    ap.add_argument(
        "--s4b-drafter",
        action="store_true",
        help="Overlay S4b unified K=5..9 DSpark drafter (overlay-s4b-drafter.safetensors + s4b-index-delta.json).",
    )
    ap.add_argument(
        "--ou-overlay",
        action="store_true",
        help="Overlay OpenUncensored FP8 edit (overlay-ou.safetensors + ou-index-delta.json).",
    )
    ap.add_argument(
        "--out-dir",
        default="",
        help="Output serving view directory (default: <base-dir>-serve[-ou][-s4b]).",
    )
    ap.add_argument(
        "--allow-missing-engram-keys",
        action="store_true",
        help="Do not fail if the 4 Engram keys were already stripped from base index.",
    )
    ap.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip full multi-GB SHA256 streaming read (still verifies byte size & safetensors headers).",
    )
    args = ap.parse_args()

    base_dir = Path(args.base_dir).resolve()
    overlay_dir = Path(args.overlay_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else default_out_dir(base_dir, args.s4b_drafter, args.ou_overlay)

    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        sys.exit(f"[assemble_1214] ERROR: Base index not found: {index_path}")

    base_index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(base_index["weight_map"])
    orig_count = len(weight_map)

    # 1. Strip the 4 SSD-loaded Engram keys from model.safetensors.index.json
    stripped_keys: list[str] = []
    for ek in ENGRAM_SSD_KEYS:
        if ek in weight_map:
            del weight_map[ek]
            stripped_keys.append(ek)
        elif not args.allow_missing_engram_keys:
            raise KeyError(
                f"[assemble_1214] Expected SSD Engram key {ek!r} missing from {index_path} "
                "(pass --allow-missing-engram-keys if already stripped)."
            )

    print(
        f"[assemble_1214] Base index: {orig_count} keys -> {len(weight_map)} GPU-loaded keys "
        f"(stripped {len(stripped_keys)} host-SSD Engram keys)"
    )

    # 2. Verify & apply optional overlays
    sums_map = parse_sha256sums(overlay_dir / "SHA256SUMS") if (args.s4b_drafter or args.ou_overlay) else {}
    applied_overlays: list[dict[str, Any]] = []
    if args.ou_overlay:
        applied_overlays.append(
            verify_and_apply_overlay(
                label="ou",
                delta_path=overlay_dir / "ou-index-delta.json",
                overlay_dir=overlay_dir,
                weight_map=weight_map,
                sums_map=sums_map,
                skip_sha256=args.skip_sha256,
            )
        )
    if args.s4b_drafter:
        applied_overlays.append(
            verify_and_apply_overlay(
                label="s4b-drafter",
                delta_path=overlay_dir / "s4b-index-delta.json",
                overlay_dir=overlay_dir,
                weight_map=weight_map,
                sums_map=sums_map,
                skip_sha256=args.skip_sha256,
            )
        )

    # 3. Populate zero-copy output view directory
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_fnames = {ov["overlay_file"] for ov in applied_overlays}

    for existing in list(out_dir.iterdir()):
        if existing.is_symlink() or existing.name in (
            "model.safetensors.index.json",
            "serve-view-manifest.json",
            "overlay-s4b-drafter.safetensors",
            "overlay-ou.safetensors",
        ):
            if existing.is_dir() and not existing.is_symlink():
                shutil.rmtree(existing)
            else:
                existing.unlink()

    linked_base_files = 0
    for item in sorted(base_dir.iterdir()):
        if item.name == "model.safetensors.index.json":
            continue
        if item.name.startswith("model-engram-") and item.name.endswith(".safetensors"):
            # Engram shards stay in base_dir mounted at /models/DeepSeek-V4.1-Flash-1017-engram
            continue
        if item.name in overlay_fnames or not (item.is_file() or item.is_symlink()):
            continue
        target = (
            f"{args.container_base_dir.rstrip('/')}/{item.name}"
            if args.link_mode == "container"
            else str(item.resolve())
        )
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(target, dst)
        linked_base_files += 1

    # Hardlink (or cross-FS symlink) overlay .safetensors shards directly into out_dir
    overlay_records: list[dict[str, Any]] = []
    for ov in applied_overlays:
        src_ov: Path = ov["overlay_path"]
        dst_ov = out_dir / ov["overlay_file"]
        mode = place_hardlink_or_symlink(src_ov, dst_ov, str(src_ov))
        rec = {k: v for k, v in ov.items() if k != "overlay_path"}
        rec["placement"] = mode
        overlay_records.append(rec)

    # 4. Write updated model.safetensors.index.json & audit manifest
    new_index = {
        "metadata": dict(base_index.get("metadata", {})),
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "format": "dsv41-1214-serve-view/1",
        "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "link_mode": args.link_mode,
        "container_base_dir": args.container_base_dir if args.link_mode == "container" else None,
        "stripped_ssd_engram_keys": stripped_keys,
        "gpu_index_tensors": len(weight_map),
        "linked_base_files": linked_base_files,
        "overlays": overlay_records,
    }
    (out_dir / "serve-view-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    ov_desc = ", ".join(f"{r['label']} ({r['placement']})" for r in overlay_records) or "none (stock 1214)"
    print(
        f"[assemble_1214] SUCCESS -> {out_dir} "
        f"({len(weight_map)} indexed tensors, {linked_base_files} base symlinks, overlays: {ov_desc})"
    )


if __name__ == "__main__":
    main()
