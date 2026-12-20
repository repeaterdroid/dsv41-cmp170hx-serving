#!/bin/bash
# Build patches/native/hiacc/_exl3_hiacc.abi3.so: the routed experts' prefill kernel with one FP16
# operand, as a library of its own beside the image's kernels (about two minutes; no GPU is used).
#
#   patches/native/hiacc/build.sh
#
# Source: csrc/exl3/moe_prefill_try.cu of github.com/Morrowmake/vllm-cmp170hx (Apache-2.0) at the
# tag the engine image's plugin was built from, changed by gen_hiacc.py (see there). The library is
# bound to the PyTorch it is built with, so it is compiled inside the engine image.
# start.sh mounts the result into the container; serve.sh turns it on for tp4pp2 when it is there.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-ghcr.io/morrowmake/vllm-cmp170hx@sha256:32ae8b0e91a6264ba5cd20978d1a44460a8a5a2464641f377987414aa35071e2}
TAG=dsv41-flash-recipe-1.0.1-plugin
work=$here/build
mkdir -p "$work/obj" "$work/out" "$work/home"
if [ ! -d "$work/src/.git" ]; then
  rm -rf "$work/src"
  git clone -q --depth 1 -b "$TAG" https://github.com/Morrowmake/vllm-cmp170hx.git "$work/src"
fi
python3 -I "$here/gen_hiacc.py" "$work/src/csrc/exl3" --full
inc=$(docker run --rm --entrypoint bash "$IMAGE" -c 'ls -d /opt/venv/lib/python3*/site-packages/nvidia/cu13/include 2>/dev/null | head -1')
docker run --rm --init --user "$(id -u):$(id -g)" -e HOME=/work/home \
  ${inc:+-e CPLUS_INCLUDE_PATH=$inc -e C_INCLUDE_PATH=$inc} \
  -v "$work":/work -w /work/src --entrypoint /opt/venv/bin/python3 "$IMAGE" \
  csrc/exl3/build_hiacc.py --out /work/out --build-dir /work/obj
install -m 755 "$work/out/_exl3_hiacc.abi3.so" "$here/_exl3_hiacc.abi3.so"
echo "installed $here/_exl3_hiacc.abi3.so"
