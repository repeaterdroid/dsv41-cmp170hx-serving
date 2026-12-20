#!/bin/bash
# Step time by draft depth and load, for adaptive_k.accept.step_cost: with the server started
# with VLLM_SM80_LIGHT_TIMING (dir /cache/lt) and VLLM_GLM5_DFLASH_ADAPTIVE_K_FORCE_FILE=/cache/k_force,
# force each depth at each number of users and read the stage times and the step period.
#
#   USERS="1 2 4 8 12 16" DEPTHS="1 2 3 5 7" bench/k_cost.sh
set -u
cd "$(dirname "$0")/.."
USERS="${USERS:-1 2 4 8 12 16}"; DEPTHS="${DEPTHS:-1 2 3 5 7}"; KIND="${KIND:-structured}"
for n in $USERS; do for k in $DEPTHS; do
  echo "$k" > cache/k_force
  bench/lt_load.sh "$n" 160 "$KIND" > /dev/null 2>&1     # the scheduler re-reads the file every 64 steps
  out=$(bench/lt_load.sh "$n" 400 "$KIND" 2>&1)
  s0=$(echo "$out" | grep -m1 'target layers 0-' | grep -oE 'forward [0-9.]+|period [0-9.]+' | tr '\n' ' ')
  s1=$(echo "$out" | grep 'target layers' | sed -n 2p | grep -oE 'forward [0-9.]+')
  dr=$(echo "$out" | grep -m1 'draft layers' | grep -oE 'forward [0-9.]+')
  echo "users=$n k=$k | $(echo "$out" | sed -n 1p | grep -oE '[0-9.]+ tok/s') | stage0 $s0| stage1 $s1 | draft $dr"
done; done
: > cache/k_force
