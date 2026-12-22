#!/bin/bash
# Not part of the upstream change. Base (e3e84bd) vs fix on one GPU. Usage: bash run.sh [workdir]
set -u
W=${1:-/tmp/candle-race}; mkdir -p "$W"; cd "$W"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv; nvcc --version | tail -2; nproc
command -v cargo >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1; }
. "$HOME/.cargo/env" 2>/dev/null; cargo --version
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_TARGET_DIR="$W/target"
[ -d fix ] || git clone -q -b ci/cuda-compile https://github.com/SJ-Hariharan/candle.git fix
[ -d base ] || { git clone -q fix base; git -C base checkout -q e3e84bd; }
[ -d tls ] || git clone -q -b variant/thread-local https://github.com/SJ-Hariharan/candle.git tls
for t in base fix tls; do
  mkdir -p $t/candle-core/examples; cp fix/fork-gpu/scratch_probe.rs $t/candle-core/examples/
  cp fix/candle-core/tests/cuda_concurrent_tests.rs $t/candle-core/tests/ 2>/dev/null
  echo "== build $t $(git -C $t rev-parse --short HEAD)"; s=$SECONDS
  (cd $t && cargo test -q --release -p candle-core --features cuda --test cuda_concurrent_tests --no-run --message-format=short 2>&1 | grep -E "^error|warning: unused" ; cargo build -q --release -p candle-core --features cuda --example scratch_probe 2>&1 | grep -E "^error")
  cp "$W/target/release/examples/scratch_probe" "$W/probe_$t"
  cp "$(ls -t $W/target/release/deps/cuda_concurrent_tests-* | grep -v '\.d$' | head -1)" "$W/test_$t"
  echo "built in $((SECONDS-s)) s"
done
sha256sum probe_* test_*
echo "== regression test"
for t in base fix tls; do for i in 1 2 3; do ./test_$t 2>&1 | grep -E "^test |test result" | sed "s/^/$t run$i: /"; done; done
echo "== controls (base)"
for r in "1 q8_0" "8 q4_k" "64 q8_0" "512 q4_k"; do
  ./probe_base race 4 per-thread $r 50
  ./probe_base race 1 per-thread $r 50
  ./probe_base race 4 shared-stream $r 50
  CUDA_LAUNCH_BLOCKING=1 ./probe_base race 4 per-thread $r 50 | sed 's/$/ [CUDA_LAUNCH_BLOCKING=1]/'
done
echo "== same (fix)"
for r in "1 q8_0" "8 q4_k" "64 q8_0" "512 q4_k"; do for t in fix tls; do ./probe_$t race 4 per-thread $r 200 | sed "s/^/$t /"; done; done
echo "== single-thread cost, interleaved"
for round in 1 2 3 4 5; do for c in "1 q8_0 2048 200 200" "1 q4_k 4096 200 200" "1 q4_k 4096 1 1000" "64 q4_k 4096 50 100" "512 q4_k 4096 50 60"; do
  for t in base fix tls; do ./probe_$t bench $c | sed "s/^/$t r$round /"; done; done; done
