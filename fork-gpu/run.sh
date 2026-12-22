#!/bin/bash
# Not part of the upstream change. Base (e3e84bd) vs fix on one GPU. Usage: bash run.sh [workdir]
set -u
W=${1:-/tmp/candle-race}; mkdir -p "$W"; cd "$W"
export PATH="/usr/local/cuda/bin:$PATH"
for d in /usr/local/cuda/compat /usr/local/cuda/lib64/stubs /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
  [ -e "$d/libcuda.so" ] && { export LIBRARY_PATH="$d:${LIBRARY_PATH:-}"; break; }; done
for d in /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
  [ -e "$d/libcuda.so.1" ] && { export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}:/usr/local/cuda/lib64"; break; }; done
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv; nvcc --version | tail -2; nproc
command -v cargo >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1; }
. "$HOME/.cargo/env" 2>/dev/null; cargo --version
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_TARGET_DIR="$W/target"
export CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP:-75}
[ -d src ] || git clone -q https://github.com/SJ-Hariharan/candle.git src
cd src; git fetch -q origin
mkdir -p "$W/aux"; for f in fork-gpu/scratch_probe.rs fork-gpu/graph_probe.rs candle-core/tests/cuda_concurrent_tests.rs; do git show origin/ci/cuda-compile:$f > "$W/aux/$(basename $f)"; done
rm -f "$W"/probe_* "$W"/graph_* "$W"/test_*
for t in base:e3e84bd fix:origin/cuda-quantized-scratch-race tls:origin/variant/thread-local; do
  n=${t%%:*}; git checkout -q -f "${t#*:}" || exit 1
  mkdir -p candle-core/examples; cp "$W"/aux/*_probe.rs candle-core/examples/; cp "$W/aux/cuda_concurrent_tests.rs" candle-core/tests/
  touch candle-core/src/lib.rs
  echo "== build $n $(git rev-parse --short HEAD)"; s=$SECONDS
  T=$(cargo test --release -p candle-core --features cuda --test cuda_concurrent_tests --no-run --message-format=json 2>"$W/err_$n" | grep -o '"executable":"[^"]*cuda_concurrent_tests[^"]*"' | tail -1 | cut -d'"' -f4)
  [ -x "$T" ] || { cargo build --release -p candle-core --features cuda --message-format=short 2>&1 | grep -A3 "error" ; echo "SKIP $n"; continue; }
  cargo build -q --release -p candle-core --features cuda --example scratch_probe --example graph_probe 2>&1 | grep -E "error" | head -20
  cp "$W/target/release/examples/scratch_probe" "$W/probe_$n" || exit 1; cp "$W/target/release/examples/graph_probe" "$W/graph_$n" || exit 1
  cp "$T" "$W/test_$n" || exit 1
  echo "built in $((SECONDS-s)) s"
done
cd "$W"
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
echo "== graph capture"
for t in base fix tls; do for r in "1 q8_0" "8 q4_k" "64 q8_0" "512 q4_k"; do for mode in plain grow; do
  timeout 120 ./graph_$t $r $mode 2>&1 | tail -3 | cut -c1-300 | sed "s/^/$t /"; done; done; done
echo "== done in $SECONDS s"
