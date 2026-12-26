#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
BUILD_DIR="$ROOT/rattle_opt/build"
mkdir -p "$BUILD_DIR"

echo "=== 1. Verify Rattle proofs (0 axioms) ==="
(
  cd "$ROOT/rattle_opt"
  bazel test --disk_cache="$CACHE" --nocache_test_results \
    --override_module=rattle="$RATTLE_DSP/rattle" \
    --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
    @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...
  bazel build --disk_cache="$CACHE" \
    --override_module=rattle="$RATTLE_DSP/rattle" \
    --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
    //:fdps_bridge //:libfdps_rattle.so
)
cp -f "$ROOT/rattle_opt/bazel-bin/libfdps_rattle.so" "$BUILD_DIR/"

echo "=== 2. Direct C++ FFI parity across 128-bit, 96-bit, 64-bit key modes ==="
for mode in "" "-DPARTICLE_SIMULATOR_USE_96BIT_KEY" "-DPARTICLE_SIMULATOR_USE_64BIT_KEY"; do
  tag="${mode:-default_128bit}"
  echo "--- mode: $tag ---"
  g++ -std=c++17 -O3 -Wall $mode \
    -I"$ROOT/src" -I"$ROOT/rattle_opt/include" \
    "$ROOT/rattle_opt/harness/test_rattle_ffi.cpp" \
    -L"$BUILD_DIR" -Wl,-rpath,"$BUILD_DIR" -lfdps_rattle \
    -o "$BUILD_DIR/test_ffi"
  "$BUILD_DIR/test_ffi"
done

echo "=== 3. Pinned CPU-0 FFI benchmark (default 128-bit) ==="
g++ -std=c++17 -O3 -Wall \
  -I"$ROOT/src" -I"$ROOT/rattle_opt/include" \
  "$ROOT/rattle_opt/harness/bench_rattle_ffi.cpp" \
  -L"$BUILD_DIR" -Wl,-rpath,"$BUILD_DIR" -lfdps_rattle \
  -o "$BUILD_DIR/bench_ffi"
taskset -c 0 "$BUILD_DIR/bench_ffi"

echo "=== ALL CHECKS PASSED ==="
