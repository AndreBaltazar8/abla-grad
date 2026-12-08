#!/usr/bin/env bash
# Builds kernel.cu with the task's harness (bench.cu) and frozen reference (reference.cu), checks and times it. Keeps
# the fastest passing kernel as best.cu and appends every attempt to results.log. Usage: ./check.sh [label]
# With KLAB_REBASE=1 (re-timing best.cu), the measured speed replaces best.speedup.
# kernel.cu may not #include anything: abla-grad compiles its kernels with NVRTC, which has no headers.
set -uo pipefail
cd "$(dirname "$0")"
label=${1:-attempt}
stamp=$(date +%H:%M:%S)
log() { echo "$stamp $label $1" >> results.log; }
if grep -q '^[[:space:]]*#[[:space:]]*include' kernel.cu; then
    echo "RESULT: BUILD FAILED: kernel.cu may not #include headers (NVRTC has none)"
    log "BUILD FAILED (include)"
    exit 1
fi
shell=${KLAB_CUDA_SHELL:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/cuda-shell.nix}
[[ -f $shell ]] || shell=/home/andre/Desktop/projects/abla-grad/tools/oracle/cuda-shell.nix
if ! out=$(nix-shell "$shell" --run "nvcc -O3 -std=c++17 -arch=sm_89 -o bench bench.cu reference.cu kernel.cu" 2>&1); then
    echo "$out" | grep -v "^warning\|Warning: The 'compute_" | head -30
    echo "RESULT: BUILD FAILED"
    log "BUILD FAILED"
    exit 1
fi
out=$(LD_LIBRARY_PATH=/run/opengl-driver/lib timeout 300 ./bench 2>&1); status=$?
echo "$out"
result=$(echo "$out" | grep "^RESULT" || echo "RESULT: CRASH (exit $status)")
log "$result"
if [[ $result == "RESULT: PASS"* && -n ${KLAB_REBASE:-} ]]; then
    # re-timing the best kernel: its speed now is the bar (run-to-run noise must not set it)
    echo "$result" | sed 's/.*speedup \([0-9.]*\)x.*/\1/' > best.speedup
elif [[ $result == "RESULT: PASS"* ]]; then
    speed=$(echo "$result" | sed 's/.*speedup \([0-9.]*\)x.*/\1/')
    best=$(cat best.speedup 2>/dev/null || echo 0)
    if awk -v a="$speed" -v b="$best" 'BEGIN { exit !(a > b) }'; then
        cp kernel.cu best.cu
        echo "$speed" > best.speedup
        echo "NEW BEST: ${speed}x (saved as best.cu)"
    fi
fi
