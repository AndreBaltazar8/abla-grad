#!/bin/sh
# Type-checks the metal kernel set's MSL against the stub metal_stdlib of the ablac tree that has the MSL emitter:
#   tools/msl-check.sh <compiler>
# <compiler> must provide kernelMsl() (the ablac branch's build/ablac; the installed ablac has none). A small program
# importing src/kernels/metal/registry.ab and installing the tile-intrinsic specs (src/kernels/metal/tile/, which need
# that same branch) prints kernelMsl() and the whole set's entries; every entry must be a kernel
# of that MSL whose argument struct MetalBackend can fill from the entry's launch arguments (src/backend/metal_args.ab),
# and clang++ -fsyntax-only with the stub (device, constant and threadgroup address spaces, no double)
# must accept it. The stub is <compiler's tree>/tools/msl unless ABLA_MSL_STUB names its directory. Without a clang++
# on PATH (or in CLANGXX), the check runs inside the compiler tree's nix-shell. It is not a Metal compiler: real
# pipelines are built on a Mac.
set -eu

if [ $# -ne 1 ]; then
    echo "usage: tools/msl-check.sh <compiler with kernelMsl()>" >&2
    exit 2
fi
compiler=$1
case $compiler in
    */*) ;;
    *) compiler=$(command -v "$compiler" || echo "$compiler") ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd)
tree=$(cd "$(dirname "$compiler")/.." && pwd)
stub=${ABLA_MSL_STUB:-$tree/tools/msl}
if [ ! -f "$stub/metal_stdlib" ]; then
    echo "msl-check: no stub metal_stdlib in $stub: pass the ablac branch's build/ablac or set ABLA_MSL_STUB" >&2
    exit 2
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/abla-grad-msl.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cat > "$work/check.ab" << EOF
import "abla/io"
import "abla/kernel"
import "$root/src/backend/metal_args.ab"
import "$root/src/kernels/metal/registry.ab"
import "$root/src/kernels/metal/tile/registry.ab"

fun main {
    metalInstallTileSpecs(metalTileKernelSpecs)
    val msl = kernelMsl()
    print(msl)
    for (spec in metalAllKernelSpecs()) {
        println("// metal-registry \${spec.entry}")
        val mismatch = metalArgsLayoutCheck(metalArgsLayout(msl, spec.entry), spec)
        if (mismatch != "") println("// metal-layout-error \$mismatch")
    }
}
EOF
if ! "$compiler" build "$work/check.ab" -o "$work/check" --fast --no-cache > "$work/build.log" 2>&1; then
    echo "msl-check: the check program did not build with $compiler (it needs kernelMsl()):" >&2
    grep -v -e W_UNUSED_IMPORT -e '^source\[import\]' "$work/build.log" | head -20 >&2
    exit 1
fi
"$work/check" > "$work/kernels.metal"

kernels=$(grep -c '^// abla-kernel ' "$work/kernels.metal" || true)
entries=$(grep -c '^// metal-registry ' "$work/kernels.metal" || true)
if [ "$entries" -eq 0 ]; then
    echo "msl-check: the metal registry lists no kernels" >&2
    exit 1
fi
missing=0
for entry in $(sed -n 's|^// metal-registry ||p' "$work/kernels.metal"); do
    if ! grep -q "^// abla-kernel $entry " "$work/kernels.metal"; then
        echo "msl-check: registry entry $entry is not a kernel of the MSL" >&2
        missing=$((missing + 1))
    fi
done
[ "$missing" -eq 0 ] || exit 1
if grep -q '^// metal-layout-error ' "$work/kernels.metal"; then
    sed -n 's|^// metal-layout-error |msl-check: |p' "$work/kernels.metal" >&2
    exit 1
fi

clangxx=${CLANGXX:-$(command -v clang++ || true)}
flags="-std=c++20 -fsyntax-only -x c++ -nostdinc++ -DABLA_MSL_CHECK -Wno-unknown-attributes -Wno-unused-command-line-argument"
if [ -n "$clangxx" ]; then
    # shellcheck disable=SC2086
    "$clangxx" $flags -I "$stub" "$work/kernels.metal" > "$work/stub.log" 2>&1 || status=$?
else
    ABLA_MSL_FLAGS=$flags ABLA_MSL_STUB_DIR=$stub ABLA_MSL_FILE=$work/kernels.metal \
        nix-shell "$tree/shell.nix" --run 'clang++ $ABLA_MSL_FLAGS -I "$ABLA_MSL_STUB_DIR" "$ABLA_MSL_FILE"' \
        > "$work/stub.log" 2>&1 || status=$?
fi
if [ "${status:-0}" -ne 0 ]; then
    echo "msl-check: the stub metal_stdlib rejects the metal set's MSL:" >&2
    grep -A3 error "$work/stub.log" | head -30 >&2
    exit 1
fi
echo "msl-check: the stub metal_stdlib type-checks $kernels kernels of the metal set's MSL ($entries registry entries)"
