#!/bin/sh
# The import closures of the entries stay apart: the macOS entries (macos/main.ab and the Metal probe,
# macos/probe/main.ab) reach no CUDA backend (src/backend/cuda.ab, abla/kernel/cuda) and no Linux-only service
# (abla/sys/linux, src/cache_hash.ab), and the Linux entries (src/main.ab, src/main_tile.ab) reach none of the
# macOS-only files. The tile-intrinsic kernels (src/kernels/metal/tile/) need the ablac branch's intrinsics, so the
# entry the installed compiler builds (src/main.ab) reaches none of them, while the branch-only entries
# (src/main_tile.ab, macos/main.ab) do (architecture.md 3.6).
# Usage: tests/entry_imports_test.sh
set -eu
cd "$(dirname "$0")/.."
root=$(pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# Absolute path of $2 (an import) seen from the file $1.
resolve() {
    dir=$(dirname "$1")/$(dirname "$2")
    [ -d "$dir" ] || { echo "missing directory for import $2 in $1" >&2; exit 1; }
    printf '%s/%s\n' "$(cd "$dir" && pwd -P)" "$(basename "$2")"
}

# Writes the project files reachable from $1 to $2.files and every stdlib module one of them imports to $2.stdlib.
closure() {
    : > "$2.files"
    : > "$2.stdlib"
    : > "$2.queue"
    resolve "$root/x" "$1" >> "$2.queue"
    while [ -s "$2.queue" ]; do
        file=$(head -n 1 "$2.queue")
        sed '1d' "$2.queue" > "$2.next" && mv "$2.next" "$2.queue"
        grep -qxF "$file" "$2.files" && continue
        [ -f "$file" ] || { echo "missing import $file" >&2; exit 1; }
        printf '%s\n' "$file" >> "$2.files"
        sed -n 's/^import "\([^"]*\)".*/\1/p' "$file" > "$2.imports"
        while IFS= read -r name; do
            case $name in
                abla/*) printf '%s\n' "$name" >> "$2.stdlib" ;;
                *) resolve "$file" "$name" >> "$2.queue" ;;
            esac
        done < "$2.imports"
    done
    sort -u "$2.stdlib" -o "$2.stdlib"
}

failed=0
fail() {
    echo "entry imports test FAILED: $1"
    failed=1
}

# $1 (a macOS entry, closure in $2) reaches MetalBackend and nothing Linux-only.
macos_only() {
    for forbidden in src/backend/cuda.ab src/backend/cuda_platform.ab src/cache_hash.ab src/gguf/mapping_linux.ab; do
        grep -qxF "$root/$forbidden" "$2.files" && fail "$1 reaches $forbidden"
    done
    for forbidden in abla/kernel/cuda abla/sys/linux; do
        grep -qxF "$forbidden" "$2.stdlib" && fail "a file $1 reaches imports $forbidden"
    done
    grep -qxF "$root/src/backend/macos/objc.ab" "$2.files" || fail "$1 does not reach the Objective-C bridge"
    grep -qxF "$root/src/backend/metal.ab" "$2.files" || fail "$1 does not reach MetalBackend"
}

# How many files of src/kernels/metal/tile/ the closure in $1 reaches.
tile_files() { grep -c "^$root/src/kernels/metal/tile/" "$1.files" || true; }

# $1 (a Linux entry, closure in $2) reaches the CUDA backend and nothing macOS-only.
linux_only() {
    for forbidden in macos/main.ab macos/probe/main.ab macos/probe/probe_add.ab src/backend/metal_platform.ab src/backend/metal.ab src/backend/macos/objc.ab src/gguf/mapping_macos.ab; do
        grep -qxF "$root/$forbidden" "$2.files" && fail "$1 reaches $forbidden"
    done
    grep -qxF "$root/src/backend/cuda.ab" "$2.files" || fail "$1 does not reach the CUDA backend"
}

closure macos/main.ab "$work/macos"
macos_only macos/main.ab "$work/macos"
grep -qxF "$root/src/app.ab" "$work/macos.files" || fail "macos/main.ab does not reach src/app.ab"
[ "$(tile_files "$work/macos")" -gt 0 ] || fail "macos/main.ab does not reach src/kernels/metal/tile/"

closure macos/probe/main.ab "$work/probe"
macos_only macos/probe/main.ab "$work/probe"

closure src/main.ab "$work/linux"
linux_only src/main.ab "$work/linux"
[ "$(tile_files "$work/linux")" -eq 0 ] || fail "src/main.ab reaches src/kernels/metal/tile/"

closure src/main_tile.ab "$work/tile"
linux_only src/main_tile.ab "$work/tile"
[ "$(tile_files "$work/tile")" -gt 0 ] || fail "src/main_tile.ab does not reach src/kernels/metal/tile/"

[ "$failed" = 0 ] || exit 1
echo "entry imports test passed: macOS entry $(wc -l < "$work/macos.files") files, Metal probe $(wc -l < "$work/probe.files") files, Linux entry $(wc -l < "$work/linux.files") files, tile entry $(wc -l < "$work/tile.files") files ($(tile_files "$work/tile") tile)"
