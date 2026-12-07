#!/usr/bin/env bash
# Sets up a train_hgemm work directory: reference.cu (frozen copy of src/kernels/train.ab's train_hgemm, renamed
# ref_*), kernel.cu (the candidate, starting as the same kernel), bench.cu and check.sh. Usage: make.sh WORKDIR
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
work=$1
mkdir -p "$work"
start="// ---- the same product on tensor cores"
end="static __device__ __forceinline__ float train_block_sum"
launch() {  # $1: kernel name, $2: host function name
    cat <<LAUNCH

// The launch the training code makes (src/train/ops.ab TrainOps.gemm): 128x128 output tiles, 256 threads.
void $2(const float *A, const float *B, float *C, unsigned M, unsigned N, unsigned K, unsigned lda, unsigned ldb,
    unsigned ldc, unsigned transA, unsigned transB, unsigned long long sA, unsigned long long sB, unsigned long long sC,
    float alpha, float beta, unsigned batches, unsigned aDiv, unsigned bDiv) {
    if (M == 0 || N == 0) return;
    const unsigned mTiles = (M + 127) / 128;
    $1<<<dim3((N + 127) / 128, mTiles * batches), 256>>>(A, B, C, M, N, K, lda, ldb, ldc, transA, transB, sA, sB, sC,
        alpha, beta, mTiles, aDiv, bDiv);
}
LAUNCH
}
python3 "$here/../extract.py" "$root/src/kernels/train.ab" "$start" "$end" "$work/reference.cu" --prefix ref_
launch ref_train_hgemm launch_reference >> "$work/reference.cu"
if [[ ! -e $work/kernel.cu ]]; then
    python3 "$here/../extract.py" "$root/src/kernels/train.ab" "$start" "$end" "$work/kernel.cu"
    launch train_hgemm launch_candidate >> "$work/kernel.cu"
fi
cp "$here/bench.cu" "$work/bench.cu"
cp "$here/../check.sh" "$work/check.sh"
chmod a-w "$work/reference.cu" "$work/bench.cu" "$work/check.sh"
echo "$work ready"
