#!/usr/bin/env bash
# Data-parallel `abla-grad train` on N GPUs of this machine: one process a GPU, rank r on GPU r, all sharing one NCCL
# communicator; rank 0 prints the losses (of the whole global batch), the others log to OUT_DIR/rank-R.log.
#   tools/train-ranks.sh N OUT_DIR [train arguments...]     (libnccl.so.2 on LD_LIBRARY_PATH)
set -euo pipefail
if (( $# < 2 )); then
    echo "usage: $0 N OUT_DIR [train arguments...]" >&2
    exit 2
fi
ranks=$1 out=$2
shift 2
mkdir -p -- "$out"
id=$out/nccl-id
rm -f -- "$id"
binary=${ABLA_GRAD:-$(dirname -- "${BASH_SOURCE[0]}")/../build/abla-grad}
pids=()
for (( r = 1; r < ranks; r++ )); do
    "$binary" train "$@" --world "$ranks" --rank "$r" --nccl-id "$id" > "$out/rank-$r.log" 2>&1 &
    pids+=($!)
done
status=0
"$binary" train "$@" --world "$ranks" --rank 0 --nccl-id "$id" || status=$?
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
exit "$status"
