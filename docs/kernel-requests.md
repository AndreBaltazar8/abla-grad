# Requests for ablac's `@kernel` surface

Features abla-grad's Abla kernels need from ablac and cannot get from the
current kernel surface (ablac 0.2.79's `abla/kernel`). Each entry gives the
measured case for it. André decides kernel-surface changes; these are
candidates, not plans.

## Asynchronous copies to shared memory (cp.async)

**What:** a way for a group's threads to start global-to-shared copies that
complete in the background (CUDA's `cp.async.ca/cg.shared.global` with
`cp.async.commit_group` / `cp.async.wait_group`). The CPU backend would run it
as a plain copy.

**Why the current surface falls short:** a kernel can only stage through
registers (`loadU32Aligned`, then `KernelU32Buffer.store` to
`kernelSharedU32`). Each store waits for its load, and a group cannot start
computing until its whole tile is in. The loading and the arithmetic then run
one after the other, where the in-place loop overlaps them.

**Measured (matvec_q8_0, RTX 4090, main `d26d168`, ablac 0.2.79):** the decode
step's Q8_0 matvecs are its largest family. Skipping all 289 launches a token
saves 1.95 ms at depth 0 and 1.99 ms at 32k (6.679 and 8.571 ms/token
baselines). ncu shows them latency-bound:

| Rows x cols | Groups | Time | DRAM |
|---|---:|---:|---:|
| 3072 x 2304 | 768 | 13.0 us | 59% |
| 2304 x 3072 | 576 | 13.9 us | 56% |
| 1024 x 2304 | 256 | 7.8 us | 33% |
| 384 x 2304 | 96 | 6.6 us | 15% |

The compiler already unrolls the row loop four blocks deep with the loads
hoisted, so unrolling further adds nothing. Three blocks an iteration: tg128
6.684 vs 6.680 ms. Six: 6.784, slower.

The same loop with each group's rows first staged in shared memory (one
4-byte load per word, all independent, then the unchanged fma chain from
shared memory) keeps every bit but takes 20.2 us at 3072 x 2304 and 9.4 us
at 384 x 2304. The shared stores stall on their loads (43% of the warp
samples). End to end, d0 is 7.676 vs 6.694 ms/token (+14.7%).

**What it would unlock:**

- **Q8_0 and the other dense matvecs:** double-buffered staging. Copy block
  group k + 1 while computing block group k. That keeps each row's order, and
  so its bits, while issuing a row's weights at full DRAM rate.
- **Decode attention** (`attention_rel_grouped_step_q8`, 1.64 ms of the 8.571
  ms/token at 32k): stream each split's K/V tiles into shared memory ahead of
  the score and value loops, with the same partition and reduction order.

Branch `q8-stage` (`15f1a20`, local) holds the staged kernel and its numbers.
