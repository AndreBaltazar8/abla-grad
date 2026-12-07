# Inference engine

- [GGUF reader](../src/gguf/reader.ab) maps the file read-only. Tensor addresses stay valid until close. [Quantization layouts](../src/gguf/quant.ab) define block sizes and row strides.
- [Tokenizer](../src/tokenizer/tokenizer.ab) loads byte-level BPE from GGUF or Hugging Face JSON. Fixed IDs and special-token cases live in [tests/prompts](../tests/prompts).
- Model code calls [typed ops](../src/ops.ab) over [Backend](../src/backend/backend.ab). A device buffer belongs to its allocating backend; drop releases it. Kernel parameters are ordered by the op and launch geometry comes from the backend registry.
- [CUDA](../src/backend/cuda.ab) uses the driver API, CUDA graphs and NVRTC. Kernel sources and ABIs live in [src/kernels](../src/kernels); CPU reference implementations live in the tests. The backend also loads compiler-emitted PTX for Abla `@kernel` definitions; [kernel requests](kernel-requests.md) lists what those kernels still need from ablac.
- [The metal kernel set](../src/kernels/metal/registry.ab) holds Abla `@kernel`s tuned for Apple GPUs under the CUDA registry's launch names, argument order and `problem` meaning. `ABLA_GRAD_KERNELS=metal` (default `cuda`; any other value fails at backend creation) makes the CUDA backend launch them from kernelPtx(), so the tests and gates check them on a CUDA device. A launch name the set lacks fails with "the metal kernel set has no kernel <name>"; nothing falls back to the CUDA set, and `supportsFp8Kv()` is false. `make test-gpu-metal` runs the kernel tests in [metal-tests.txt](../tests/kernels/metal-tests.txt) with it; bit-exact checks against the CUDA kernels' own order stay with the cuda set, and the metal set is checked against the FP64 references with tolerance. `tools/msl-check.sh <ablac with kernelMsl()>` type-checks the set's MSL against the compiler tree's stub `metal_stdlib`. The kernels that use the SIMD-group tile intrinsics live apart in [tile/](../src/kernels/metal/tile/) because only the unreleased compiler has those intrinsics: a program installs their specs with `metalInstallTileSpecs(metalTileKernelSpecs)` (the Linux entry [src/main_tile.ab](../src/main_tile.ab), the macOS entry, the msl check and the tile kernel tests under [tests/kernels/tile/](../tests/kernels/tile/)), and a program built with a compiler that lacks the intrinsics installs none and reaches no tile file.
- [The Metal probe](../macos/probe/main.ab) is the first program to run on a Mac: it prints the Metal device, the OS, Metal 3 and Apple7 support and the argument buffers tier, compiles the metal set's `kernelMsl()` library, runs `metal_add` through MetalBackend on 1,000 known inputs (directly and replayed from a recording) and compares the sums exactly, then prints PASS or FAIL. Cross-build it from Linux with an ablac that has `kernelMsl()`: `ablac build macos/probe/main.ab --target arm64-macos -o build/abla-grad-metal-probe` with `ABLA_MACOS_SDK` and `ABLA_MACOS_CLANG` set; it links only libSystem.
- [The fusion generator](../src/fuse) emits CUDA kernels from supported op chains. `tools/test-fuse.sh` covers accepted and rejected chains.

## Inkling

[Configuration](../src/model/inkling_config.ab) reads the model's metadata.
[Decode](../src/model/inkling.ab) implements relative-position attention with
sinks and gates, short causal convolution, depth mixing and SiTU experts.
Loop passes share weights and keep independent KV and convolution state.
The pinned model visits 48 layers, with eight global and forty sliding visits.

Global KV switches from F16 to block Q8 at 8,192 allocated positions. On
Ada, E4M3 replaces block Q8 from 65,536 positions. The
grouped decode kernel shares KV across three query heads. Sliding attention
sees 1,024 keys and uses a 1,536-slot ring for long contexts, switching from
F32 to F16 at 8,192 allocated positions. Physical ring offsets wrap;
logical positions still drive masking and relative bias.

[Prefill and verification](../src/model/inkling_prefill.ab) operate on rows in
batches and keep sequential convolution histories. Large prefill batches
segment KV stores and attention so sliding queries retain their full window.
Packed expert weights stay on device. Eligible prefill projections and
experts use int8 tensor cores; verifier kernels reuse weight loads across
rows and group the union of routed experts.

The 64-token expert tile uses int8 activations for NVFP4, Q8_0 and Q5_K.
The Q5_K kernel uses the activation sum to apply the weight block's
affine minimum. NVFP4 targets three CTAs per Ada SM and the gate/up
kernel applies SiTU before writing the down projection's input. For
aligned NVFP4 experts it also packs the down input into INT8 blocks
with one scale per 32 features.

## DSpark

[Speculation](../src/model/speculate.ab) drafts from target hidden-state taps.
The target checks the anchor plus proposals in a CUDA graph and accepts a
proposal when it matches the target argmax after the previous row. It commits
the anchor and accepted prefix, restores the corresponding convolution
snapshot, and overwrites unused KV rows later. The next anchor is the argmax
after the last committed row. [Step kernels](../src/kernels/step.ab) define the
device buffer layout.

The controller compares plain decode with cycle graphs up to the configured
proposal cap using measured costs and recent acceptance. The default cap is
two. `spec-bench` measures throughput, `spec-accept` traces proposal
acceptance, and `spec-check` reports logit margins for greedy differences.
Numerical near-ties can change the token selected by multi-row verification.
See [the oracle guide](../tools/oracle/README.md) for the correctness gates.
