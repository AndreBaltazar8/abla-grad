// Harness for the train_hgemm task (do not edit from a candidate): every matrix product of one Qwen3-1.7B training
// step (batch 2 x 512 tokens, recompute on), deduplicated with its count a step, plus irregular shapes checked for
// correctness only (MoE expert rows, unaligned leading dimensions, K not a multiple of 32).
//
// Correctness: at sampled outputs (always including the last row and column) both kernels are compared with the exact
// product in double precision; the candidate's RMS error may not exceed 1.5x the reference's (bf16 operand rounding
// is allowed, anything coarser is not), and every output must be finite and close to the reference's.
// Speed: each shape is timed with CUDA events, weighted by its count; the result is the reference's total time over
// the candidate's.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

typedef void (*Launch)(const float *A, const float *B, float *C, unsigned M, unsigned N, unsigned K, unsigned lda,
    unsigned ldb, unsigned ldc, unsigned transA, unsigned transB, unsigned long long sA, unsigned long long sB,
    unsigned long long sC, float alpha, float beta, unsigned batches, unsigned aDiv, unsigned bDiv);
void launch_reference(const float *A, const float *B, float *C, unsigned M, unsigned N, unsigned K, unsigned lda,
    unsigned ldb, unsigned ldc, unsigned transA, unsigned transB, unsigned long long sA, unsigned long long sB,
    unsigned long long sC, float alpha, float beta, unsigned batches, unsigned aDiv, unsigned bDiv);
void launch_candidate(const float *A, const float *B, float *C, unsigned M, unsigned N, unsigned K, unsigned lda,
    unsigned ldb, unsigned ldc, unsigned transA, unsigned transB, unsigned long long sA, unsigned long long sB,
    unsigned long long sC, float alpha, float beta, unsigned batches, unsigned aDiv, unsigned bDiv);

struct Shape {
    const char *name;
    unsigned M, N, K, lda, ldb, ldc, transA, transB, batches, aDiv, bDiv;
    float alpha, beta;
    double count;  // calls a training step; 0: correctness only
};

static unsigned rng = 12345;
static float uniform() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

int main() {
    const unsigned R = 1024, D = 2048, KD = 1024, F = 6144, T = 512, hd = 128, BH = 32, V = 16384;
    const double L = 28, vocabParts = 151936.0 / V;
    const Shape shapes[] = {
        // linear: y[R, out] = x[R, in] W[out, in]^T, forward and recomputed forward
        {"fwd 2048->2048 (q, o)", R, D, D, D, D, D, 0, 1, 1, 1, 1, 1.0f, 0.0f, 4 * L},
        {"fwd 2048->1024 (k, v)", R, KD, D, D, D, KD, 0, 1, 1, 1, 1, 1.0f, 0.0f, 4 * L},
        {"fwd 2048->6144 (gate, up)", R, F, D, D, D, F, 0, 1, 1, 1, 1, 1.0f, 0.0f, 4 * L},
        {"fwd 6144->2048 (down)", R, D, F, F, F, D, 0, 1, 1, 1, 1, 1.0f, 1.0f, 2 * L},
        {"fwd lm head (vocab part)", R, V, D, D, D, V, 0, 1, 1, 1, 1, 1.0f, 0.0f, vocabParts},
        // its backward: dx[R, in] (+)= dy[R, out] W[out, in]; dW[out, in] += dy^T x
        {"dx 2048<-2048 (q, o)", R, D, D, D, D, D, 0, 0, 1, 1, 1, 1.0f, 0.0f, 2 * L},
        {"dx 2048<-1024 (k, v)", R, D, KD, KD, D, D, 0, 0, 1, 1, 1, 1.0f, 1.0f, 2 * L},
        {"dx 2048<-6144 (gate, up)", R, D, F, F, D, D, 0, 0, 1, 1, 1, 1.0f, 1.0f, 2 * L},
        {"dx 6144<-2048 (down)", R, F, D, D, F, F, 0, 0, 1, 1, 1, 1.0f, 0.0f, L},
        {"dx lm head (vocab part)", R, D, V, V, D, D, 0, 0, 1, 1, 1, 1.0f, 1.0f, vocabParts},
        {"dW 2048x2048 (q, o)", D, D, R, D, D, D, 1, 0, 1, 1, 1, 1.0f, 1.0f, 2 * L},
        {"dW 1024x2048 (k, v)", KD, D, R, KD, D, D, 1, 0, 1, 1, 1, 1.0f, 1.0f, 2 * L},
        {"dW 6144x2048 (gate, up)", F, D, R, F, D, D, 1, 0, 1, 1, 1, 1.0f, 1.0f, 2 * L},
        {"dW 2048x6144 (down)", D, F, R, D, F, F, 1, 0, 1, 1, 1, 1.0f, 1.0f, L},
        {"dW lm head (vocab part)", V, D, R, V, D, D, 1, 0, 1, 1, 1, 1.0f, 1.0f, vocabParts},
        // attention, 32 (batch, head) matrices, two query heads to a k/v head
        {"scores q k^T", T, T, hd, hd, hd, T, 0, 1, BH, 1, 2, 0.0883883f, 0.0f, 2 * L},
        {"p v", T, hd, T, T, hd, hd, 0, 0, BH, 1, 2, 1.0f, 0.0f, 2 * L},
        {"dp = do v^T", T, T, hd, hd, hd, T, 0, 1, BH, 1, 2, 1.0f, 0.0f, L},
        {"dv = p^T do", T, hd, T, T, hd, hd, 1, 0, BH, 1, 1, 1.0f, 0.0f, L},
        {"dq = dp k", T, hd, T, T, hd, hd, 0, 0, BH, 1, 2, 0.0883883f, 0.0f, L},
        {"dk = dp^T q", T, hd, T, T, hd, hd, 1, 0, BH, 1, 1, 0.0883883f, 0.0f, L},
        // correctness only: few rows (MoE experts), odd sizes, unaligned leading dimensions, every transpose
        {"odd nt", 37, 200, 72, 75, 77, 203, 0, 1, 1, 1, 1, 1.0f, 0.5f, 0},
        {"odd nn", 37, 200, 72, 75, 205, 203, 0, 0, 1, 1, 1, 0.7f, 0.0f, 0},
        {"odd tn", 130, 67, 45, 133, 70, 71, 1, 0, 3, 1, 3, 1.0f, 1.0f, 0},
        {"odd tt", 130, 67, 45, 133, 49, 71, 1, 1, 4, 2, 1, 1.0f, 0.0f, 0},
        {"one row", 1, 2048, 2048, 2048, 2048, 2048, 0, 1, 1, 1, 1, 1.0f, 0.0f, 0},
    };
    double refTotal = 0, candTotal = 0;
    bool ok = true;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const Shape &s : shapes) {
        // operand extents: op(A) is M x K, stored [K][lda] when transposed, else [M][lda]
        const size_t aRows = s.transA ? s.K : s.M, bRows = s.transB ? s.N : s.K;
        const size_t aMat = aRows * s.lda, bMat = bRows * s.ldb, cMat = (size_t)s.M * s.ldc;
        const size_t aCount = s.batches / s.aDiv, bCount = s.batches / s.bDiv;
        std::vector<float> ha(aMat * aCount), hb(bMat * bCount), hc(cMat * s.batches);
        for (auto &v : ha) v = uniform();
        for (auto &v : hb) v = uniform();
        for (auto &v : hc) v = uniform();
        float *a, *b, *c0, *cr, *cc;
        if (cudaMalloc(&a, ha.size() * 4) || cudaMalloc(&b, hb.size() * 4) || cudaMalloc(&c0, hc.size() * 4) ||
            cudaMalloc(&cr, hc.size() * 4) || cudaMalloc(&cc, hc.size() * 4)) {
            printf("RESULT: HARNESS ERROR: out of GPU memory (not the kernel's fault)\n");
            return 2;
        }
        cudaMemcpy(a, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(c0, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
        auto run = [&](Launch launch, float *c) {
            launch(a, b, c, s.M, s.N, s.K, s.lda, s.ldb, s.ldc, s.transA, s.transB, aMat, bMat, cMat, s.alpha, s.beta,
                s.batches, s.aDiv, s.bDiv);
        };
        cudaMemcpy(cr, c0, hc.size() * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(cc, c0, hc.size() * 4, cudaMemcpyDeviceToDevice);
        run(launch_reference, cr);
        run(launch_candidate, cc);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("RESULT: FAIL: %s: CUDA error %s\n", s.name, cudaGetErrorString(err));
            return 1;
        }
        std::vector<float> outR(hc.size()), outC(hc.size());
        cudaMemcpy(outR.data(), cr, hc.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(outC.data(), cc, hc.size() * 4, cudaMemcpyDeviceToHost);
        // exact values at sampled outputs, the last row and column of the last batch among them
        double errR = 0, errC = 0, mag = 0;
        const int samples = 384;
        for (int i = 0; i < samples; ++i) {
            unsigned bt = rng % s.batches, m = (rng >> 3) % s.M, n = (rng >> 11) % s.N;
            uniform();
            if (i == 0) { bt = s.batches - 1; m = s.M - 1; n = s.N - 1; }
            if (i == 1) { bt = 0; m = 0; n = s.N - 1; }
            if (i == 2) { bt = s.batches - 1; m = s.M - 1; n = 0; }
            const float *A = ha.data() + (bt / s.aDiv) * aMat, *B = hb.data() + (bt / s.bDiv) * bMat;
            double sum = 0;
            for (unsigned k = 0; k < s.K; ++k) {
                const double x = s.transA ? A[(size_t)k * s.lda + m] : A[(size_t)m * s.lda + k];
                const double y = s.transB ? B[(size_t)n * s.ldb + k] : B[(size_t)k * s.ldb + n];
                sum += x * y;
            }
            const size_t at = bt * cMat + (size_t)m * s.ldc + n;
            const double exact = s.alpha * sum + s.beta * hc[at];
            errR += (outR[at] - exact) * (outR[at] - exact);
            errC += (outC[at] - exact) * (outC[at] - exact);
            mag += exact * exact;
        }
        errR = sqrt(errR / mag);
        errC = sqrt(errC / mag);
        // every output (padding between rows must stay untouched): finite and near the reference
        double diff = 0, norm = 0, worst = 0;
        bool finite = true, padding = true;
        for (unsigned bt = 0; bt < s.batches; ++bt)
            for (unsigned m = 0; m < s.M; ++m)
                for (unsigned n = 0; n < s.ldc; ++n) {
                    const size_t at = bt * cMat + (size_t)m * s.ldc + n;
                    if (n >= s.N) {
                        if (outC[at] != hc[at]) padding = false;
                        continue;
                    }
                    if (!std::isfinite(outC[at])) finite = false;
                    const double d = (double)outC[at] - outR[at];
                    diff += d * d;
                    norm += (double)outR[at] * outR[at];
                    worst = fmax(worst, fabs(d));
                }
        const double rel = sqrt(diff / norm), rms = sqrt(norm / ((double)s.batches * s.M * s.N));
        const bool pass = finite && padding && errC <= 1.5 * errR + 1e-7 && rel <= 4 * errR + 1e-6 && worst <= 40 * errR * rms + 1e-5;
        double tR = 0, tC = 0;
        if (pass && s.count > 0) {
            for (int which = 0; which < 2; ++which) {
                Launch launch = which ? launch_candidate : launch_reference;
                float *c = which ? cc : cr;
                run(launch, c);
                cudaEventRecord(e0);
                run(launch, c);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float once;
                cudaEventElapsedTime(&once, e0, e1);
                const int reps = once > 0 ? (int)fmax(3, fmin(200, 20.0 / once)) : 200;
                float best = 1e30f;
                for (int rep = 0; rep < 3; ++rep) {
                    cudaEventRecord(e0);
                    for (int i = 0; i < reps; ++i) run(launch, c);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms;
                    cudaEventElapsedTime(&ms, e0, e1);
                    best = fminf(best, ms / reps);
                }
                (which ? tC : tR) = best;
            }
            err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                printf("RESULT: FAIL: %s: CUDA error while timing: %s\n", s.name, cudaGetErrorString(err));
                return 1;
            }
            refTotal += tR * s.count;
            candTotal += tC * s.count;
        }
        const double flops = 2.0 * s.M * s.N * s.K * s.batches;
        printf("%-26s M%u N%u K%u x%u %s%s  %s  error %.2e (reference %.2e)  diff %.1e", s.name, s.M, s.N, s.K, s.batches,
            s.transA ? "T" : "N", s.transB ? "T" : "N", pass ? "ok  " : "FAIL", errC, errR, rel);
        if (pass && s.count > 0)
            printf("  %8.3f ms vs %8.3f ms  %6.1f TFLOPS  %.3fx", tC, tR, flops / tC / 1e9, tR / tC);
        printf("%s\n", finite ? (padding ? "" : "  (wrote past column N)") : "  (non-finite outputs)");
        if (!pass) ok = false;
        cudaFree(a);
        cudaFree(b);
        cudaFree(c0);
        cudaFree(cr);
        cudaFree(cc);
        if (!ok) break;
    }
    if (!ok) {
        printf("RESULT: FAIL: wrong results (see the FAIL line above)\n");
        return 1;
    }
    printf("step matmul time: candidate %.2f ms, reference %.2f ms\n", candTotal, refTotal);
    printf("RESULT: PASS speedup %.3fx\n", refTotal / candTotal);
    return 0;
}
