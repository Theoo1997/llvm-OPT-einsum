// Minimal self-contained harness for the JSON-to-linalg demo.
// JSON -> linalg.generic -> optimized MLIR -> LLVM IR -> native binary.
// Allocates A/B/C, calls the MLIR-generated kernel via its C-interface
// wrapper, times 30 iters after 3 warmups, prints GFLOPS.
//
// Shapes match schedule.json (StableHLO einsum ik,kj->ij example):
//   A: 60 x 4096   B: 4096 x 1024   C: 60 x 1024

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

// MLIR rank-N memref descriptor expected by _mlir_ciface_* wrappers
// (matches StridedMemRefType in mlir/ExecutionEngine/CRunnerUtils.h).
template <typename T, int Rank>
struct MemRef {
  T *basePtr;
  T *data;
  int64_t offset;
  int64_t sizes[Rank];
  int64_t strides[Rank];
};

extern "C" void _mlir_ciface_gemm_demo(
    MemRef<float, 2> *A,
    MemRef<float, 2> *B,
    MemRef<float, 2> *C_init,
    MemRef<float, 2> *C_out);

static float *aligned_alloc_f32(size_t n) {
  void *p = nullptr;
  if (posix_memalign(&p, 64, n * sizeof(float)) != 0) return nullptr;
  std::memset(p, 0, n * sizeof(float));
  return static_cast<float *>(p);
}

int main() {
  constexpr int M = 60, K = 4096, N = 1024;
  constexpr int WARMUP = 3;
  constexpr int ITERS = 30;

  float *A = aligned_alloc_f32((size_t)M * K);
  float *B = aligned_alloc_f32((size_t)K * N);
  float *C = aligned_alloc_f32((size_t)M * N);
  if (!A || !B || !C) { std::fprintf(stderr, "alloc fail\n"); return 1; }

  for (size_t i = 0; i < (size_t)M * K; ++i) A[i] = 0.1f;
  for (size_t i = 0; i < (size_t)K * N; ++i) B[i] = 0.2f;

  MemRef<float, 2> refA{A, A, 0, {M, K}, {K, 1}};
  MemRef<float, 2> refB{B, B, 0, {K, N}, {N, 1}};
  MemRef<float, 2> refC{C, C, 0, {M, N}, {N, 1}};
  MemRef<float, 2> refCout = refC;

  // Warmup.
  for (int w = 0; w < WARMUP; ++w) {
    std::memset(C, 0, (size_t)M * N * sizeof(float));
    _mlir_ciface_gemm_demo(&refA, &refB, &refC, &refCout);
  }

  // Timed iterations.
  std::vector<double> ms;
  ms.reserve(ITERS);
  for (int i = 0; i < ITERS; ++i) {
    std::memset(C, 0, (size_t)M * N * sizeof(float));
    auto t0 = std::chrono::steady_clock::now();
    _mlir_ciface_gemm_demo(&refA, &refB, &refC, &refCout);
    auto t1 = std::chrono::steady_clock::now();
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  // Stats: min, median, GFLOPS at median.
  std::sort(ms.begin(), ms.end());
  double med_ms = ms[ITERS / 2];
  double min_ms = ms.front();
  double max_ms = ms.back();

  const double flops_per_call = 2.0 * (double)M * (double)N * (double)K;
  double gflops_med = flops_per_call / (med_ms * 1e-3) / 1e9;
  double gflops_best = flops_per_call / (min_ms * 1e-3) / 1e9;

  // Cheap output correctness sanity: every C[i] should equal K * 0.1 * 0.2.
  float expect = (float)K * 0.1f * 0.2f;
  double max_rel_err = 0.0;
  for (size_t i = 0; i < (size_t)M * N; ++i) {
    double d = std::abs((double)C[i] - (double)expect);
    double r = d / (double)expect;
    if (r > max_rel_err) max_rel_err = r;
  }

  std::printf("---- gemm_demo (M=%d N=%d K=%d, %d warmup + %d iters) ----\n",
              M, N, K, WARMUP, ITERS);
  std::printf("time:  min=%.3f ms  median=%.3f ms  max=%.3f ms\n",
              min_ms, med_ms, max_ms);
  std::printf("GFLOPS @ median: %.2f   GFLOPS @ best: %.2f\n",
              gflops_med, gflops_best);
  std::printf("FLOPs/call: %.0f  (= 2 * M * N * K)\n", flops_per_call);
  std::printf("output check: max_rel_err vs analytic expect=%.6f -> %s\n",
              max_rel_err, max_rel_err < 1e-4 ? "OK" : "FAIL");

  std::free(A);
  std::free(B);
  std::free(C);
  return max_rel_err < 1e-4 ? 0 : 2;
}
