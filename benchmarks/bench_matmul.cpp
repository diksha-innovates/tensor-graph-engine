// Compares naive vs. cache-blocked matmul across a range of square
// sizes, printing raw CSV (size,variant,mean_latency_ms,gflops) to
// stdout. See README "Benchmark methodology" for the measured
// numbers and how they were produced.
#include <chrono>
#include <cstdio>

#include "tge/matmul.hpp"

namespace {
using Clock = std::chrono::steady_clock;
}  // namespace

int main() {
  using namespace tge;
  std::printf("size,variant,mean_latency_ms,gflops\n");

  const std::size_t sizes[] = {32, 64, 128, 256, 512};
  for (std::size_t n : sizes) {
    Tensor a(Shape{n, n});
    Tensor b(Shape{n, n});
    for (std::size_t i = 0; i < a.numel(); ++i) a.raw_data()[i] = static_cast<float>(i % 17) - 8.0f;
    for (std::size_t i = 0; i < b.numel(); ++i) b.raw_data()[i] = static_cast<float>(i % 19) - 9.0f;

    // 2*N^3 floating-point ops (one multiply + one add per inner-loop
    // step) is the standard way to report matmul throughput.
    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    const int iterations = n <= 128 ? 20 : 5;

    auto bench = [&](const char* name, auto&& fn) {
      fn();  // warmup
      auto start = Clock::now();
      for (int i = 0; i < iterations; ++i) fn();
      auto end = Clock::now();
      double total_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() /
                         1000.0;
      double mean_ms = total_ms / iterations;
      double gflops = (flops / (mean_ms / 1000.0)) / 1e9;
      std::printf("%zu,%s,%.4f,%.3f\n", n, name, mean_ms, gflops);
    };

    bench("naive", [&] { return matmul_naive(a, b); });
    bench("blocked", [&] { return matmul_blocked(a, b); });
  }
  return 0;
}
