// Measures per-call latency and heap allocation count for each
// elementwise/activation/reduction op, on fixed shapes, and prints a
// raw CSV to stdout (redirect to a file -- see scripts/build_and_test.sh
// and README "Benchmark methodology"). Allocation counting overrides
// global operator new/delete for this executable only (a dedicated
// benchmark binary, not linked into graph_runner or the test suite),
// so it doesn't affect anything else in the project.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#include "tge/matmul.hpp"
#include "tge/ops.hpp"

namespace {
std::size_t g_alloc_count = 0;
}  // namespace

void* operator new(std::size_t size) {
  ++g_alloc_count;
  void* p = std::malloc(size);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
void run_bench(const char* op_name, const char* shape_desc, int iterations, Fn&& fn) {
  // One warmup call outside the timed/counted region.
  fn();

  g_alloc_count = 0;
  auto start = Clock::now();
  for (int i = 0; i < iterations; ++i) {
    fn();
  }
  auto end = Clock::now();
  double total_us =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1000.0;
  double mean_us = total_us / iterations;
  double allocs_per_call = static_cast<double>(g_alloc_count) / iterations;
  std::printf("%s,%s,%d,%.3f,%.3f\n", op_name, shape_desc, iterations, mean_us, allocs_per_call);
}

}  // namespace

int main() {
  using namespace tge;
  std::printf("op,shape,iterations,mean_latency_us,allocs_per_call\n");

  const int iters = 2000;
  Tensor a(Shape{128, 128});
  Tensor b(Shape{128, 128});
  for (std::size_t i = 0; i < a.numel(); ++i) a.raw_data()[i] = static_cast<float>(i % 13) - 6.0f;
  for (std::size_t i = 0; i < b.numel(); ++i) b.raw_data()[i] = static_cast<float>(i % 11) - 5.0f;

  run_bench("add", "128x128", iters, [&] { return add(a, b); });
  run_bench("sub", "128x128", iters, [&] { return sub(a, b); });
  run_bench("mul", "128x128", iters, [&] { return mul(a, b); });
  run_bench("div", "128x128", iters, [&] { return div(a, b); });
  run_bench("relu", "128x128", iters, [&] { return relu(a); });
  run_bench("sigmoid", "128x128", iters, [&] { return sigmoid(a); });
  run_bench("sum", "128x128", iters, [&] { return sum(a); });
  run_bench("mean", "128x128", iters, [&] { return mean(a); });
  run_bench("softmax", "128x128", iters, [&] { return softmax(a); });

  Tensor small_a(Shape{16, 16});
  Tensor small_b(Shape{16, 16});
  run_bench("matmul_naive", "16x16", iters, [&] { return matmul_naive(small_a, small_b); });
  run_bench("matmul_blocked", "16x16", iters, [&] { return matmul_blocked(small_a, small_b); });

  return 0;
}
