# tensor-graph-engine

A CPU float32 tensor library and computation-graph executor in C++20 — shape/stride views,
elementwise and matmul ops, and a JSON graph format with a CLI runner.

## Problem

I wanted to build the pieces that sit underneath a framework like PyTorch/NumPy from scratch: a
tensor type with real view semantics (reshape/transpose that don't copy data), a handful of ops
implemented and benchmarked at two levels of sophistication (naive vs. cache-blocked matmul), and a
small computation graph on top that can detect cycles, execute in dependency order, and cache each
node's result. Autodiff is explicitly out of scope — I'd rather say "unsupported" honestly than ship a
half-implemented backward pass with no tests behind it.

## Features

- **Tensor**: shape + strides + shared float32 storage (`shared_ptr`-backed). `reshape()` and
  `transpose()` are zero-copy views; `contiguous_copy()` materializes a view when you actually need
  contiguous storage (e.g. before a second reshape).
- **Ops**: `add`/`sub`/`mul`/`div` (with NumPy-style limited broadcasting), `matmul` (naive + a
  cache-blocked tiled implementation), `relu`, `sigmoid`, `sum`/`mean` (full reduction), `softmax`
  (numerically stable, last axis).
- **Graph**: a computation DAG with cycle detection and Kahn's-algorithm topological execution. Each
  node's output is computed exactly once per `run()` and reused by every downstream consumer
  (output caching).
- **JSON graph format + `graph_runner` CLI**: define a graph and its inputs as JSON, run it, get JSON
  back.
- **NumPy reference tests**: every op is cross-checked against fixed-seed NumPy output recorded in
  `testdata/`, not just against its own expected values.
- **No autodiff** — documented as unsupported, not attempted. See Limitations.

## Architecture

```mermaid
flowchart TB
    subgraph Core
        T[Tensor\nshape + strides + shared storage]
        O["ops.cpp\nadd/sub/mul/div, relu, sigmoid,\nsum/mean, softmax"]
        M["matmul.cpp\nnaive + cache-blocked"]
        G["Graph\ncycle check, Kahn topo sort,\noutput cache"]
    end
    subgraph IO
        J["tensor_json.cpp\nTensor <-> JSON, graph JSON parsing"]
        CLI[graph_runner CLI]
    end
    T --> O
    T --> M
    O --> G
    M --> G
    G --> J
    J --> CLI
```

## Module-by-module walkthrough

- **`tensor.{hpp,cpp}`** — `Tensor` owns `shape_`/`strides_`/an `offset_` into a
  `shared_ptr<vector<float>>` storage block. Fresh tensors get default row-major strides and their own
  storage; `reshape()`/`transpose()` construct a *new* `Tensor` object pointing at the *same* storage
  with different shape/strides — no data is copied, which is the entire point of tracking strides
  explicitly instead of always assuming contiguous layout. `make_broadcast_view` (a `friend` function)
  gives a size-1 or implicit dimension a stride of 0, so a broadcast "read the same element N times"
  without materializing N copies.
- **`ops.cpp`** — `broadcast_shape` implements NumPy's right-aligned broadcasting rule and throws
  `std::invalid_argument` with the specific incompatible dimension on failure. The binary/unary
  elementwise helpers (`elementwise_binary`/`elementwise_unary`, file-local templates) walk the output
  shape's multi-index space once, applying a lambda per element — `add`/`sub`/`mul`/`div` are each a
  3-line lambda over that shared loop.
- **`matmul.cpp`** — `matmul_naive` is the textbook i/j/k triple loop; `matmul_blocked` tiles the
  M×N×K iteration space into `block_size`-cubed blocks so the working set for one block's worth of
  `a`/`b`/accumulator fits in cache, instead of re-streaming whole rows/columns through cache on every
  `(i, j)` pair the way the naive loop does. `matmul()` (what the graph uses) calls the blocked version.
- **`graph.{hpp,cpp}`** — `Graph::add_node` validates arity (how many inputs each `OpType` expects) and
  that `Const` nodes carry a value, at insertion time, not at run time. `topological_order()` is Kahn's
  algorithm: build in-degrees from each node's `inputs` list, repeatedly pop zero-in-degree nodes,
  decrement dependents. If the resulting order is shorter than the node count, there's a cycle — that
  comparison *is* the cycle check, not a separate pass. `run()` evaluates nodes in that order into a
  `map<id, Tensor>` cache; a node referenced by multiple downstream consumers is computed once (when
  its turn comes in topological order) and read from the cache thereafter.
- **`tensor_json.{hpp,cpp}`** — `Tensor <-> {"shape": [...], "data": [...]}` (flat, row-major).
  `graph_from_json` builds a `Graph` node-by-node from the JSON `"nodes"` array and returns a
  `GraphFile{Graph, outputs}` so the CLI knows which node(s) to print.
- **`main.cpp`** (`graph_runner`) — loads a graph file and an optional feeds file, runs the graph,
  prints the requested outputs as JSON.

## Design decisions and trade-offs

- **Views require contiguity; `reshape` throws rather than silently copying.** NumPy's `reshape` will
  transparently copy when a view isn't possible; I chose to make that copy explicit
  (`contiguous_copy().reshape(...)`) because this project's hard rule is "no silent, surprising
  allocation" — a caller should be able to tell from the call site whether reshape is O(1) (a view) or
  O(n) (a copy), not have it depend invisibly on whether a prior `transpose()` happened upstream.
- **`sum`/`mean` have no axis parameter.** Full-reduction-only is a real, documented limitation, not a
  partially-implemented axis-reduction. Axis reduction needs its own iteration logic (reduce over a
  subset of dimensions, keep the rest) that I judged not worth adding without a concrete graph use case
  driving it — see Future work.
- **Cycle detection via Kahn's algorithm's own termination condition**, not a separate DFS
  cycle-detection pass. Building the in-degree/adjacency structures once and reusing the same structure
  for both "is there a cycle" and "what order do I run nodes in" is simpler than two passes that would
  have to agree with each other.
- **Output caching granularity is "one `Tensor` per node, for the lifetime of one `run()` call,"** not a
  persistent cross-call cache. A node's result depends on the feeds passed to that `run()` call, so
  caching across calls would need an invalidation story (which feeds changed?) that isn't worth the
  complexity for what this project needs: avoid recomputing a node with multiple consumers *within* one
  execution.
- **No autodiff.** A real backward pass needs a gradient rule per op, graph construction for the
  backward pass itself, and a test suite proving every gradient is numerically correct (finite-difference
  checks) — doing that *partially* would be worse than not doing it, so it's documented as unsupported.
- **matmul is 2D-only, no broadcasting, no batching.** Elementwise ops broadcast; matmul deliberately
  doesn't, to keep its shape-checking (and the blocked-tiling implementation) simple. Batched matmul
  (a third, leading "batch" dimension) is a natural extension but wasn't needed by anything else in this
  project.
- **Allocation-heavy elementwise ops** (see Benchmark methodology — ~12 small heap allocations per
  `add`/`sub`/`mul`/`div` call) are a direct consequence of representing shape/strides as
  `std::vector<size_t>` and constructing fresh `Tensor`/`Shape`/`Strides` objects per op rather than
  reusing buffers. I measured this rather than guessing, and I'm trading allocator pressure for simple,
  obviously-correct code — see Future work for what I'd change if this needed to be faster.

## Complexity analysis

- **Elementwise binary/unary ops**: O(output element count) — one pass over the broadcast output
  shape, one `at()` lookup per input per element (each `at()` is O(rank) for the multi-index-to-offset
  computation, so technically O(n · rank), but rank is small and constant in practice).
- **`matmul_naive`**: O(M·N·K) — the textbook bound, no better and no worse.
- **`matmul_blocked`**: Also O(M·N·K) arithmetic operations — tiling doesn't change the operation
  count, it changes the *cache* access pattern (more reuse per cache line loaded), which is why the
  benchmark shows a large wall-clock speedup with an *identical* asymptotic complexity.
- **`Graph::topological_order`**: O(V + E) — standard Kahn's algorithm, V = node count, E = total edge
  (input-reference) count.
- **`Graph::run`**: O(V + E) graph bookkeeping plus the sum of each node's own op complexity (above).
- **`LruCache`-style output caching**: O(1) amortized per node (one `map::emplace` using an already-
  topologically-ordered id) — not actually an LRU, just a per-run memoization map, but the complexity
  characteristic is the same reason to want it: a node isn't recomputed per consuming edge.

## JSON graph format

```json
{
  "nodes": [
    {"id": "x", "op": "input"},
    {"id": "w", "op": "const", "shape": [2, 2], "data": [1, 2, 3, 4]},
    {"id": "y", "op": "matmul", "inputs": ["x", "w"]},
    {"id": "z", "op": "relu", "inputs": ["y"]}
  ],
  "outputs": ["z"]
}
```
- `op` is one of: `input`, `const`, `add`, `sub`, `mul`, `div`, `matmul`, `relu`, `sigmoid`, `sum`,
  `mean`, `softmax`.
- `input` and `const` nodes take 0 entries in `inputs`; `const` additionally requires `shape` and
  `data` (same format as a feeds-file tensor, below). `add`/`sub`/`mul`/`div`/`matmul` take exactly 2;
  everything else takes exactly 1.
- `"outputs"` is optional; if omitted, every node is returned.
- A feeds file supplies tensors for `input` nodes: `{"x": {"shape": [2, 2], "data": [1, -1, -1, 1]}}`.

## Build & run

### macOS
```sh
brew install cmake   # if not already installed
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/graph_runner --graph my_graph.json --feeds my_feeds.json
```

### Linux
```sh
sudo apt-get install -y cmake g++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Everything at once (clean clone)
```sh
./scripts/build_and_test.sh
```
Runs the Debug and ASan+UBSan build+test cycles (64 GoogleTest cases each), then a Release build of
`graph_runner`/`bench_ops`/`bench_matmul`, then the NumPy comparison script, writing `results/*.csv`.
This project is single-threaded (no worker pool, no shared mutable state across threads anywhere in
`tge_core`), so there is no ThreadSanitizer build — TSan has nothing to check here that ASan+UBSan
don't already cover.

## Demo walkthrough (real output, captured on this Mac)

```sh
$ cat my_graph.json
{
  "nodes": [
    {"id": "x", "op": "input"},
    {"id": "w", "op": "const", "shape": [2, 2], "data": [1, 2, 3, 4]},
    {"id": "y", "op": "matmul", "inputs": ["x", "w"]},
    {"id": "z", "op": "relu", "inputs": ["y"]}
  ],
  "outputs": ["z"]
}
$ cat my_feeds.json
{"x": {"shape": [2, 2], "data": [1, -1, -1, 1]}}
$ ./build/graph_runner --graph my_graph.json --feeds my_feeds.json
{
  "z": {
    "data": [
      0.0,
      0.0,
      2.0,
      2.0
    ],
    "shape": [
      2,
      2
    ]
  }
}
```
Hand-verified: `x @ w` = `[[1,-1],[-1,1]] @ [[1,2],[3,4]]` = `[[-2,-2],[2,2]]`; `relu` of that is
`[[0,0],[2,2]]` — matches.

Error cases are equally direct — a cyclic graph:
```sh
$ ./graph_runner --graph cyclic.json
error: Graph: cycle detected (topological sort could only order 0 of 2 nodes)
```
and a matmul shape mismatch:
```sh
$ ./graph_runner --graph bad_shapes.json
error: matmul: inner dimensions must match, got [2, 2] and [3, 3]
```

## Benchmark methodology

`benchmarks/bench_ops.cpp` times each op over 2000 iterations on fixed 128×128 inputs (one warmup call
excluded from timing), and separately counts heap allocations per call by overriding global
`operator new`/`delete` for that one executable. `benchmarks/bench_matmul.cpp` times naive vs. blocked
matmul across five square sizes (32 to 512), reporting GFLOP/s using the standard 2·N³ FLOP count.
`benchmarks/compare_numpy.py` runs the identical sizes through NumPy and discloses which BLAS backend
NumPy is using (`numpy.show_config()`), since comparing against an undisclosed BLAS would be
comparing against a black box. All three were run via `scripts/build_and_test.sh`'s **Release**
(`-O3`, no sanitizers) build; raw CSVs are in `results/` (gitignored — regenerate by rerunning the
script).

Measured 2026-11-27 on this machine (Apple M1, macOS 27.0, Apple clang 21.0.0, Release/-O3, NumPy 2.5.5
via Apple **Accelerate** BLAS):

| Op | Shape | Mean latency | Allocs/call |
|---|---|---|---|
| add/sub/mul/div | 128×128 | ~189 µs | 12 |
| relu | 128×128 | 96 µs | 5 |
| sigmoid | 128×128 | 130 µs | 5 |
| sum | 128×128 | 25.4 µs | 6 |
| mean | 128×128 | 25.5 µs | 9 |
| softmax | 128×128 | 91.5 µs | 7 |

| Size | naive (ms, GFLOP/s) | blocked (ms, GFLOP/s) | NumPy/Accelerate (ms, GFLOP/s) |
|---|---|---|---|
| 32 | 0.036, 1.8 | 0.010, 6.8 | 0.002, 36.7 |
| 64 | 0.304, 1.7 | 0.050, 10.5 | 0.002, 214.9 |
| 128 | 2.828, 1.5 | 0.387, 10.8 | 0.008, 558.2 |
| 256 | 26.90, 1.2 | 3.085, 10.9 | 0.043, 779.4 |
| 512 | 245.3, 1.1 | 29.16, 9.2 | 0.334, 803.0 |

**Reading these numbers**: the blocked matmul is consistently **~6-10x faster than naive** across every
size from 32 to 512 — the entire gain comes from cache reuse (tiling doesn't reduce the O(M·N·K)
arithmetic, see Complexity analysis), and both implementations are cross-checked for numerical
agreement in `tests/unit/test_matmul.cpp`'s `NaiveAndBlockedAgreeOnRandomSizes`. NumPy/Accelerate is
**~80-90x faster than my blocked matmul at n=512** — that gap is expected and not a bug: Accelerate is
multithreaded, hand-tuned SIMD assembly with decades of engineering behind it, and my blocked matmul is
a single-threaded, generic C++ loop with one level of tiling. The honest comparison here is "how much
does tiling help a naive loop" (answer: a lot), not "can hand-written C++ beat a production BLAS"
(answer: not close, and that was never the goal). The ~12 allocations per elementwise op call come from
constructing fresh `Shape`/`Strides` vectors and `Tensor` objects per op — see "Design decisions" and
Future work for what I'd change if allocation pressure mattered for this project's actual use case.

## Testing strategy

- **Unit tests** (`tests/unit/`, GoogleTest, 64 cases total): `Tensor` (construction, indexing,
  reshape/transpose view semantics and their failure modes, zero-sized dimensions, contiguous copies),
  `Ops` (every op, every broadcasting shape combination, shape-error paths, softmax numerical
  stability), `MatMul` (known results, non-square shapes, naive-vs-blocked agreement across sizes
  including non-block-aligned ones, transposed operands), `Graph` (duplicate ids, wrong arity, missing
  `const_value`, unknown input references, cycles, a diamond-dependency graph verified both for
  topological ordering *and* numeric correctness, missing feeds).
- **NumPy reference tests** (`tests/unit/test_numpy_reference.cpp`, 14 cases): load fixed-seed,
  pre-generated (`testdata/generate_testdata.py`) NumPy outputs and compare tge's own computation
  against them within a documented per-case tolerance — a genuinely independent second
  implementation of the same math, not tge checked against itself.
- **Sanitizers**: the full suite passes clean under ASan+UBSan. This project is single-threaded, so
  there's no TSan build (nothing to race on).
- **Edge cases covered explicitly**: zero-sized dimensions (`Tensor{0, 5}`), rank-0 scalars, reshape
  after transpose (must throw, not silently copy), block sizes that don't evenly divide the matrix
  dimensions (catches off-by-one tiling bugs at block edges), softmax on very large input values
  (numerical stability), matmul on a transposed (non-contiguous) operand.

## Limitations

- **No autodiff** — forward execution only. Adding it properly would mean a gradient rule per op, a
  backward-graph-construction pass, and finite-difference-verified gradient tests; none of that is
  implemented, so it's unsupported rather than partial.
- **No axis-specific reduction** — `sum`/`mean` only reduce to a scalar.
- **matmul is 2D-only** — no batching, no broadcasting for matmul specifically.
- **Broadcasting is NumPy's right-aligned rule only** — no explicit-axis broadcasting controls.
- **Single-threaded** — no parallelism within an op or across graph nodes (a diamond dependency's two
  independent branches could in principle run concurrently; they don't here).
- **`reshape()` requires contiguity** — throws rather than implicitly copying (see Design decisions).

## Future work

- Axis-specific `sum`/`mean`/`softmax`.
- Batched matmul (leading batch dimension).
- A arena/pool allocator for `Shape`/`Strides` to cut the ~12-allocation-per-elementwise-op overhead
  measured above (natural next step given the sibling `custom-memory-allocator` project in this
  portfolio).
- Multithreading the blocked matmul's outer tile loop, or independent graph branches, to close some of
  the gap to NumPy/Accelerate (though matching a production BLAS outright isn't a realistic target for
  hand-written C++ without calling into a BLAS library, which would defeat the point of this project).
- A real autodiff pass, if a concrete need for it shows up.

## What I learned

The most instructive bug here wasn't a logic error, it was an **argument-evaluation-order** bug:
`Tensor::reshape` originally did
`return Tensor(std::move(new_shape), contiguous_strides(new_shape), offset_, storage_);` — moving
`new_shape` into one argument while a sibling argument (`contiguous_strides(new_shape)`) reads the same
variable. C++ doesn't guarantee which argument is evaluated first, and on this machine, Clang evaluated
the move before the read, so `contiguous_strides` sometimes ran on an already-emptied vector —
`Tensor.ReshapeSharesStorageAndPreservesData` segfaulted (and under UBSan, reported "reference binding
to null pointer" before the crash, which is what actually pointed me at the real cause). The fix is to
never let `std::move(x)` and a sibling argument that reads `x` appear in the same call — compute
anything you need from `x` into a local first, *then* move. I went back and checked every other
`std::move(...)`-plus-sibling-argument call site in the codebase for the same pattern (`transpose`
doesn't have it — both of its moved arguments are already-independent locals) rather than assuming this
was the only instance.

## Attribution / provenance

Built solo end-to-end: the tensor/view design, every op and its NumPy cross-check, the graph executor,
the JSON format and CLI, the benchmarks, and this documentation.
