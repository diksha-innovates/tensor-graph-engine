# Interview Questions — tensor-graph-engine

Grounded in this repo's actual code (file:function citations throughout). Written in my own voice, as
if I were explaining this project in an interview.

## A. Pitch scripts & architecture overview

**1. Give me the 60-second pitch.**
It's a CPU float32 tensor library plus a small computation-graph executor, in C++20. `Tensor`
(`tensor.hpp`) tracks shape, strides, and an offset into shared storage, so `reshape`/`transpose` are
zero-copy views, not data copies. On top of that, `ops.cpp` implements elementwise ops with NumPy-style
broadcasting, activations, reductions, and softmax; `matmul.cpp` has both a naive triple loop and a
cache-blocked tiled version, benchmarked against each other and against NumPy/Accelerate. `graph.cpp`
is a computation DAG: Kahn's algorithm both detects cycles and produces an execution order, and each
node's result is cached for the duration of one `run()` call so a node with multiple consumers is
computed once. `tensor_json.cpp` plus a `graph_runner` CLI let you define a graph and its inputs as
JSON and get JSON back. No autodiff — documented as unsupported rather than half-built.

**2. Give me the 3-minute version.**
Start with the four layers: `Tensor` (storage + views), `ops`/`matmul` (the actual math), `Graph`
(dependency ordering + execution), `tensor_json` + `graph_runner` (the JSON interface). The most
interesting design point is that `Tensor` separates shape from strides explicitly — a fresh tensor gets
default row-major strides, but `transpose()` permutes strides without touching data, producing a
non-contiguous view. That's why `reshape()` requires contiguity and throws otherwise instead of
silently copying the way NumPy's `reshape` sometimes does: I wanted the cost of an operation to be
visible at the call site. Testing has two tiers: GoogleTest unit tests (64 cases) that test tge's
behavior directly, and a separate NumPy-reference tier (`tests/unit/test_numpy_reference.cpp`) that
loads fixed-seed NumPy output recorded in `testdata/` and checks tge's math against a genuinely
independent second implementation — not tge checked against itself. The benchmark story is honest on
purpose: blocked matmul beats naive matmul by 6-10x (pure cache-reuse effect, same O(M·N·K) arithmetic),
but it's 80-90x slower than NumPy's Accelerate-backed matmul at n=512, and I say so in the README rather
than cherry-picking a size where the gap looks smaller. The most interesting bug I found during this
build was an argument-evaluation-order bug in `Tensor::reshape` — moving a variable in one function
argument while a sibling argument read the same variable, which is unspecified-order UB that happened
to crash on this machine's compiler. I'd walk through that as the debugging story (see section H).

**3. Walk me through the architecture, module by module.**
See the README "Module-by-module walkthrough" — I'd read from it directly: `tensor.cpp` (storage +
views), `ops.cpp` (broadcasting elementwise/unary/reduction ops), `matmul.cpp` (naive + blocked),
`graph.cpp` (DAG, cycle detection, topological execution, output caching), `tensor_json.cpp` (I/O),
`main.cpp` (`graph_runner` CLI).

## B. Module deep-dives

**4. Why does `Tensor` store `strides_` explicitly instead of always deriving them from `shape_`?**
Because `transpose()` needs to produce a view where the *logical* shape differs from a simple
row-major layout over the underlying data — swapping two strides (and the corresponding shape entries)
gives you a transposed view without touching a single float. If strides were always derived
mechanically from shape, there would be no way to represent "this tensor's shape is `{3, 2}` but its
data is still laid out as the original `{2, 3}`" — which is exactly what a zero-copy transpose is.

**5. What does `is_contiguous()` actually check, and why does it matter?**
It compares `strides_` against `contiguous_strides(shape_)` — the default row-major strides for the
current shape (`tensor.cpp`). It matters because `reshape()` and the fast path of `contiguous_copy()`
both branch on it: a contiguous tensor's flat buffer can be read/written positionally (`raw_data()`),
but a non-contiguous view (post-transpose) can't — you have to walk it index-by-index through
`at()`/`flat_offset()` to get the right elements in the right logical order.

**6. Walk me through what `reshape()` does and why it throws instead of copying.**
It checks `is_contiguous()` (throws if not) and that the new shape has the same element count (throws
if not), then returns a new `Tensor` sharing the same storage with `contiguous_strides(new_shape)` and
the original `offset_`. It throws on non-contiguous input, rather than transparently materializing a
copy the way NumPy sometimes does, because I wanted reshape's cost to be visible and predictable at the
call site: if you want to reshape a transposed tensor, you call `contiguous_copy().reshape(...)`
explicitly, and the O(n) cost is right there in the code, not hidden inside `reshape` depending on
whatever view history the tensor happens to have.

**7. What does `make_broadcast_view` actually do, and why is it a `friend` function instead of a
`Tensor` member?**
It builds a `Tensor` with the *same* storage as its input but with shape stretched to `target_shape`,
giving any dimension that's being broadcast (size 1, or implicitly added on the left) a stride of 0 —
so iterating that broadcast view re-reads the same underlying element instead of copying it N times.
It's a free function (declared in `tensor.hpp`, defined in `tensor.cpp`) rather than a public method
because it's an implementation detail specifically for `ops.cpp`'s binary ops — not something a
`Tensor` user should call directly (there's no shape validation of "does this actually make sense for
my use case" beyond the broadcast-compatibility check itself). It needs `friend` access because it
reads `t.shape_`/`t.strides_`/`t.offset_`/`t.storage_` directly rather than through public accessors,
which would otherwise require exposing strides/offset publicly for a one-call-site use.

**8. Why do `elementwise_binary`/`elementwise_unary` in `ops.cpp` live in an anonymous namespace as
templates over a lambda, instead of four separate hand-written loops for add/sub/mul/div?**
Because the loop structure — broadcast the inputs, walk the output shape's multi-index space,
apply an operation per element — is identical for all four; only the one-line arithmetic differs. A
template over the operation (a lambda) means `add`/`sub`/`mul`/`div` are each a single line
(`elementwise_binary(a, b, [](float x, float y) { return x + y; })`), and a bug in the iteration logic
itself only has one place to be fixed, not four.

**9. Why does `matmul_naive` and `matmul_blocked` both force their inputs through `contiguous_copy()`
first, rather than operating on arbitrary strided views directly?**
Simplicity and a fair naive-vs-blocked comparison: both implementations index through raw pointers with
simple `i * k + p`/`p * n + j` arithmetic, which assumes row-major contiguous layout. Supporting
arbitrary strides directly would mean either a slower generic path (defeating the point of benchmarking
cache behavior) or duplicating the tiling logic for the strided case. Forcing a contiguous copy up front
(a no-op if the input already is contiguous, via the `is_contiguous() ? a : a.contiguous_copy()` check)
keeps both matmul variants focused on the one thing being measured: tiling vs. no tiling.

**10. Explain the cache-blocking idea in `matmul_blocked` concretely — what's actually different from
the naive loop?**
The naive loop (`matmul_naive`) computes each output element `(i, j)` by walking the entire K-length
dot product in one shot — for a large K, that streams a whole row of `a` and a whole column of `b`
through cache for *every* `(i, j)` pair, with little reuse. The blocked version
(`matmul_blocked`) processes the M×N×K space in `block_size`-cubed cubes: for a fixed `(i0, j0, p0)`
tile, it accumulates partial dot products for every `(i, j)` in that tile using only the `a`/`b`/`acc`
data that fits in that one tile — which, if `block_size` is chosen so the tile fits in L1/L2 cache,
means those values are reused from cache across the tile's inner loops instead of being re-fetched from
RAM repeatedly. Same O(M·N·K) arithmetic, dramatically better cache behavior — which is exactly what the
benchmark's 6-10x speedup (identical complexity, different wall-clock time) demonstrates.

**11. Why does `matmul_blocked` accumulate into a `std::vector<double> acc` instead of accumulating
directly into the `float* out` buffer?**
Two reasons. First, precision: summing many float products in double avoids compounding rounding error
across a long K dimension (the naive version does the same thing with its `double acc` per
dot-product). Second, and more specific to the *blocked* algorithm: because the K dimension is itself
tiled (`p0` loop), each output element's full dot product is built up incrementally across multiple
`p0` tile passes — `acc[i*n+j] += ...` has to accumulate across outer-loop iterations, so it needs a
persistent accumulator for the whole `(i, j)` pair across all `p0` tiles, not just within one tile. The
naive loop computes one `(i, j)`'s entire sum in one inner loop and can use a local `double acc`
instead.

**12. Why does `Graph::add_node` validate arity and `Const`'s value *at insertion time* rather than
waiting for `run()`?**
Fail fast, and fail with a more specific error. If `add_node` let a malformed node through, the error
wouldn't surface until some later `run()` call tried to use that node — by which point the error
message would have to describe a problem that was actually introduced much earlier, at construction.
Checking immediately means `Graph::add_node: node "y" (relu) expects 1 input(s), got 2` points
precisely at the bad call site.

**13. Walk me through exactly how `topological_order()` detects a cycle.**
It builds `in_degree[id]` (count of each node's own `inputs`) and a reverse-adjacency map
`dependents[dep]` (which nodes list `dep` as an input), seeds a queue with every node that currently has
in-degree 0, and repeatedly pops a node, appends it to `order`, and decrements the in-degree of each of
its dependents (pushing any that drop to 0). If the graph has a cycle, every node *in* that cycle always
has at least one unsatisfied dependency — so none of them ever reaches in-degree 0, and the queue drains
with `order.size() < nodes_.size()`. That size comparison, not a separate DFS-based cycle check, *is*
the detection mechanism — one pass serves both "is this a DAG" and "what order do I run it in."

**14. Why does `Graph::run` key its output cache by `std::map<std::string, Tensor>` instead of, say,
`std::vector<Tensor>` indexed by topological position?**
Because node ids are the graph's actual addressing scheme — JSON graphs reference nodes by id
(`"inputs": ["x", "w"]`), and the CLI's `"outputs"` list is also ids. Caching by id means `cache.at(id)`
is a direct, meaningful lookup; caching by topological position would require a separate id-to-position
map everywhere a node needs to be looked up by the name a human or a JSON file actually uses.

**15. What does "output caching" mean concretely here, and how would I prove it's actually happening
(not just claimed in a comment)?**
It means every node's `Tensor` is computed exactly once per `run()` call, via a single `switch` over
`node.op` inside the topological-order loop in `Graph::run`, and stored in `cache` — any later node that
lists this one as an input reads `cache.at(id)`, it doesn't recompute. `Graph.DiamondDependencyExecutesCorrectlyAndEachNodeOnce`
(`tests/unit/test_graph.cpp`) proves the *shape* of this: a diamond (`a` feeds both `b` and `c`, both of
which feed `d`) only works out to the right numeric answer if `a`'s single computed value is what both
`b` and `c` actually read — if `a` were somehow recomputed differently for each consumer, the test
would still probably pass by coincidence (there's no explicit "was `a` evaluated twice" counter in this
test), but the simpler, stronger argument is structural: `run()`'s loop literally cannot invoke the
`Input`/`Const`/op switch for a given id more than once, because it iterates `order` (each id appears
exactly once in a valid topological order) exactly once.

## C. Design trade-offs — "why not X"

**16. Why not autodiff?**
A real backward pass needs: a gradient rule for every forward op, a mechanism to build the backward
graph (or compute gradients via reverse-mode traversal), and a test suite that verifies every gradient
numerically (finite-difference checks) — none of which exists here. Shipping a backward pass with one
or two gradient rules and no verification would be worse than not having it at all, because it would
look supported while being silently wrong for untested cases. README and this doc both say "unsupported"
rather than implying partial coverage.

**17. Why not support N-dimensional/batched matmul?**
2D-only keeps `validate_matmul_shapes` and the blocked-tiling logic simple — the moment you add a batch
dimension, the tiling scheme either needs to loop over batches outside the existing 2D tiling (fine,
but it's new code I'd want benchmarked and tested on its own) or get more complex to tile the batch
dimension too. Nothing in the graph executor currently needs batched matmul, so I didn't build it
speculatively — see Future work.

**18. Why not implement axis-specific reduction for `sum`/`mean`?**
The current reductions (`sum`/`mean` in `ops.cpp`) walk the *entire* contiguous buffer and produce a
scalar — simple, and correct by construction. Axis-specific reduction needs genuinely different
iteration logic (hold one or more axes fixed, reduce over the rest, produce a tensor with those axes
removed/kept-as-1), and I didn't have a concrete graph use case in this project driving that
complexity, so it's a documented gap rather than a half-finished `axis` parameter that only works for
some shapes.

**19. Why JSON for the graph format instead of, say, a custom text DSL or protobuf?**
JSON is human-writable (the demo graphs in the README are hand-typed, not generated), has a mature,
already-vetted library (`nlohmann::json`, already a dependency via `tensor_json.cpp`), and needs zero
schema-compilation step the way protobuf would. A custom DSL would need its own parser — exactly the
kind of "don't build what you don't need" the project's own ground rules call out.

**20. Why does the CLI (`graph_runner`) take two separate files (`--graph`, `--feeds`) instead of one
combined file?**
A graph definition is structural (what ops, what topology) and conceptually reusable across many runs;
feeds are per-invocation data. Keeping them separate means the same `graph.json` can be run repeatedly
against different `feeds.json` files without duplicating the graph definition each time — the natural
split for "program" vs. "input data."

**21. Why `std::map` (not `std::unordered_map`) for `Graph::nodes_` and the run-time output cache?**
Mostly a non-decision: graphs in this project are small (the CLI examples have a handful of nodes), so
`std::map`'s O(log n) lookup vs. `unordered_map`'s O(1) amortized isn't a measurable difference at this
scale. `std::map`'s deterministic (sorted-by-key) iteration order was a mild plus for anything that
iterates `nodes_` directly (debuggability — printing nodes in a stable order), though
`insertion_order_` (a separate `vector<string>`) is what the code actually relies on for "the order
nodes were added," since that's what Kahn's algorithm's queue-seeding needs to be deterministic given
equal in-degrees.

## D. Deep C++ questions this code touches

**22. Where does RAII show up here, given there's no sockets/threads/files held open?**
`Tensor`'s `shared_ptr<std::vector<float>> storage_` — a view (`reshape`/`transpose`) and the tensor it
was derived from share ownership of the same underlying buffer; the buffer is freed exactly when the
last `Tensor` referencing it (view or original) is destroyed, never earlier, never leaked. That's
RAII/shared-ownership doing the same job it'd do for any resource, just applied to a `vector<float>`
instead of a file descriptor or a mutex.

**23. Is `Tensor` move-only, copyable, or both — and why?**
Both copyable and movable (no deleted copy constructor, unlike e.g. `http-proxy-server`'s `Socket`).
Copying a `Tensor` copies its `shape_`/`strides_` vectors but shares the `shared_ptr` storage (a cheap
refcount bump, not a data copy) — which is exactly the semantics a *view* needs: `t.reshape(...)`
returns a new `Tensor` value that's logically "a view of `t`'s data," and that only works cheaply if
`Tensor` copies are shape/metadata copies, not deep data copies.

**24. Walk me through the actual UB bug you found in `reshape()` — what's the C++ rule being
violated?**
`return Tensor(std::move(new_shape), contiguous_strides(new_shape), offset_, storage_);` passes
`std::move(new_shape)` as one argument and `contiguous_strides(new_shape)` (reading `new_shape`) as a
sibling argument in the same call. C++ specifies that argument expressions are each fully evaluated
(including any parameter-initializing moves/copies tied to that argument) without interleaving, but the
*order between different arguments* is unspecified. If the compiler evaluates the `std::move(new_shape)`
argument (which move-constructs the callee's `shape` parameter, emptying `new_shape`) before evaluating
the `contiguous_strides(new_shape)` argument, the latter reads an already-emptied vector. This isn't a
data race (single-threaded) — it's a sequencing/evaluation-order hazard, and it's exactly why using a
variable after (or in a context that might be evaluated after) `std::move`-ing it in a sibling position
is a real foot-gun, not just a style nitpick.

**25. What's the general rule for avoiding that class of bug?**
Never let `std::move(x)` and anything that reads `x` appear as sibling arguments (or sub-expressions) in
the same unsequenced context. Concretely: compute every value you need to read from `x` into local
variables *before* the statement that moves `x`, so the move is always the last thing that touches `x`.
I applied this as the fix (`Strides new_strides = contiguous_strides(new_shape); return
Tensor(std::move(new_shape), std::move(new_strides), ...)`), and then specifically audited every other
`std::move(...)` call site in the codebase for the same shape of bug — `Tensor::transpose` turned out to
already be safe, because its two moved values (`new_shape`, `new_strides`) are independent locals that
don't read each other.

**26. Why does `Tensor::at()` have both a `const` and non-`const` overload returning `float` vs.
`float&`?**
Standard const-correctness idiom: the non-`const` overload returns a mutable reference so callers can
write through it (`r.at({0,0}) = 99.0f;`, used in `tests/unit/test_tensor.cpp`'s
`ReshapeSharesStorageAndPreservesData`), while the `const` overload (called on a `const Tensor&`) can
only return by value, since there's no way to hand out a non-const reference into data a `const`-qualified
accessor shouldn't permit mutating through.

**27. Why is `broadcast_shape` implemented with explicit index arithmetic
(`i - (rank - a.size())`) instead of, say, reversing both shape vectors and zipping?**
It avoids actually allocating reversed copies of the input shapes just to iterate them — the formula
directly computes "what's the size at this position if we right-align `a`/`b` against the `rank`-sized
result," reading the original vectors forwards with an index offset. A small efficiency choice, but also
avoids a whole extra pair of temporary vectors for a function that's called on every single elementwise
binary op.

**28. Any templates in this codebase, and what's the one generic abstraction worth discussing?**
`elementwise_binary<BinOp>`/`elementwise_unary<UnaryOp>` (`ops.cpp`, file-local) are the only genuine
templates — generic over the *operation* (a lambda), not over the tensor's element type (which is
always `float` throughout this project; there's no `Tensor<T>` template). I deliberately didn't
template `Tensor` itself over element type: nothing in this project needs anything but float32, and a
template `Tensor<T>` would mean every function signature in `ops.hpp`/`matmul.hpp`/`graph.hpp` becomes
a template too, for a generality this project never exercises.

**29. Exceptions vs. error codes — what's the convention here?**
Exceptions only, specifically `std::invalid_argument` (shape errors, malformed graphs, unknown ops) and
`std::out_of_range` (`Tensor::at`'s bounds check). There's no `UpstreamOutcome`-style enum-return
convention here (contrast with the `http-proxy-server` sibling project) because there's no "this is a
routine, expected-to-happen-often outcome" case in this codebase the way a dead upstream connection is
routine for a proxy — a shape mismatch or cycle is a programming/input error, always exceptional, so
exceptions are the uniform choice.

**30. What's the Big-O of the containers actually used, and does any of it matter at this project's
scale?**
`std::vector<size_t>` for `Shape`/`Strides`: O(rank) for most operations, and rank is always small
(2-4 in every test/benchmark here), so this is effectively constant. `std::unordered_map`/`std::vector`
in `Graph::topological_order`'s in-degree/adjacency bookkeeping: O(1) amortized per access, O(V+E)
overall. `std::map` for `Graph::nodes_`/the run-time cache: O(log n) per lookup — see Q21 for why this
doesn't matter at the graph sizes this project actually runs.

**31. Why `double` accumulators in `matmul`/`sum` but `float` storage everywhere else?**
Accumulating many float products/sums in float directly compounds rounding error as the accumulation
gets longer (K in matmul, element count in sum) — using `double` for the *accumulator* while keeping
storage in `float` is the standard mixed-precision trick: you get meaningfully better numerical accuracy
for the reduction itself without doubling the *storage* footprint of every tensor in the system (which
would also break the project's explicit "float32" scope).

**32. What would happen, concretely, if `Tensor`'s copy constructor were deleted (made move-only, like
`http-proxy-server`'s `Socket`)?**
`reshape()`/`transpose()`/`make_broadcast_view` all return `Tensor` *by value* — with a move-only type,
that's still fine (move elision / NRVO, or a move). But `Graph::run`'s `cache.emplace(id, add(...))` and
similar lines, and `Case`'s `std::vector<Tensor> inputs` in the test helper, rely on being able to
*copy* a `Tensor` when passing it around by value into a container or when a test wants two independent
handles to "the same logical tensor" for comparison — those call sites would need auditing and likely
rewriting to moves/references. The deeper issue: `Tensor`'s cheap-copy-of-metadata-shares-storage
semantics (Q23) is deliberately *designed* to support copying (it's what makes `Tensor t2 = t1;` a cheap
view-sharing operation rather than a deep copy) — making it move-only would throw that design away for
no benefit, unlike `Socket` in the proxy project, where copying would be actively wrong (double-close).

## E. OS / systems concepts

**33. This project barely touches sockets/processes/threads — is that a gap?**
No — it's scope-appropriate. `tensor-graph-engine` is a pure in-process computation library and a CLI
that reads one or two files and writes to stdout; there's no network I/O, no multi-process
orchestration, and no concurrency, so none of those OS concepts are *load-bearing* here the way they are
in, say, the `http-proxy-server` sibling project in this portfolio. What *is* relevant: filesystem I/O
(reading the graph/feeds JSON files) and process exit codes (the CLI's `return 0/1/2`), both of which
the code does handle explicitly.

**34. Walk me through the CLI's exit code convention.**
`main.cpp`: `0` on success, `2` for usage errors (missing `--graph`, unknown flag), `1` for any
exception caught from loading/parsing/running the graph (`catch (const std::exception& e)`). It's a
simpler convention than, e.g., `config-validator-diff`'s four-way exit code split in this portfolio,
because `graph_runner` doesn't have that project's "valid vs. invalid vs. diff-found" three-way outcome
space — it either ran and printed output, or it didn't.

**35. What syscalls does `graph_runner` actually make, end to end?**
`open`/`read` (via `std::ifstream`) for the graph file and, if given, the feeds file; then pure
in-process computation (no further syscalls until); then `write` (via `std::cout`) for the JSON output.
That's it — no sockets, no threads, no `mmap`. It's about as syscall-light as a non-trivial CLI tool
gets.

**36. Why read the whole JSON file into memory at once (`in >> j`) instead of streaming it?**
Graph and feeds files in this project's use case are small (a handful of nodes, a handful of small
tensors) — there's no large-file streaming concern the way, say, a tensor's actual float data at scale
might raise. `nlohmann::json`'s `operator>>` reading a whole `ifstream` is the simplest correct code for
that scale, and premature streaming-JSON-parsing would be solving a problem this project doesn't have.

**37. Does dynamic linking matter anywhere in this project?**
Not meaningfully — `tge_core` is a static library (`add_library(tge_core STATIC ...)` in
`CMakeLists.txt`), linked into `graph_runner`/the benchmarks/the test binary as self-contained
executables, plus whatever the OS dynamically links (libc, libstdc++/libc++). There's no `dlopen`/plugin
boundary here (that's a different project in this portfolio, `plugin-system-cpp`).

## F. Correctness & edge cases

**38. How is a zero-sized dimension (`Shape{0, 5}`) handled, and why does it matter?**
`Tensor(Shape{0, 5})` constructs fine — `numel()` is `0`, `contiguous_strides` still computes valid
(if somewhat meaningless, since nothing will ever be read through them) strides, and `is_contiguous()`
returns `true` (covered by `Tensor.EdgeDimensionsZeroSizedAxis`). It matters because a naive
implementation of `numel`/stride computation might divide by zero or otherwise choke on an empty
dimension; this one doesn't, because `contiguous_strides` only ever multiplies (never divides) its
running accumulator.

**39. How does `at()` guard against an index with the wrong rank, and what's the error look like?**
`flat_offset` checks `index.size() != rank()` first and throws `std::invalid_argument` with both
numbers in the message before touching `strides_`/`shape_` at all — this is what originally would have
masked the reshape bug differently if the check weren't there (indexing with a wrong-length vector into
corrupted strides could read arbitrary memory instead of cleanly throwing).

**40. What happens if you call `softmax` on a rank-0 tensor?**
`softmax` explicitly checks `t.rank() == 0` and throws `std::invalid_argument` up front
(`Ops.SoftmaxOnRankZeroThrows`) — "softmax along the last axis" is meaningless for a scalar (there is
no axis), so this is a genuine precondition violation, not an edge case to silently handle by, say,
treating a scalar as "softmax of one element is always 1.0" (which would hide a caller's bug rather than
surface it).

**41. Why does `softmax` subtract the row max before exponentiating?**
Numerical stability: `exp()` of a large input overflows to `inf` in float32 well before you'd expect
(around `exp(88)` or so), and `inf/inf` would produce `NaN`. Subtracting the row's maximum value first
guarantees every exponentiated term is `exp(non-positive number)`, bounded in `(0, 1]`, so the sum in
the denominator can't overflow — and the *result* is mathematically identical (softmax is shift-invariant:
`softmax(x) == softmax(x - c)` for any constant `c`). `Ops.SoftmaxIsNumericallyStableForLargeInputs`
(inputs around 1000) and the matching `testdata/softmax_large_values.json` NumPy-reference case both
specifically exercise this.

**42. How does matmul distinguish "wrong rank" from "right rank but incompatible inner dimension"?**
`validate_matmul_shapes` (`matmul.cpp`) checks rank first (`a.rank() != 2 || b.rank() != 2`) and throws
a rank-specific message, then checks `a.shape()[1] != b.shape()[0]` and throws a shape-specific message
naming both actual shapes. Two different exceptions with two different, specific messages rather than
one generic "shapes don't work" — so a caller debugging a shape error knows immediately which kind of
mistake they made.

**43. What would happen if `evict`-like block-tiling edge handling in `matmul_blocked` were wrong at
non-block-aligned sizes?**
It would silently compute wrong results for matrix dimensions that aren't exact multiples of
`block_size` — exactly the bug class `MatMul.NaiveAndBlockedAgreeOnRandomSizes` is designed to catch,
using deliberately non-block-aligned sizes (`{17, 33, 9, block=8}`, `{65, 63, 70, block=32}`) specifically
because an off-by-one in the `std::min(i0 + block_size, m)` edge-clamping logic would only manifest at
sizes that don't divide evenly by the block size — a test using only block-aligned sizes (e.g. all
multiples of 64) could pass while hiding exactly this bug.

**44. How does `Graph::run` behave if a feed is supplied for a node that *isn't* an `Input` node (e.g.
feeding a value for a `Const` or `Relu` node's id)?**
It's silently ignored — the `feeds` map is only consulted inside the `OpType::Input` case of `run()`'s
switch; any other node's id present in `feeds` is simply never looked up. This isn't a validated/
rejected case today (a caller passing a typo'd or extra feed id gets no error) — a possible hardening
item I'd flag under Future work, though it hasn't caused a problem in practice because the CLI's feeds
files are small and hand-written against a specific graph.

## G. Testing, sanitizers, benchmarking

**45. Why a *separate* NumPy-reference test tier instead of just more GoogleTest cases against
hand-computed expected values?**
Because hand-computing expected values for every test is itself error-prone — I'm checking the
implementation against my own arithmetic, which doesn't catch a bug I'd make the same way twice (a
mental-model error in how I understood an op, repeated in both the implementation and the "expected"
value). NumPy is a genuinely independent, already-validated-by-the-world implementation of the same
math; cross-checking against it (`tests/unit/test_numpy_reference.cpp` + `testdata/*.json`) catches a
different class of bug than "did I do the arithmetic in my test file correctly."

**46. Why fixed-seed (`SEED = 1234`) rather than regenerating `testdata/` randomly on every test run?**
Reproducibility: if `NumpyReference.MatMul64x64` fails, I need to be able to look at the *exact* input
that failed, not a different random matrix every CI run. The fixed seed means `testdata/*.json` is
committed, stable, and the same every time — regenerating it (`testdata/generate_testdata.py`) is a
deliberate action for adding/changing cases, not something that happens as a side effect of testing.

**47. Why does `NaiveAndBlockedAgreeOnRandomSizes` use "deterministic (not random-seeded, but
varied)" sizes, per its own comment, rather than actual randomized sizes?**
Because the property being tested (naive and blocked matmul agree numerically, including at
non-block-aligned edges) doesn't need randomized *sizes* to be effective — it needs a few carefully
chosen sizes that specifically stress the tiling edge-case logic (sizes that don't divide evenly by the
block size). A randomized-size property test would mostly generate the same kind of coverage with extra
non-determinism (a flaky-looking failure on an unlucky random size) for no real benefit over picking
those edge sizes deliberately.

**48. Why is there no ThreadSanitizer build for this project, when the sibling `http-proxy-server`
project has one?**
Because `tge_core` has no threads anywhere — no worker pool, no concurrent access to shared mutable
state. TSan's entire value is catching data races; a single-threaded program by construction has none to
catch, so a TSan build here would just be extra CI time for zero additional coverage over the plain
Debug and ASan+UBSan builds.

**49. What does the allocation-counting benchmark actually measure, mechanically (`bench_ops.cpp`)?**
It overrides global `operator new`/`delete` *for that one executable only* (not the shared library, not
the test binary) to increment a counter on every allocation, runs each op `iterations` times after one
untimed warmup call, and reports `allocs_per_call = total_allocations / iterations`. It's a real count
of actual heap allocations made by that op's call graph (shape/strides vector construction, `Tensor`
construction, `shared_ptr` control blocks), not an estimate.

**50. Why benchmark in Release (`-O3`, no sanitizers) rather than the Debug build the tests run under?**
Sanitizer instrumentation (ASan's redzones/shadow memory, UBSan's runtime checks) and `-O0`/`-Og`-level
optimization both add overhead that has nothing to do with the algorithm's real-world performance — a
Debug+ASan matmul benchmark would mostly be measuring sanitizer overhead, not cache-blocking's actual
benefit. The Release build (`cmake ... -DCMAKE_BUILD_TYPE=Release -DTGE_BUILD_TESTS=OFF`) is what
`scripts/build_and_test.sh` uses specifically for the benchmark binaries.

**51. Why disclose the BLAS backend NumPy uses (`compare_numpy.py`'s `blas_summary()`) instead of just
reporting NumPy's raw numbers?**
Because "NumPy" isn't one fixed implementation — depending on how it's built/installed, matmul (`@`)
can be a reference BLAS, OpenBLAS, MKL, or (as measured here) Apple's Accelerate, and these differ by
an order of magnitude or more in throughput, plus some are multithreaded and some aren't. Reporting
"NumPy got 803 GFLOP/s" without saying *which* BLAS is behind it would make the comparison impossible
for a reader to interpret correctly — they'd have no way to know if that's "all BLAS implementations" or
"one specific highly-tuned one on Apple Silicon."

## H. Real debugging stories

**52. Tell me about the most significant bug you found in this project.**
The `Tensor::reshape` argument-evaluation-order bug (full mechanics in Q24/Q25). It's the kind of bug
that's genuinely scary because it's not wrong on every compiler or every call — it depends on an
unspecified ordering choice the compiler is free to make either way, so the exact same source code could
work fine on one toolchain and segfault on another. I found it immediately (first test run of the whole
suite) because `Tensor.ReshapeSharesStorageAndPreservesData` happens to call `reshape` as its very
first operation — if that test had been written to reshape a tensor that never gets read from
afterward, the bug might have gone unnoticed (an empty-strides `Tensor` can still be constructed and
exist without crashing; it only crashes/misbehaves once you call `.at()` on it). The UBSan trace ("
reference binding to null pointer of type 'const value_type'", pointing at `vector.h` inside
`flat_offset`) was the clue that something was reading from an unexpectedly-empty vector, which led
directly to re-reading `reshape`'s return statement and recognizing the evaluation-order hazard.

**53. How did you verify the fix was actually correct, not just "the one failing test now passes"?**
Reran the *entire* 64-case suite (not just the one test) under plain Debug and under ASan+UBSan — both
100% clean. Then I specifically grepped the rest of the codebase for the same shape of bug (`std::move`
of a variable with a sibling argument reading that same variable in the same call) rather than assuming
`reshape` was the only instance — `transpose()`'s analogous return statement turned out to already be
safe, because its two moved values are independent locals, not a moved value plus a function call that
re-reads the pre-move variable.

**54. Any other debugging stories, even small ones?**
A build-level one rather than a logic bug: the free function `tge::numel(const Shape&)` and the member
function `Tensor::numel() const` share a name within the same namespace, and calling unqualified
`numel(shape_)` *inside a `Tensor` member function* resolves to the zero-argument member (found first by
unqualified lookup in the enclosing class scope) rather than the free function — a compile error
("too many arguments... have 1"), not a silent bug, but one that took a moment to parse because the
error message pointed at the free function's declaration while the actual problem was *lookup*
preferring a different, same-named function first. Fixed by qualifying the calls as `::tge::numel(...)`
at the four call sites inside `Tensor`'s own member functions (`tensor.cpp`).

## I. Scaling / production follow-ups

**55. How would you make this 10x faster?**
For matmul specifically: multithread the blocked implementation's outer tile loop (each `(i0, j0)` tile
is independent given a shared read-only view of `a`/`b`, so this parallelizes cleanly), and/or add
SIMD intrinsics inside the innermost loop rather than relying on the compiler's auto-vectorization. For
the elementwise ops: the ~12-allocations-per-call overhead (Q49/benchmark table) is a real, fixable
cost — an arena allocator for `Shape`/`Strides` construction (small, short-lived, perfectly suited to a
bump allocator, which is literally what the sibling `custom-memory-allocator` project in this portfolio
implements) would cut that substantially without changing any op's observable behavior.

**56. How would you make this production-ready as a tensor library?**
Add axis-specific reduction, batched matmul, at least one more dtype (even just `double` alongside
`float32`), and — if there's ever a training use case — real autodiff with gradient-check tests. I'd
also add bounds/shape validation hardening at the `Graph::run` level for feeds supplied to non-`Input`
nodes (Q44), which today are silently ignored rather than rejected.

**57. How would you parallelize graph execution itself (not just individual ops)?**
`Graph::topological_order`'s Kahn's-algorithm structure already naturally exposes "wave" parallelism:
all currently-zero-in-degree nodes in the queue at any given point are independent of each other (none
depends on the others' output yet, or they wouldn't both have in-degree 0 simultaneously) and could run
concurrently, with the next wave only starting once the current wave's dependents' in-degrees are
decremented. That's a natural extension of the exact algorithm already here, not a rewrite.

**58. What's the biggest correctness risk if this were used as the compute backend for something
larger (e.g. a toy training loop)?**
The lack of autodiff means it fundamentally can't be used for training as-is — that's the honest
answer, not a "risk" to mitigate but a hard capability gap stated up front (Limitations). If asked "what
if I bolted on gradients myself without touching this repo's tests," the risk would be exactly what Q16
describes: partial, unverified gradient rules that look like they work until an untested shape or op
combination hits silently-wrong gradients.

## J. Tricky authorship cross-questions

**59. Did you write this from scratch, or adapt it from an existing tensor library's design?**
Built from scratch for this project, with the architecture (shape/stride views, separate naive/blocked
matmul, Kahn's-algorithm graph execution) chosen to match what the project spec asked for rather than
mirroring any specific existing library's internals line-for-line. The reshape-argument-evaluation-order
bug (Q24) is good evidence the test suite was run for real, not just written and assumed correct — that
bug only surfaces by actually executing the code.

**60. If I asked you to add a new op right now, live, which files would you touch?**
`ops.hpp`/`ops.cpp` (or `matmul.hpp`/`matmul.cpp` for something matmul-like) for the op itself;
`graph.hpp`'s `OpType` enum plus `graph.cpp`'s `to_string`/`op_type_from_string`/`expected_arity` and
the `switch` in `Graph::run` to wire it into the graph executor; a unit test in `tests/unit/test_ops.cpp`;
and ideally a new case in `testdata/generate_testdata.py` plus a corresponding
`tests/unit/test_numpy_reference.cpp` test if NumPy has an equivalent to cross-check against.

**61. What's the one thing in this codebase you'd most want to rewrite if you had another week?**
The allocation overhead in the elementwise ops (Q49/Q55) — I measured it honestly rather than guessing,
and it's the clearest "I know exactly what's causing this and exactly how I'd fix it" spot in the
codebase, the same way the upstream-connection-per-request cost is the analogous spot in the
`http-proxy-server` sibling project.

**62. Can you explain `Graph::topological_order`'s loop without looking at the code?**
Seed `in_degree` at 0 for every node id, then for each node, for each of its own `inputs`, record that
input as a "dependent-haver" (bump that input's `dependents` list to include this node) and bump this
node's own `in_degree` by one per input (and throw immediately if an input references an id that doesn't
exist in the graph). Push every node whose `in_degree` is already 0 onto a queue. Then repeatedly pop a
node, append it to the result order, and for everything in *its* `dependents` list, decrement their
`in_degree` — pushing any that just hit 0. If the final order is shorter than the total node count,
some nodes never reached in-degree 0, which can only happen if they're part of a cycle.

## L. Additional depth questions

**63. Why does `tensor_to_json` force a `contiguous_copy()` before serializing, even though
`Tensor`'s own `raw_data()` would technically return *some* pointer for a non-contiguous view?**
Because `raw_data()` on a non-contiguous (e.g. post-`transpose()`) tensor points at the *underlying
storage's* layout, not the tensor's *logical* layout — walking it positionally would serialize the data
in the wrong order relative to the tensor's actual shape. `tensor_to_json` (`tensor_json.cpp`) checks
`is_contiguous()` and calls `contiguous_copy()` first specifically so the flat `"data"` array in the
JSON output always matches the tensor's logical row-major order, regardless of what view operations
produced it.

**64. Why does `graph_from_json` default `outputs` to `graph.insertion_order()` when the JSON doesn't
specify an `"outputs"` key, rather than defaulting to an empty list or requiring the key?**
Making `"outputs"` optional and defaulting to "every node" is the more permissive, exploratory-friendly
default — useful when hand-writing or debugging a graph file and you want to see every intermediate
value without having to enumerate every node id. A stricter design (require `"outputs"`, or default to
empty) would force that enumeration even for quick, throwaway test graphs. `insertion_order()` (not
`nodes_`'s `std::map` iteration order) is used specifically so the default output order matches the
order nodes were written in the JSON file, which is more predictable for a human reading the printed
result.

**65. Why does `main.cpp` parse `argv` by hand instead of using `config.cpp`-style flag parsing from
the `http-proxy-server` sibling project, or a CLI library?**
The surface here is even smaller than that project's ~10 flags — just `--graph`, `--feeds`, and
`--help` — so a hand-rolled loop (`main.cpp`'s `for (int i = 1; i < argc; ++i)`) is simpler than
depending on a CLI-parsing library for three flags, and simpler than factoring out a shared
`parse_args` abstraction (which this project's independence rules wouldn't let it share with the proxy
project anyway — see the portfolio-wide "no shared code between projects" rule).

**66. What's the difference between how `graph_runner` reports a usage error vs. a runtime error, and
why split them?**
Usage errors (missing `--graph`, an unrecognized flag) print the specific complaint plus the full
`print_usage()` text and exit `2`, *before* ever attempting to load or run anything — the user typed
the command wrong, and the fix is "retype the command," so showing usage inline is directly useful.
Runtime errors (a malformed graph file, a shape mismatch, a missing feed) are caught in `main`'s
`try/catch` around the actual load/run logic and exit `1` with just the exception's message, no usage
text — the command was typed correctly, the *input* is the problem, and re-printing the CLI's own usage
wouldn't help diagnose a bad JSON file.

**67. Why does `CMakeLists.txt` put `tge_sanitizers` on `tge_core`'s `PUBLIC` link interface (so it
propagates to anything linking `tge_core`, like `graph_runner` and the benchmarks) instead of just
building the library itself with sanitizers?**
Because ASan/UBSan/TSan need to instrument the *whole* binary (including every translation unit that
allocates, dereferences pointers, etc.) to catch bugs reliably — a binary where the library is
sanitized but the executable's own code (and the sanitizer runtime's interaction with unsanitized
code) isn't would miss bugs in `main.cpp` itself and can produce false negatives or ABI mismatches at
the sanitizer-runtime boundary. Propagating the sanitizer flags to every consumer via a `PUBLIC`
interface library (`tge_sanitizers`) ensures `graph_runner`/`tge_tests`/the benchmarks are *all*
built consistently whenever `-DENABLE_ASAN=ON` is passed, rather than needing each target to remember
to add the flags itself.

**68. Why `-O3`/Release for the benchmark binaries specifically, but the test suite never builds in
Release at all?**
Tests care about *correctness*, which Debug (with full debug symbols, no aggressive optimization that
could reorder/obscure a sanitizer's view of memory accesses) and the sanitizer builds are best suited
to verify. Benchmarks care about *realistic performance*, which only a `-O3`, `NDEBUG` build can
represent — running a benchmark in Debug (as the earlier quick smoke-test numbers in this project's
history did, before `build-release` was wired up) would measure compiler-unoptimized code, not
anything representative of real usage.

**69. Walk me through what `testdata/generate_testdata.py` actually commits to the repo, and why
that script itself isn't run as part of normal testing.**
It commits `testdata/*.json` — the *output* (NumPy's computed results for fixed-seed random inputs),
not the script's live execution. `tests/unit/test_numpy_reference.cpp` reads those committed JSON
files directly; it never calls back into Python or re-runs NumPy. The generator script is a
one-time (or "whenever I add/change a reference case") tool, deliberately decoupled from
`scripts/build_and_test.sh`'s normal test run — re-running it unnecessarily would risk a different NumPy
version on a different machine producing subtly different floats (even within tolerance, it'd make the
committed-vs-regenerated diff noisy for no reason), so the committed JSON is the actual source of
truth, not something regenerated on every CI run.

**70. If `testdata/*.json` were accidentally deleted, what would break, and how would you recover?**
`NumpyReference.*` tests (`tests/unit/test_numpy_reference.cpp`) would fail to open their input files
and throw `std::runtime_error("could not open testdata case: ...")` at test-body execution (not at
compile time) — a clear, specific failure, not a silent pass or a segfault. Recovery is exactly
`python testdata/generate_testdata.py` (with the same `SEED`, so the regenerated files are
bit-for-bit — or at least value-for-value within float precision — identical to what was lost, assuming
the same NumPy version).

**71. Why does `Case` in `test_numpy_reference.cpp` get constructed via `Case{std::move(op), ...}`
(aggregate initialization) instead of a `Case c; c.op = ...;` field-by-field approach?**
Because `Case` has a `Tensor expected` member, and `Tensor` has no default constructor (every `Tensor`
must be constructed with a real shape) — so `Case`'s *implicitly-declared* default constructor is itself
deleted (a struct can't default-construct if any member can't be default-constructed), which makes
`Case c;` followed by field assignment a compile error. Aggregate initialization
(`Case{op, inputs, expected, tolerance}`) sidesteps this entirely: it initializes every member directly
from the braced values in one expression, without ever needing `Case`'s own (deleted) default
constructor.

**72. What's `expected_arity`'s role, concretely, and what happens if a new `OpType` is added without
updating it?**
It's the single source of truth for "how many `inputs` does this op need" (`graph.cpp`), consulted by
`Graph::add_node` before a node is even allowed into the graph. If a new `OpType` enum value were added
without a corresponding `case` in `expected_arity`'s switch, the `-Wall`/`-Wextra`-enabled build would
actually catch it at *compile time*: `expected_arity` (and `to_string`, which has the same
exhaustive-switch shape) have no `default:` case, so an unhandled enumerator triggers
`-Wswitch`-family warnings, which this project's `-Werror` turns into a hard build failure — a
structural guardrail against silently forgetting to wire up a new op everywhere it needs to be wired.

## K. Cheat sheet — 15 facts to have cold

1. **64** GoogleTest unit/NumPy-reference cases (`tests/unit/`), all green on Debug and ASan+UBSan
   builds. No TSan build — the project is single-threaded by construction.
2. Core files: `tensor.{hpp,cpp}`, `ops.{hpp,cpp}`, `matmul.{hpp,cpp}`, `graph.{hpp,cpp}`,
   `tensor_json.{hpp,cpp}`, `main.cpp` (CLI: `graph_runner`).
3. Ops supported: `add`, `sub`, `mul`, `div` (broadcasting), `matmul` (naive + blocked), `relu`,
   `sigmoid`, `sum`, `mean` (full reduction only), `softmax` (last axis, numerically stable).
4. No autodiff — documented unsupported, not attempted. No axis-specific reduction. matmul is 2D-only.
5. Measured on this Mac (Apple M1, macOS 27.0, Apple clang 21.0.0, Release/-O3, 2026-11-27): blocked
   matmul is **~6-10x faster than naive** (same O(M·N·K) arithmetic, better cache reuse); NumPy via
   Apple **Accelerate** BLAS is **~80-90x faster than blocked at n=512** (803 vs. ~9.2 GFLOP/s).
6. Elementwise binary ops (`add`/`sub`/`mul`/`div`) measured at **~189 µs/call** on 128×128 tensors,
   **12 heap allocations per call** (128×128, Release build).
7. `relu`/`sigmoid`/`sum`/`mean`/`softmax` latencies on 128×128: 96 / 130 / 25.4 / 25.5 / 91.5 µs.
8. The core bug found and fixed this session: an argument-evaluation-order hazard in
   `Tensor::reshape` — `std::move(new_shape)` and a sibling argument reading `new_shape` in the same
   call, unspecified order, segfaulted when the compiler evaluated the move first. Fixed by computing
   dependent values into locals before the move.
9. `Graph` cycle detection and execution ordering are the *same* Kahn's-algorithm pass — no separate
   DFS cycle check.
10. JSON graph format: `nodes` (each with `id`, `op`, optional `inputs`, `shape`/`data` for `const`),
    optional `outputs` list (defaults to every node if omitted).
11. CLI exit codes: `0` success, `1` runtime error (bad graph/shape/missing feed), `2` usage error.
12. `Tensor` is copyable *and* movable — copies share storage via `shared_ptr` (cheap metadata copy,
    not a deep data copy); this is deliberate, unlike move-only types elsewhere in this portfolio.
13. `reshape()` requires `is_contiguous()` and throws otherwise — no implicit copy-on-reshape, unlike
    NumPy's default behavior.
14. Softmax subtracts the per-row max before exponentiating for numerical stability; verified against
    both a normal case and a large-magnitude-input case (`testdata/softmax_large_values.json`).
15. No Release build exists for the test suite itself — tests run in Debug/ASan+UBSan; only the
    benchmark binaries (`bench_ops`, `bench_matmul`, `graph_runner`'s benchmarked path) use the
    separate `build-release` configuration.
