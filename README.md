# Fixpoint Library

This library computes the fixpoint of a set of monotone functions $f_0, \ldots, f_{n-1}$ over lattices, sequentially on CPU or in parallel on GPU.
It explores the programming model of [Talbot et al., AAAI 2022](https://ptal.github.io/papers/aaai2022.pdf): a parallel algorithm is written as a set of monotone functions, and their lock-free asynchronous iteration is correct by construction (see Cousot, 1977, and [Bertsekas and Tsitsiklis, 1989](https://web.mit.edu/dimitrib/www/pdc.html)).
Check also the library [lala-interval](https://github.com/lattice-land/lala-interval/) for standard lattices usable with this library.

For instance, the minimum of a vector `v` on a GPU block:

```cpp
#include "lala/ub.hpp"
#include "lala/fixpoint.hpp"
UB<int> m;  // shared by the threads of the block
int iterations = BlockAsynchronousFixpointGPU{}.fixpoint(n, [&](int i) { return m.meet(v[i]); });
```

## Fixpoint Engines

All engines are instances of `FixpointEngine<Group>`, where the group is the set of threads sharing the work.

| Engine | Threads | Iteration | Barrier per iteration |
| ------------- | ------------- | ------------- | ------------- |
| `GaussSeidelIteration` | the current thread (CPU or GPU) | $f_{n-1} \circ \ldots \circ f_0$ | none |
| `WarpAsynchronousFixpointGPU` | the 32 lanes of a warp | $f_0 \parallel \ldots \parallel f_{n-1}$ | `__any_sync` |
| `BlockAsynchronousFixpointGPU` | the threads of a block | $f_0 \parallel \ldots \parallel f_{n-1}$ | `__syncthreads_or` |
| `FixpointEngine<battery::WarpsOfBlock>` | the warps of a block (one function per warp) | $f_0 \parallel \ldots \parallel f_{n-1}$ | `__syncthreads_or` |
| `GridAsynchronousFixpointGPU` | the threads of a cooperative grid | $f_0 \parallel \ldots \parallel f_{n-1}$ | `__syncthreads_or` and `grid.sync()` |

The engines are empty objects, to declare as local variables, except the grid engine: allocate it in global memory and share it among the blocks (e.g., with `battery::make_unique_grid`).

### Interface

Let `fp` be an engine, `bool f(int i)` execute $f_i$ and return `true` if it changed something, and `s` a schedule (see below).

| Operation | Programming notation |
| ------------- | ------------- |
| One iteration over the schedule `s` | `fp.iterate(s, f)` |
| Fixpoint over the schedule `s` | `fp.fixpoint(s, f)` |
| Fixpoint over $f_0, \ldots, f_{n-1}$ | `fp.fixpoint(n, f)` |
| Fixpoint with an early stop | `fp.fixpoint(s, f, must_stop)` |

* The thread of rank `r` executes `f(s[k])` for `k = r, r + size, r + 2*size, ...`, where `size` is the number of threads of the group.
* `iterate` returns `true` if the current thread changed something; the result is not reduced over the group.
* `fixpoint` must be called by all the threads of the group, and returns the number of iterations (the same on all threads).
  Without stop, `iterations > 1` if and only if something changed.
* `must_stop()` is reduced in the same barrier as "changed", so it costs nothing extra, and nothing at all when omitted.
  Any thread may call it, so it must be visible to all the threads and remain `true` once it is `true` (e.g., `is_bot()`).
  The fixpoint then stops at most one iteration late, and the number of iterations does not tell whether a fixpoint was reached.

## Schedules

A schedule `s` is the list of functions executed in each iteration: `s.size()` and `s[k]`.
A dynamic schedule also has `s.refine()`, which the engine calls between two iterations.

| Schedule | Description |
| ------------- | ------------- |
| `AllOf{n}` | $f_0, \ldots, f_{n-1}$ |
| `ActiveSetCPU<Alloc>` | the active functions, sequential |
| `ActiveSetGPU<Alloc, TPB>` | the active functions, shared by a block of `TPB` threads |
| `SparseWorklistGPU<Graph, Alloc, Base>` | the functions of the schedule `Base` (`AllOf` by default) depending on what changed, shared by a block (see below) |
| `DenseWorklistGPU<Graph, Alloc, TPB, Base>` | same as `SparseWorklistGPU`, but faster when many functions are scheduled (see below) |
| `static_view(s)` | `s`, but the engine never refines it |

An active set starts with all the functions active.
A function retires itself with `active.deactivate(i)` when it can no longer change anything (e.g., an entailed propagator), and `refine()` removes it from the schedule.

| Operation | Programming notation |
| ------------- | ------------- |
| Retire the function `i` | `active.deactivate(i)` |
| Is `i` still active? | `active.is_active(i)` |
| Remove the retired functions | `active.refine()` (called by the engine, or by you with `static_view`) |
| Activate all the functions | `active.reset()` |

`ActiveSetGPU` compacts in place with one barrier per chunk of `TPB` functions.
It needs a scratchpad of at least `scratchpad_size()` integers, preferably in shared memory, which can be shared with other algorithms when `refine()` is not running.

## Event-driven Fixpoint

With a worklist as schedule (`SparseWorklistGPU` or `DenseWorklistGPU`), an engine executes again only the functions depending on something that changed (AC3), whereas with `AllOf` it executes all of them in every iteration (AC1).
`DependencyGraph` maps each event (usually a variable) to the functions depending on it.

For the constraints `x = y <op> z`, the graph is built on the host:

```cpp
using Graph = DependencyGraph<battery::managed_allocator>;
auto deps = [&](int i, auto visit) { visit(c[i].x); visit(c[i].y); visit(c[i].z); };
auto graph = battery::make_unique<Graph, battery::managed_allocator>(Graph(num_constraints, num_vars, deps));
```

In the kernel, a function signals each event it triggers with `touch`, and returns `true` if and only if it triggered one:

```cpp
using Worklist = SparseWorklistGPU<Graph, battery::global_allocator>;
battery::unique_ptr<Worklist, battery::global_allocator> worklist_ptr;
Worklist& worklist = battery::make_unique_block(worklist_ptr, *graph);

auto f = [&](int i) {
  int changed = deduce(i);  // the bits 0, 1 and 2 are set if `x`, `y` and `z` changed
  if(changed & 1) { worklist.touch(c[i].x); }
  if(changed & 2) { worklist.touch(c[i].y); }
  if(changed & 4) { worklist.touch(c[i].z); }
  return changed != 0;
};
BlockAsynchronousFixpointGPU{}.fixpoint(worklist, f, must_stop);
```

To schedule the constraints by warp, define a function as a chunk of 32 consecutive constraints, both in the graph and in the kernel:

```cpp
// On the host: a chunk depends on the variables of all its constraints.
Graph((num_constraints + 31) / 32, num_vars, [&](int chunk, auto visit) {
  for(int i = 32 * chunk; i < std::min(num_constraints, 32 * chunk + 32); ++i) { deps(i, visit); }
});

// In the kernel: each lane executes one constraint of the chunk.
FixpointEngine<battery::WarpsOfBlock>{}.fixpoint(worklist, [&](int chunk) {
  int i = 32 * chunk + battery::ThisWarp{}.rank();
  return i < num_constraints && f(i);  // the last chunk might be incomplete
}, must_stop);
```

| Engine | Scheduling unit | In comparison |
| ------------- | ------------- | ------------- |
| `BlockAsynchronousFixpointGPU` | 1 constraint per thread | executes the fewest constraints |
| `FixpointEngine<battery::WarpsOfBlock>` | 32 consecutive constraints per warp | more regular memory accesses, fewer atomic operations |

| Operation | Programming notation |
| ------------- | ------------- |
| Signal that `v` changed | `worklist.touch(v)` |
| Schedule the functions depending on the touched events | `worklist.refine()` (called by the engine) |
| Schedule all the functions of `Base` | `worklist.reset()` |
| Schedule nothing | `worklist.clear()` |

Between two fixpoints, call `reset()`.
If only a few variables changed since the last fixpoint was reached, call instead `clear()`, `touch(v)` for each of them, and `refine()`.

### Sparse and Dense Worklists

The two worklists have the same interface, and differ in how they gather the functions to schedule:

* `SparseWorklistGPU` appends them to a list with atomic operations. The cost of `refine()` only depends on what was touched.
* `DenseWorklistGPU` marks them with flags, then lists them in order with a prefix sum over the block, without atomic operations. `refine()` reads the flags of all the functions.

The dense worklist has the number of threads per block as additional template parameter:

```cpp
using Worklist = DenseWorklistGPU<Graph, battery::global_allocator, TPB>;
```

The best choice depends on the number of functions scheduled in each iteration, as measured with `benchmarks/event_driven.cpp` (40000 functions, RTX A5000):

| Functions scheduled | Use | Measured, with one function per thread |
| ------------- | ------------- | ------------- |
| many (e.g., fixpoint from scratch) | `DenseWorklistGPU` | between 0.96x and 1.7x the speed of `SparseWorklistGPU` |
| very few (e.g., a local change) | `SparseWorklistGPU` | between 1x and 2.3x the speed of `DenseWorklistGPU` |

With one chunk of 32 functions per warp, there are 32 times fewer flags to read, and `DenseWorklistGPU` was faster or equivalent, except for local changes on a graph where close functions depend on each other (0.84x).

### Retiring Functions

Over a static view of an active set, the worklist does not schedule the retired functions again:

```cpp
using ActiveSet = ActiveSetGPU<battery::global_allocator, TPB>;
using Worklist = SparseWorklistGPU<Graph, battery::global_allocator, StaticView<ActiveSet>>;
Worklist& worklist = battery::make_unique_block(worklist_ptr, *graph, static_view(active));

BlockAsynchronousFixpointGPU{}.fixpoint(worklist, [&](int i) {
  bool changed = f(i);  // it must call `touch` even if `i` is retired below
  if(entailed(i)) { active.deactivate(i); }
  return changed;
}, must_stop);
active.refine();  // the active set is compacted once, after the fixpoint
__syncthreads();  // `active.size()` is now the number of functions still active
```

A function is executed again each time one of its variables changes, so testing its entailment in the fixpoint is enough to retire all the entailed functions, unless the fixpoint is stopped early.
With `WarpsOfBlock`, the active set is over the chunks too: retire a chunk when its 32 constraints are entailed.

In a search tree, the next fixpoint is prepared as follows:

```cpp
// After branching on `x`: schedule the active functions depending on `x`.
worklist.clear();
__syncthreads();
if(threadIdx.x == 0) { worklist.touch(x); }
__syncthreads();
worklist.refine();
__syncthreads();

// After backtracking: an entailed function might not be entailed anymore.
active.reset();
worklist.reset();
__syncthreads();
```

## Groups and Synchronization

A group provides `rank()`, `size()`, `any_sync(p)` (a barrier returning the logical or of `p`) and `sync()` (a plain barrier).
The groups `Sequential`, `ThisWarp`, `ThisBlock`, `WarpsOfBlock` and `GridGroup` are defined in `battery/group.hpp` of [cuda-battery](https://github.com/lattice-land/cuda-battery/).

Collective methods (e.g., `refine()`, `reset()` and `clear()`) synchronize neither on entry nor on exit:

* Add a barrier before reading their results.
* Before calling a method, make sure all the threads have exited the other methods of the same object.
* `fixpoint` ends with a barrier, so a method can be called right after it.
* The grid engine synchronizes at the start of each fixpoint, so consecutive grid fixpoints need no barrier in between.

## Nested Fixpoint

With `WarpsOfBlock`, the 32 lanes of a warp call `f(c)` together, so each warp can reach a local fixpoint on a chunk of 32 functions before the block-wide reduction.
`blockDim.x` must be a multiple of 32:

```cpp
FixpointEngine<battery::WarpsOfBlock> fp_warps;
WarpAsynchronousFixpointGPU fp_warp;
fp_warps.fixpoint((n + 31) / 32, [&](int c) {
  int first = 32 * c;
  int m = min(32, n - first);  // The lanes `>= m` do not call `f`, but still participate in the reduction.
  return fp_warp.fixpoint(m, [&](int i) { return f(first + i); }, must_stop) > 1;
}, must_stop);
```

## Plan

- [x] Import and clean fixpoint algorithms from lala-core.
- [x] Algorithm: finding the minimum in a sequence.
- [ ] Improve minimum algorithm to support computation over a grid.
- [ ] Algorithm: search an element in an unsorted list.
- [ ] Algorithm: union-find.
- [ ] Algorithm: breadth-first search algorithm.
- [ ] Algorithm: all-shortest paths algorithm (e.g. Floyd-Warshall).
- [ ] Combinatorial algorithm: [stable marriage problem](https://arxiv.org/pdf/2208.01370), redundant with Turbo?
- [ ] Combinatorial algorithm: [min-cut problems](https://arxiv.org/pdf/2512.18141), redundant with Turbo?
- [ ] Investigate: [stochastic gradient descent](https://proceedings.neurips.cc/paper_files/paper/2011/file/218a0aefd1d1a4be65601cc6ddc1520e-Paper.pdf).
- [ ] Investigate: [asynchronous algorithms](https://web.mit.edu/dimitrib/www/pdc.html)
- [ ] Benchmarking: Fixpoint algorithms VS optimized CUDA algorithms.

## Getting Started

To contribute, please fork the repository and send us your pull requests.
For the available lattices, you can check out [lala-interval](https://github.com/lattice-land/lala-interval/).

```
mkdir lattice-land
cd lattice-land
git clone <your fork of lala-fixpoint>
git clone git@github.com:lattice-land/cuda-battery.git
git clone git@github.com:lattice-land/lala-interval.git
cd <your fork of lala-fixpoint>
cmake --workflow --preset gpu-release-local --fresh
./build/gpu-release-local/minimum
```

You can add new binaries in `CMakeLists.txt`.

