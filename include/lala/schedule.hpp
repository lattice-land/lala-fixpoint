// Copyright 2026 Pierre Talbot, Wei Huang

#ifndef LALA_FIXPOINT_SCHEDULE_HPP
#define LALA_FIXPOINT_SCHEDULE_HPP

#include <cassert>
#include <concepts>
#include "battery/utility.hpp"
#include "battery/allocator.hpp"
#include "battery/vector.hpp"
#include "battery/group.hpp"

namespace lala {

/** A schedule tells a fixpoint engine which functions to execute during one iteration:
 * the functions `s[0], ..., s[s.size()-1]`.
 * The engine reads `size()` and `operator[]` again at every iteration. */
template <class S>
concept Schedule = requires(const S& s, int k) {
  { s.size() } -> std::convertible_to<int>;
  { s[k] } -> std::convertible_to<int>;
};

/** A dynamic schedule is a schedule that changes between two iterations.
 * The engine calls `refine()` between two iterations, with all the threads of its group, but not after the last iteration: the functions deactivated during the last iteration stay in the schedule until the next `refine()`.
 * The engine calls `refine()` after a barrier, and synchronizes its group after `refine()`, so `refine()` does not need to start or end with a barrier. */
template <class S>
concept DynamicSchedule = Schedule<S> && requires(S& s) { s.refine(); };

/** A schedule with a filter: `s.is_active(i)` is `false` if the function `i` must not be executed anymore, even if it is still in the schedule. */
template <class S>
concept FilteredSchedule = Schedule<S> && requires(const S& s, int i) {
  { s.is_active(i) } -> std::convertible_to<bool>;
};

/** The static schedule of all the functions `0, ..., n-1`. */
struct AllOf {
  int n;
  CUDA INLINE constexpr int size() const { return n; }
  CUDA INLINE constexpr int operator[](int k) const { return k; }
  CUDA INLINE constexpr bool is_active(int) const { return true; }
};

/** A static view of the schedule `s`: the fixpoint engine never calls `s.refine()` on it.
 * Use it to keep a dynamic schedule unchanged during a fixpoint, and to refine it yourself afterwards.
 * The functions deactivated during the fixpoint keep being executed until you call `s.refine()`.
 * \code
 * fp.fixpoint(static_view(active), [&](int i) {
 *   bool changed = deduce(i);
 *   if(entailed(i)) { active.deactivate(i); }
 *   return changed;
 * });
 * active.refine(); // The fixpoint ends with a barrier, so we can refine right away.
 * __syncthreads(); // On GPU: `refine` does not synchronize on exit.
 * \endcode
 */
template <class S>
class StaticView {
  const S& s;
public:
  CUDA explicit StaticView(const S& s): s(s) {}
  CUDA INLINE int size() const { return s.size(); }
  CUDA INLINE int operator[](int k) const { return s[k]; }

  /** Up to date even if `s` was not refined since the last `s.deactivate(i)`. */
  CUDA INLINE bool is_active(int i) const requires FilteredSchedule<S> { return s.is_active(i); }
};

template <class S>
  requires Schedule<S>
CUDA StaticView<S> static_view(const S& s) {
  return StaticView<S>(s);
}

/** A dynamic schedule over the functions `0, ..., n-1`, from which functions can be retired.
 * During an iteration, any function can retire a function `i` (usually itself) by calling `deactivate(i)`.
 * The function `i` is removed from the schedule by `refine()`, at the end of the iteration.
 *
 * This version is sequential: use it with `GaussSeidelIteration`.
 *
 * Example, removing the propagators that are entailed:
 * \code
 * ActiveSetCPU<> active(n);
 * GaussSeidelIteration{}.fixpoint(active, [&](int i) {
 *   bool changed = deduce(i);
 *   if(entailed(i)) { active.deactivate(i); }
 *   return changed;
 * });
 * \endcode
 */
template <class Allocator = battery::standard_allocator>
class ActiveSetCPU {
public:
  using allocator_type = Allocator;

private:
  /** The functions `indexes[0..n)` are active, the functions `indexes[n..)` are retired. */
  battery::vector<int, allocator_type> indexes;

  /** `active[i]` is `false` if the function `i` was deactivated. */
  battery::vector<bool, allocator_type> active;

  /** The number of active functions. */
  int n;

  /** `true` if a function was deactivated since the last `refine()`. */
  bool dirty;

public:
  /** Activate the functions `0, ..., n-1`. */
  CUDA ActiveSetCPU(int n, const allocator_type& alloc = allocator_type())
   : indexes(n, alloc), active(n, true, alloc), n(n), dirty(false)
  {
    for(int i = 0; i < n; ++i) {
      indexes[i] = i;
    }
  }

  /** \return The number of active functions. */
  CUDA int size() const { return n; }

  /** \return The `k`-th active function. */
  CUDA int operator[](int k) const { return indexes[k]; }

  CUDA bool is_active(int i) const { return active[i]; }

  /** Retire the function `i`, it is removed from the schedule at the next `refine()`. */
  CUDA void deactivate(int i) {
    active[i] = false;
    dirty = true;
  }

  /** Remove the deactivated functions from the schedule. */
  CUDA void refine() {
    if(!dirty) {
      return;
    }
    for(int k = 0; k < n; ) {
      if(!active[indexes[k]]) {
        battery::swap(indexes[k], indexes[--n]);
      }
      else {
        ++k;
      }
    }
    dirty = false;
  }

  /** Activate all the functions again. */
  CUDA void reset() {
    n = static_cast<int>(indexes.size());
    for(int i = 0; i < n; ++i) {
      active[i] = true;
    }
    dirty = false;
  }
};

#ifdef __CUDACC__

/** Same as `ActiveSetCPU`, but for block-wide fixpoint engines (`BlockAsynchronousFixpointGPU` and `FixpointEngine<battery::WarpsOfBlock>`).
 * `refine()` compacts the active functions with all the threads of the block.
 * \tparam TPB The number of threads per block, it must be equal to `blockDim.x` and a multiple of 32.
 * \tparam ScratchpadAllocator The allocator of the scratchpad.
 *
 * Scratchpad: a vector of integers owned by the caller and given by reference to the constructor, so it can be shared among several algorithms.
 * Its size must be at least `scratchpad_size()`.
 * `refine()` uses it, so it must not be used in parallel elsewhere while `refine()` runs, and other uses must be separated from `refine()` by a barrier.
 * For efficiency, its data should be in shared memory.
 *
 * The object must be shared by all the threads of the block: construct it with `battery::make_unique_block`.
 *
 * `refine()` and `reset()` synchronize the threads neither on entry nor on exit.
 * Before calling them, make sure all the threads have exited the other methods of this object (e.g., with a barrier).
 * After calling them yourself, call `__syncthreads()` before reading the active set.
 *
 * Example:
 * \code
 * using ActiveSet = ActiveSetGPU<bt::global_allocator, TPB>;
 * bt::unique_ptr<bt::vector<int, bt::global_allocator>, bt::global_allocator> scratchpad_ptr;
 * auto& scratchpad = bt::make_unique_block(scratchpad_ptr, ActiveSet::scratchpad_size());
 * bt::unique_ptr<ActiveSet, bt::global_allocator> active_ptr;
 * ActiveSet& active = bt::make_unique_block(active_ptr, n, scratchpad);
 * BlockAsynchronousFixpointGPU{}.fixpoint(active, [&](int i) {
 *   bool changed = deduce(i);
 *   if(entailed(i)) { active.deactivate(i); }
 *   return changed;
 * });
 * active.reset();  // No barrier needed before: the fixpoint ends with a barrier, after which the active set is not read.
 * __syncthreads(); // `reset` does not synchronize on exit.
 * // ... use `active` again ...
 * __syncthreads(); // All the threads must be done with `active` before `active_ptr` is destroyed.
 * \endcode
 */
template <class Allocator, int TPB, class ScratchpadAllocator = Allocator>
class ActiveSetGPU {
  static_assert(TPB % 32 == 0, "The number of threads per block must be a multiple of 32.");

public:
  using allocator_type = Allocator;
  using scratchpad_type = battery::vector<int, ScratchpadAllocator>;

  /** The minimal size of the scratchpad: the number of active functions per warp in a chunk, double-buffered (see `refine()`). */
  CUDA INLINE static constexpr int scratchpad_size() { return 2 * (TPB / 32); }

private:
  using ivector = battery::vector<int, allocator_type>;
  using bvector = battery::vector<bool, allocator_type>;

  /** The indexes of the active functions are `indexes[0..count)`.
   * The size of `indexes` is always `n`: we never resize it. */
  ivector indexes;

  /** The number of active functions. */
  int count;

  /** `active[i]` is `false` if the function `i` was deactivated. */
  bvector active;

  /** `true` if a function was deactivated since the last `refine()`. */
  bool dirty;

  /** The scratchpad owned by the caller, of size at least `scratchpad_size()`. */
  scratchpad_type& scratchpad;

public:
  /** Activate the functions `0, ..., n-1`.
   * It is executed by a single thread (e.g., by `battery::make_unique_block`).
   * The allocator is passed last, as expected by `battery::allocate_unique`. */
  __device__ ActiveSetGPU(int n, scratchpad_type& scratchpad, const allocator_type& alloc = allocator_type())
   : indexes(n, alloc), count(n), active(n, true, alloc), dirty(false), scratchpad(scratchpad)
  {
    assert(scratchpad.size() >= scratchpad_size());
    for(int i = 0; i < n; ++i) {
      indexes[i] = i;
    }
  }

  /** \return The number of active functions. */
  CUDA int size() const { return count; }

  /** \return The `k`-th active function. */
  CUDA int operator[](int k) const { return indexes[k]; }

  CUDA bool is_active(int i) const { return active[i]; }

  /** Retire the function `i`, it is removed from the schedule at the next `refine()`.
   * Several threads can call it concurrently. */
  CUDA void deactivate(int i) {
    active[i] = false;
    dirty = true;
  }

  /** Remove the deactivated functions from the schedule, with all the threads of the block.
   *
   * Precondition: call it after a barrier following the last `deactivate()`, and do not call any other method until a barrier after `refine()`.
   * The fixpoint engine satisfies this precondition (it calls `refine()` between two barriers).
   * Hence, all the threads read the same value of `dirty`: it is only cleared by the thread 0 after the first barrier of the loop below, which all the threads reach after reading it.
   *
   * It does not synchronize on exit: call `__syncthreads()` before reading the refined schedule (the fixpoint engine does it for you).
   *
   * The compaction is done in place, by chunks of `TPB` functions:
   * indexes:   0 1 2 3   (the active functions)
   * active:    1 0 0 1   (by function index)
   * pos:       0 1 1 1   (exclusive prefix sum of `active[indexes[k]]`)
   * indexes:   0 3       (after compaction)
   * The position `pos` of an active function is the number of active functions in the previous warps of the chunk, plus the number of active functions in the previous lanes of its warp.
   * The lane 0 of each warp writes the number of active functions of its warp in the scratchpad (computed with a ballot), and after the barrier, the lane `l < warp` reads the one of the warp `l`, which is summed over the warp.
   * The barrier also returns the number of active functions of the chunk (`count_sync`).
   * The new position `carry + pos` of a function is never greater than its old position `k`, because `carry <= base` and `pos <= threadIdx.x`.
   * Hence, we never overwrite an index not yet read: those of the current chunk are read before the barrier preceding the writes, and those of the next chunks are after `base + TPB`.
   * In particular, `id` is kept in a register across the barrier: reading `indexes[k]` again after the barrier would race with the compaction.
   *
   * There is a single barrier per chunk because the scratchpad is double-buffered: the chunk `j` writes its warp totals in the half `j % 2` before its barrier, and reads them after.
   * The chunk `j + 2` overwrites this half only after the barrier of the chunk `j + 1`, which no thread reaches before reading the totals of the chunk `j`.
   *
   * We read `count` directly in the loop instead of a copy in a register: the compiler cannot unroll the loop (because `count` might change), which saves registers.
   * The thread 0 writes the new `count` after the barrier of the last chunk, so the only reads that might see it are the last tests `base < count`, for which `base >= count >= carry`: both values end the loop.
   */
  __device__ void refine() {
    assert(TPB == blockDim.x);
    if(!dirty) {
      return;
    }
    battery::ThisBlock block;
    battery::ThisWarp lanes;
    int warp = battery::WarpsOfBlock{}.rank();
    int lane = lanes.rank();
    int carry = 0; // The number of active functions in `indexes[0..base)`.
    for(int base = 0; base < count; base += TPB) {
      int k = base + block.rank();
      int id = k < count ? indexes[k] : -1;
      bool keep = k < count && active[id];
      unsigned int mask = lanes.ballot_sync(keep);
      int half = ((base / TPB) % 2) * (TPB / 32); // The half of the scratchpad used by this chunk.
      if(lane == 0) {
        scratchpad[half + warp] = battery::popcount(mask);
      }
      // The warp totals are visible, all the indexes of this chunk are read before we overwrite them, and `total` is the number of active functions in this chunk.
      int total = block.count_sync(keep);
      // The lane `l < warp` holds the number of active functions of the warp `l`.
      int prefix = lanes.reduce_add_sync(lane < warp ? scratchpad[half + lane] : 0);
      if(keep) {
        indexes[carry + prefix + battery::popcount(mask & ((1u << lane) - 1u))] = id;
      }
      carry += total;
    }
    if(threadIdx.x == 0) {
      // See above why the other threads can read `count` concurrently.
      count = carry;
      dirty = false;
    }
    // No barrier on exit: the caller synchronizes before reading the refined schedule (the engine does).
  }

  /** Activate all the functions again, with all the threads of the block.
   * Precondition: all the threads have exited the other methods of this object and finished reading the active set (e.g., after a barrier).
   * It does not synchronize on exit: call `__syncthreads()` before using the active set. */
  __device__ void reset() {
    int n = static_cast<int>(indexes.size());
    if(threadIdx.x == 0) {
      count = n;
      dirty = false;
    }
    for(int i = threadIdx.x; i < n; i += blockDim.x) {
      indexes[i] = i;
      active[i] = true;
    }
  }
};

#endif // __CUDACC__

/** Map each event (usually a variable) to the functions depending on it, in compressed sparse row format.
 * It is built once on the host, and is read-only afterwards. */
template <class Allocator = battery::standard_allocator>
class DependencyGraph {
public:
  using allocator_type = Allocator;

private:
  int n;
  battery::vector<int, allocator_type> offsets;
  battery::vector<int, allocator_type> functions;

  /** Call `f(v, i)` once per function `i` and event `v` such that `i` depends on `v`. */
  template <class Deps, class F>
  void for_each_dependency(const Deps& deps, const F& f) const {
    // The last function in which each event was seen (`offsets.size()` instead of `num_events()` avoids a wrong GCC warning).
    battery::vector<int> seen(offsets.size(), -1);
    for(int i = 0; i < n; ++i) {
      deps(i, [&](int v) {
        assert(v >= 0 && v < num_events());
        if(seen[v] != i) {
          seen[v] = i;
          f(v, i);
        }
      });
    }
  }

public:
  /** `deps(i, visit)` must call `visit(v)` for each event `v` the function `i` depends on.
   * It can visit the same event several times. */
  template <class Deps>
  DependencyGraph(int num_functions, int num_events, const Deps& deps, const allocator_type& alloc = allocator_type())
   : n(num_functions), offsets(static_cast<size_t>(num_events) + 1, 0, alloc), functions(alloc)
  {
    for_each_dependency(deps, [&](int v, int) { ++offsets[v + 1]; });
    for(int v = 0; v < num_events; ++v) {
      offsets[v + 1] += offsets[v];
    }
    functions = battery::vector<int, allocator_type>(static_cast<size_t>(offsets[num_events]), 0, alloc);
    battery::vector<int> next(offsets);
    for_each_dependency(deps, [&](int v, int i) { functions[next[v]++] = i; });
  }

  CUDA int num_functions() const { return n; }
  CUDA int num_events() const { return static_cast<int>(offsets.size()) - 1; }

  /** The functions depending on the event `v` are `function(j)` for `j` in `[begin(v), end(v))`. */
  CUDA int begin(int v) const { return offsets[v]; }
  CUDA int end(int v) const { return offsets[v + 1]; }
  CUDA int function(int j) const { return functions[j]; }
};

#ifdef __CUDACC__

/** An event-driven dynamic schedule: a function is executed again only if an event it depends on occurred.
 * It is sparse: the functions to schedule are appended to a list with atomic operations, hence the cost of `refine()` only depends on the events touched.
 * If many functions are scheduled in each iteration, `DenseWorklistGPU` is usually faster.
 *
 * Use it with block-wide fixpoint engines (`BlockAsynchronousFixpointGPU` and `FixpointEngine<battery::WarpsOfBlock>`).
 * A function must call `touch(v)` for each event `v` it triggers, and return `true` if and only if it triggered one.
 *
 * Example, where `deduce(i)` returns the variable changed by the function `i`, or -1:
 * \code
 * BlockAsynchronousFixpointGPU{}.fixpoint(worklist, [&](int i) {
 *   int v = deduce(i);
 *   if(v != -1) { worklist.touch(v); }
 *   return v != -1;
 * });
 * \endcode
 *
 * With `battery::WarpsOfBlock`, the 32 lanes of a warp execute the same function, which is usually a chunk of 32 smaller functions.
 * The graph must then map the events to the chunks.
 *
 * The object is shared by the threads of a block, and its counters are accessed atomically, so it should be in shared memory.
 * It uses `2 * num_functions + 2 * num_events` integers obtained from `Allocator`.
 *
 * As in `ActiveSetGPU`, the collective methods `refine()`, `reset()` and `clear()` synchronize neither on entry nor on exit.
 * Between two fixpoints, call `reset()`, or `clear()`, `touch(v)` for each change, and `refine()`.
 *
 * \tparam Base The schedule from which the functions are drawn: all of them by default.
 * With a static view of an active set, the functions retired are not scheduled anymore:
 * \code
 * using Worklist = SparseWorklistGPU<Graph, Allocator, StaticView<ActiveSet>>;
 * Worklist& worklist = bt::make_unique_block(worklist_ptr, graph, static_view(active));
 * BlockAsynchronousFixpointGPU{}.fixpoint(worklist, [&](int i) {
 *   int v = deduce(i);
 *   if(v != -1) { worklist.touch(v); }
 *   if(entailed(i)) { active.deactivate(i); }
 *   return v != -1;
 * });
 * active.refine(); // The fixpoint ends with a barrier, so we can refine right away.
 * __syncthreads();
 * \endcode
 * `refine()` reads `active.is_active(i)`, so it must be separated from the last `active.deactivate(i)` by a barrier (the engine does it), but the active set does not need to be refined during the fixpoint.
 * After `reset()`, the schedule is the active set itself: the functions retired since the last `active.refine()` are executed once more.
 * If the retired functions might change something again (e.g., after backtracking), call `active.reset()` and `reset()`.
 * With `battery::WarpsOfBlock`, the active set is over the chunks as well: retire a chunk when its 32 functions can be retired.
 */
template <class Graph, class Allocator, class Base = AllOf>
  requires FilteredSchedule<Base>
class SparseWorklistGPU {
public:
  using graph_type = Graph;
  using allocator_type = Allocator;
  using base_type = Base;

private:
  const graph_type& graph;
  base_type base;

  /** The schedule is `frontier[0..count)`, or `base` if `all` is `true`.
   * It is only read during an iteration, and only written during `refine()`. */
  battery::vector<int, allocator_type> frontier;
  int count;
  bool all;

  /** The events touched since the last `refine()`. */
  battery::vector<int, allocator_type> touched;
  int num_touched;

  /** The size of the next frontier. */
  int next_count;

  /** An event is in `touched`, or a function in the next frontier, if its stamp is equal to `epoch`.
   * Incrementing `epoch` empties both sets. */
  battery::vector<unsigned int, allocator_type> event_stamps;
  battery::vector<unsigned int, allocator_type> function_stamps;
  unsigned int epoch;

  /** \return `true` for exactly one call on `stamp` per epoch. */
  __device__ INLINE bool first_visit(unsigned int& stamp) {
    unsigned int e = epoch;
    return atomicExch(&stamp, e) != e;
  }

  __device__ INLINE void next_epoch() {
    num_touched = 0;
    next_count = 0;
    if(++epoch == 0) { // Overflow: erase the old stamps.
      for(size_t v = 0; v < event_stamps.size(); ++v) { event_stamps[v] = 0; }
      for(size_t i = 0; i < function_stamps.size(); ++i) { function_stamps[i] = 0; }
      epoch = 1;
    }
  }

public:
  /** Executed by a single thread. The graph is not copied, but `base` is. The schedule contains all the functions of `base`. */
  __device__ SparseWorklistGPU(const graph_type& graph, const base_type& base, const allocator_type& alloc = allocator_type())
   : graph(graph), base(base)
   , frontier(graph.num_functions(), alloc), count(0), all(true)
   , touched(graph.num_events(), alloc), num_touched(0), next_count(0)
   , event_stamps(graph.num_events(), 0u, alloc), function_stamps(graph.num_functions(), 0u, alloc), epoch(1)
  {}

  /** Same as above with all the functions of the graph. */
  __device__ SparseWorklistGPU(const graph_type& graph, const allocator_type& alloc = allocator_type())
    requires std::same_as<base_type, AllOf>
   : SparseWorklistGPU(graph, AllOf{graph.num_functions()}, alloc)
  {}

  /** The number of functions in the schedule. */
  CUDA int size() const { return all ? base.size() : count; }

  /** The `k`-th function of the schedule. */
  CUDA int operator[](int k) const { return all ? base[k] : frontier[k]; }

  /** Signal that the event `v` occurred. Several threads can call it concurrently. */
  __device__ void touch(int v) {
    if(first_visit(event_stamps[v])) {
      touched[atomicAdd(&num_touched, 1)] = v;
    }
  }

  /** Schedule the active functions depending on the events touched since the last `refine()`. */
  __device__ void refine() {
    for(int k = threadIdx.x; k < num_touched; k += blockDim.x) {
      int v = touched[k];
      int end = graph.end(v);
      for(int j = graph.begin(v); j < end; ++j) {
        int i = graph.function(j);
        if(base.is_active(i) && first_visit(function_stamps[i])) {
          frontier[atomicAdd(&next_count, 1)] = i;
        }
      }
    }
    // The other threads might still be reading `num_touched` and `epoch`.
    __syncthreads();
    if(threadIdx.x == 0) {
      count = next_count;
      all = false;
      next_epoch();
    }
  }

  /** Schedule all the functions of `base`. */
  __device__ void reset() {
    if(threadIdx.x == 0) {
      all = true;
      next_epoch();
    }
  }

  /** Schedule nothing. */
  __device__ void clear() {
    if(threadIdx.x == 0) {
      all = false;
      count = 0;
      next_epoch();
    }
  }
};

/** Same as `SparseWorklistGPU`, but dense: the events touched and the functions to schedule are marked by flags, and `refine()` lists the functions marked with a prefix sum, without atomic operations.
 * `refine()` reads the flags of all the events and functions of the graph, whereas the cost of `SparseWorklistGPU::refine()` only depends on the events touched.
 * Hence, this class is meant for fixpoints scheduling many functions per iteration, and `SparseWorklistGPU` for those scheduling very few of them.
 * The functions in the schedule are sorted.
 *
 * \tparam TPB The number of threads per block, it must be equal to `blockDim.x` and a multiple of 32.
 * \tparam Base The schedule from which the functions are drawn, see `SparseWorklistGPU`.
 *
 * The object is shared by the threads of a block, and should be in shared memory.
 * It uses `num_functions` integers, and about `num_functions + num_events` bytes obtained from `Allocator`.
 *
 * The flags are written concurrently without atomics, but only with the same value (1).
 * They are read and erased by a single thread, and a barrier always separates these two phases.
 */
template <class Graph, class Allocator, int TPB, class Base = AllOf>
  requires FilteredSchedule<Base>
class DenseWorklistGPU {
  static_assert(TPB % 32 == 0, "The number of threads per block must be a multiple of 32.");

public:
  using graph_type = Graph;
  using allocator_type = Allocator;
  using base_type = Base;

private:
  /** Eight flags, of one byte each and equal to 0 or 1. */
  using word_type = unsigned long long;
  using flags_type = battery::vector<word_type, allocator_type>;

  /** The warps read the flags of the functions by rows of 32 words, one per lane. */
  static constexpr int row_size = 32 * sizeof(word_type);

  const graph_type& graph;
  base_type base;

  /** The schedule is `frontier[0..count)`, or `base` if `all` is `true`.
   * It is only read during an iteration, and only written during `refine()`. */
  battery::vector<int, allocator_type> frontier;
  int count;
  bool all;

  /** The flag `v` is set if the event `v` was touched since the last `refine()`. */
  flags_type touched;

  /** The flag `scheduled_index(i)` is set if the function `i` is in the next frontier.
   * All the flags are equal to 0 outside of `refine()`. */
  flags_type scheduled;

  /** The number of functions scheduled by each warp, see `refine()`. */
  int warp_totals[TPB / 32];

  __device__ INLINE static void set_flag(flags_type& flags, int i) {
    reinterpret_cast<unsigned char*>(flags.data())[i] = 1;
  }

  /** In a row, the function `32 * j + lane` is the byte `j` of the word `lane`.
   * Hence, the lanes reading the byte `j` of their word read 32 consecutive functions. */
  CUDA INLINE static constexpr int scheduled_index(int i) {
    int k = i % row_size;
    return (i - k) + (k % 32) * static_cast<int>(sizeof(word_type)) + k / 32;
  }

  /** Forget the events touched, with all the threads of the block. */
  __device__ INLINE void erase_touched() {
    for(size_t w = threadIdx.x; w < touched.size(); w += blockDim.x) {
      touched[w] = 0;
    }
  }

public:
  /** Executed by a single thread. The graph is not copied, but `base` is. The schedule contains all the functions of `base`. */
  __device__ DenseWorklistGPU(const graph_type& graph, const base_type& base, const allocator_type& alloc = allocator_type())
   : graph(graph), base(base)
   , frontier(graph.num_functions(), alloc), count(0), all(true)
   , touched((graph.num_events() + sizeof(word_type) - 1) / sizeof(word_type), word_type{0}, alloc)
   , scheduled(static_cast<size_t>((graph.num_functions() + row_size - 1) / row_size) * 32, word_type{0}, alloc)
  {}

  /** Same as above with all the functions of the graph. */
  __device__ DenseWorklistGPU(const graph_type& graph, const allocator_type& alloc = allocator_type())
    requires std::same_as<base_type, AllOf>
   : DenseWorklistGPU(graph, AllOf{graph.num_functions()}, alloc)
  {}

  /** The number of functions in the schedule. */
  CUDA int size() const { return all ? base.size() : count; }

  /** The `k`-th function of the schedule. */
  CUDA int operator[](int k) const { return all ? base[k] : frontier[k]; }

  /** Signal that the event `v` occurred. Several threads can call it concurrently. */
  __device__ void touch(int v) {
    set_flag(touched, v);
  }

  /** Schedule the active functions depending on the events touched since the last `refine()`.
   *
   * The functions marked are listed as in `ActiveSetGPU::refine()`: the position of a function is the number of functions marked in the previous warps, plus those in the previous lanes of its warp (computed with a ballot).
   * However, each warp lists its own segment of the flags, instead of sharing each chunk with the other warps.
   * This is possible because the flags are not overwritten by the list, contrary to `ActiveSetGPU` which compacts in place.
   * Hence, the warps only synchronize once, to know how many functions are marked in the previous segments, instead of once per chunk.
   */
  __device__ void refine() {
    assert(TPB == blockDim.x);
    battery::ThisWarp lanes;
    int warp = battery::WarpsOfBlock{}.rank();
    int lane = lanes.rank();

    // I. Mark the functions depending on the events touched.
    for(size_t w = threadIdx.x; w < touched.size(); w += TPB) {
      word_type flags = touched[w];
      if(flags != 0) {
        touched[w] = 0;
        for(; flags != 0; flags &= flags - 1) {
          int v = static_cast<int>(w * sizeof(word_type)) + battery::countr_zero(flags) / 8;
          int end = graph.end(v);
          for(int j = graph.begin(v); j < end; ++j) {
            int i = graph.function(j);
            if(base.is_active(i)) {
              set_flag(scheduled, scheduled_index(i));
            }
          }
        }
      }
    }
    __syncthreads();

    // II. Count the functions marked in the segment of each warp, which is made of the rows `[first, last)`.
    int rows = static_cast<int>(scheduled.size() / 32);
    int rows_per_warp = (rows + TPB / 32 - 1) / (TPB / 32);
    int first = battery::min(warp * rows_per_warp, rows);
    int last = battery::min(first + rows_per_warp, rows);
    int marked = 0;
    for(int r = first; r < last; ++r) {
      marked += battery::popcount(scheduled[32 * r + lane]);
    }
    marked = lanes.reduce_add_sync(marked);
    if(lane == 0) {
      warp_totals[warp] = marked;
    }
    __syncthreads();
    // The lane `l < warp` holds the number of functions marked in the segment of the warp `l`.
    int position = lanes.reduce_add_sync(lane < warp ? warp_totals[lane] : 0);
    int end_position = position + marked;

    // III. List the functions marked, 32 at a time, and erase the flags, until this warp listed all the functions it counted.
    for(int r = first; position < end_position; ++r) {
      word_type flags = scheduled[32 * r + lane];
      if(lanes.any_sync(flags != 0)) {
        if(flags != 0) {
          scheduled[32 * r + lane] = 0;
        }
        for(int j = 0; j < static_cast<int>(sizeof(word_type)); ++j) {
          bool keep = (flags >> (8 * j)) & 1;
          unsigned int mask = lanes.ballot_sync(keep);
          if(keep) {
            frontier[position + battery::popcount(mask & ((1u << lane) - 1u))] = r * row_size + 32 * j + lane;
          }
          position += battery::popcount(mask);
        }
      }
    }
    if(threadIdx.x == TPB - 1) {
      count = position; // The last warp counted the functions of all the segments.
      all = false;
    }
    // No barrier on exit: the caller synchronizes before reading the refined schedule (the engine does).
  }

  /** Schedule all the functions of `base`. */
  __device__ void reset() {
    erase_touched();
    if(threadIdx.x == 0) {
      all = true;
    }
  }

  /** Schedule nothing. */
  __device__ void clear() {
    erase_touched();
    if(threadIdx.x == 0) {
      all = false;
      count = 0;
    }
  }
};

#endif // __CUDACC__

} // namespace lala

#endif
