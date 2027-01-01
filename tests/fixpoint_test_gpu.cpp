// Copyright 2026 Pierre Talbot

#include <cstdio>
#include <climits>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <new>
#include "battery/allocator.hpp"
#include "battery/unique_ptr.hpp"
#include "battery/vector.hpp"
#include "lala/fixpoint.hpp"

namespace bt = ::battery;
using namespace lala;

static int failures = 0;
#define CHECK(c) do { if(!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while(0)

constexpr int TPB = 256;

static_assert(std::is_empty_v<BlockAsynchronousFixpointGPU>);
static_assert(std::is_empty_v<WarpAsynchronousFixpointGPU>);
static_assert(std::is_empty_v<FixpointEngine<bt::WarpsOfBlock>>);
static_assert(DynamicSchedule<ActiveSetGPU<bt::global_allocator, TPB>>);

template <class T>
T* managed_array(size_t n) {
  T* ptr;
  CUDAEX(cudaMallocManaged(&ptr, n * sizeof(T)));
  memset(ptr, 0, n * sizeof(T));
  return ptr;
}

/** I. Minimum of an array. */

struct MinResult {
  int min;
  int it1;      // Iterations of the first fixpoint (thread 0).
  int it2;      // Iterations of a second fixpoint, called right after the first one without barrier.
  int it3;      // Iterations of a third fixpoint, right after a fixpoint that ended after one iteration (grid only).
  int disagree; // Number of threads whose number of iterations differs from the one of thread 0.
};

__global__ void block_min_kernel(const int* v, int n, MinResult* r) {
  __shared__ int m;
  if(threadIdx.x == 0) {
    m = INT_MAX;
  }
  __syncthreads();
  BlockAsynchronousFixpointGPU fp;
  auto f = [&](int i) { int old = atomicMin(&m, v[i]); return v[i] < old; };
  int it1 = fp.fixpoint(n, f);
  int it2 = fp.fixpoint(n, f);
  if(threadIdx.x == 0) {
    r->min = m;
    r->it1 = it1;
    r->it2 = it2;
  }
  __syncthreads();
  if(it1 != r->it1) {
    atomicAdd(&r->disagree, 1);
  }
}

__global__ void grid_min_kernel(const int* v, int n, MinResult* r, int* m) {
  auto grid = cooperative_groups::this_grid();
  bt::unique_ptr<GridAsynchronousFixpointGPU, bt::global_allocator> fp_ptr;
  GridAsynchronousFixpointGPU& fp = bt::make_unique_grid(fp_ptr);
  auto f = [&](int i) { int old = atomicMin(m, v[i]); return v[i] < old; };
  int it1 = fp.fixpoint(n, f);
  int it2 = fp.fixpoint(n, f);
  int it3 = fp.fixpoint(n, f);
  if(grid.thread_rank() == 0) {
    r->min = *m;
    r->it1 = it1;
    r->it2 = it2;
    r->it3 = it3;
  }
  grid.sync();
  if(it1 != r->it1) {
    atomicAdd(&r->disagree, 1);
  }
  grid.sync(); // All the threads are done with `fp` before `fp_ptr` is destroyed.
}

/** Same as `grid_min_kernel` with a single fixpoint, but on an engine allocated by the host and reused across launches. */
__global__ void grid_min_reuse_kernel(const int* v, int n, GridAsynchronousFixpointGPU* fp, MinResult* r, int* m) {
  auto grid = cooperative_groups::this_grid();
  auto f = [&](int i) { int old = atomicMin(m, v[i]); return v[i] < old; };
  int it1 = fp->fixpoint(n, f);
  if(grid.thread_rank() == 0) {
    r->min = *m;
    r->it1 = it1;
  }
  grid.sync();
  if(it1 != r->it1) {
    atomicAdd(&r->disagree, 1);
  }
}

void check_min(const MinResult& r, int expected, int blocks, int threads) {
  printf("minimum on %d block(s) of %d thread(s): iterations %d then %d\n", blocks, threads, r.it1, r.it2);
  CHECK(r.min == expected);
  CHECK(r.it1 == 2); // The first iteration finds the minimum, the second detects the fixpoint.
  CHECK(r.it2 == 1); // Already a fixpoint.
  CHECK(r.disagree == 0);
}

void test_minimum() {
  const int n = 1000000;
  int* v = managed_array<int>(n);
  std::mt19937 gen{42};
  std::uniform_int_distribution<int> dist{-10000000, 10000000};
  for(int i = 0; i < n; ++i) {
    v[i] = dist(gen);
  }
  int expected = *std::min_element(v, v + n);
  MinResult* r = managed_array<MinResult>(1);

  for(int threads : {1, 2, 100, 128, 256}) {
    memset(r, 0, sizeof(MinResult));
    block_min_kernel<<<1, threads>>>(v, n, r);
    CUDAEX(cudaDeviceSynchronize());
    check_min(*r, expected, 1, threads);
  }

  int dev = 0, supports_coop = 0, num_sms = 0;
  CUDAEX(cudaDeviceGetAttribute(&supports_coop, cudaDevAttrCooperativeLaunch, dev));
  CUDAEX(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
  if(!supports_coop) {
    printf("Device does not support cooperative launch, grid tests skipped.\n");
  }
  else {
    int* m = managed_array<int>(1);
    // Reused by all the launches below, whatever their shape: its flags rotate across the launches.
    GridAsynchronousFixpointGPU* shared_fp = managed_array<GridAsynchronousFixpointGPU>(1);
    new(shared_fp) GridAsynchronousFixpointGPU();
    for(int blocks : {2, 16, 48}) {
      for(int threads : {1, 100, 256}) {
        int blocks_per_sm = 0, reuse_blocks_per_sm = 0;
        CUDAEX(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, grid_min_kernel, threads, 0));
        CUDAEX(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&reuse_blocks_per_sm, grid_min_reuse_kernel, threads, 0));
        if(blocks > std::min(blocks_per_sm, reuse_blocks_per_sm) * num_sms) {
          printf("minimum on %d blocks of %d threads: skipped, the blocks cannot be co-resident.\n", blocks, threads);
          continue;
        }
        memset(r, 0, sizeof(MinResult));
        *m = INT_MAX;
        void* args[] = {&v, (void*)&n, &r, &m};
        CUDAEX(cudaLaunchCooperativeKernel((void*)grid_min_kernel, dim3(blocks), dim3(threads), args));
        CUDAEX(cudaDeviceSynchronize());
        check_min(*r, expected, blocks, threads);
        CHECK(r->it3 == 1);
        // From `INT_MAX`, then from the minimum, in two launches.
        *m = INT_MAX;
        for(int expected_it : {2, 1}) {
          memset(r, 0, sizeof(MinResult));
          void* reuse_args[] = {&v, (void*)&n, &shared_fp, &r, &m};
          CUDAEX(cudaLaunchCooperativeKernel((void*)grid_min_reuse_kernel, dim3(blocks), dim3(threads), reuse_args));
          CUDAEX(cudaDeviceSynchronize());
          CHECK(r->min == expected);
          CHECK(r->it1 == expected_it);
          CHECK(r->disagree == 0);
        }
      }
    }
    CUDAEX(cudaFree(shared_fp));
    CUDAEX(cudaFree(m));
  }
  CUDAEX(cudaFree(r));
  CUDAEX(cudaFree(v));
}

/** II. Stop condition: every function always changes something, only `must_stop` ends the fixpoint. */

__global__ void block_stop_kernel(int n, int* x_out, int* it_out) {
  __shared__ int x;
  if(threadIdx.x == 0) {
    x = 0;
  }
  __syncthreads();
  int it = BlockAsynchronousFixpointGPU{}.fixpoint(n,
    [&](int) { atomicAdd(&x, 1); return true; },
    [&]{ return atomicAdd(&x, 0) >= 3 * n; });
  if(threadIdx.x == 0) {
    *x_out = x;
    *it_out = it;
  }
}

void test_stop() {
  const int n = 100003;
  int* out = managed_array<int>(2);
  block_stop_kernel<<<1, TPB>>>(n, &out[0], &out[1]);
  CUDAEX(cudaDeviceSynchronize());
  printf("stop: x=%d after %d iterations (3n = %d)\n", out[0], out[1], 3 * n);
  // The stop condition holds after the third iteration, and it may be observed one iteration late.
  CHECK(out[1] == 3 || out[1] == 4);
  CHECK(out[0] == out[1] * n);
  CUDAEX(cudaFree(out));
}

/** III. ActiveSetGPU: the function `i` counts up to `targets[i]`, then retires itself. */

struct SetResult {
  int ok, iterations, size, calls_after_retire;
  int reset_size, retire_size, retire2_size, content_ok;
  int view_iterations, view_size, view_refined_size, view_content_ok;
};

/** Retire the functions `i` for which `g(i)` is `false`, outside of a fixpoint, with all the threads of the block. */
template <class ActiveSet, class G>
__device__ void retire_unless(ActiveSet& active, const G& g) {
  for(int k = threadIdx.x; k < active.size(); k += blockDim.x) {
    if(!g(active[k])) {
      active.deactivate(active[k]);
    }
  }
  // `refine` must be called after a barrier following all the deactivations.
  __syncthreads();
  active.refine();
  __syncthreads(); // `refine` does not synchronize on exit.
}

__global__ void active_set_kernel(int n, int* counters, const int* targets, int* calls_after_retire, SetResult* r) {
  using ActiveSet = ActiveSetGPU<bt::global_allocator, TPB>;
  bt::unique_ptr<bt::vector<int, bt::global_allocator>, bt::global_allocator> scratchpad_ptr;
  auto& scratchpad = bt::make_unique_block(scratchpad_ptr, ActiveSet::scratchpad_size());
  bt::unique_ptr<ActiveSet, bt::global_allocator> active_ptr;
  ActiveSet& active = bt::make_unique_block(active_ptr, n, scratchpad);
  int iterations = BlockAsynchronousFixpointGPU{}.fixpoint(active, [&](int i) {
    if(!active.is_active(i)) {
      atomicAdd(&calls_after_retire[i], 1);
    }
    bool changed = false;
    if(counters[i] < targets[i]) {
      counters[i]++;
      changed = true;
    }
    if(counters[i] == targets[i]) {
      active.deactivate(i);
    }
    return changed;
  });
  if(threadIdx.x == 0) {
    r->iterations = iterations;
    r->size = active.size();
    r->ok = 1;
    for(int i = 0; i < n; ++i) {
      r->ok &= counters[i] == targets[i];
      r->calls_after_retire += calls_after_retire[i];
    }
  }
  __syncthreads(); // The thread 0 is done reading the active set before `reset`.
  active.reset();
  __syncthreads(); // `reset` does not synchronize on exit.
  if(threadIdx.x == 0) {
    r->reset_size = active.size();
  }
  retire_unless(active, [](int i) { return i % 2 == 0; });
  if(threadIdx.x == 0) {
    r->retire_size = active.size();
  }
  retire_unless(active, [](int i) { return i % 4 == 0; });
  if(threadIdx.x == 0) {
    r->retire2_size = active.size();
    r->content_ok = 1;
    for(int k = 0; k < active.size(); ++k) {
      r->content_ok &= active[k] % 4 == 0 && active.is_active(active[k]);
    }
  }
  // Deactivate during the fixpoint, but refine ourselves after the fixpoint.
  __syncthreads(); // The thread 0 is done checking the content of the active set before `reset`.
  active.reset();
  __syncthreads();
  int view_iterations = BlockAsynchronousFixpointGPU{}.fixpoint(static_view(active), [&](int i) {
    if(i % 3 != 0) {
      active.deactivate(i);
    }
    return false;
  });
  if(threadIdx.x == 0) {
    r->view_iterations = view_iterations;
    r->view_size = active.size();
  }
  active.refine();
  __syncthreads();
  if(threadIdx.x == 0) {
    r->view_refined_size = active.size();
    r->view_content_ok = 1;
    for(int k = 0; k < active.size(); ++k) {
      r->view_content_ok &= active[k] % 3 == 0 && active.is_active(active[k]);
    }
  }
  __syncthreads(); // All the threads are done with `active` before it is destroyed.
}

void test_active_set() {
  const int n = 1000; // Not a multiple of TPB.
  int* counters = managed_array<int>(n);
  int* targets = managed_array<int>(n);
  int* calls_after_retire = managed_array<int>(n);
  SetResult* r = managed_array<SetResult>(1);
  for(int i = 0; i < n; ++i) {
    targets[i] = i % 5;
  }
  active_set_kernel<<<1, TPB>>>(n, counters, targets, calls_after_retire, r);
  CUDAEX(cudaDeviceSynchronize());
  printf("active set: %d iterations; reset %d, retire %d, retire %d, content ok=%d\n",
    r->iterations, r->reset_size, r->retire_size, r->retire2_size, r->content_ok);
  CHECK(r->ok == 1);
  CHECK(r->iterations == 5); // Four iterations change something, the fifth one has no function left.
  CHECK(r->size == 0);
  CHECK(r->calls_after_retire == 0);
  CHECK(r->reset_size == n);
  CHECK(r->retire_size == n / 2);
  CHECK(r->retire2_size == n / 4);
  CHECK(r->content_ok == 1);
  printf("active set with static_view: %d iteration(s), size %d, then %d after refine, content ok=%d\n",
    r->view_iterations, r->view_size, r->view_refined_size, r->view_content_ok);
  CHECK(r->view_iterations == 1);
  CHECK(r->view_size == n);                // Not refined during the fixpoint.
  CHECK(r->view_refined_size == (n + 2) / 3); // The multiples of 3 in [0, n).
  CHECK(r->view_content_ok == 1);
  CUDAEX(cudaFree(r));
  CUDAEX(cudaFree(calls_after_retire));
  CUDAEX(cudaFree(targets));
  CUDAEX(cudaFree(counters));
}

/** IV. Nested fixpoint: a block of warps, each warp computes a local fixpoint on a chunk of 32 functions.
 * The function `i` counts up to `targets[i]`. */

__global__ void nested_kernel(int n, int* counters, const int* targets, int* outer_iterations) {
  FixpointEngine<bt::WarpsOfBlock> fp_warps;
  WarpAsynchronousFixpointGPU fp_warp;
  int lane = threadIdx.x % 32;
  int it = fp_warps.fixpoint((n + 31) / 32, [&](int c) {
    int first = 32 * c;
    int m = min(32, n - first);
    int i = first + lane;
    int target = lane < m ? targets[i] : 0; // Loaded once per lane.
    // Lanes `>= m` do not call `f`, but participate in the reduction of the warp.
    return fp_warp.fixpoint(m, [&](int) {
      if(counters[i] < target) {
        counters[i]++;
        return true;
      }
      return false;
    }) > 1;
  });
  if(threadIdx.x == 0) {
    *outer_iterations = it;
  }
}

void test_nested() {
  const int n = 1000; // Not a multiple of 32.
  int* counters = managed_array<int>(n);
  int* targets = managed_array<int>(n);
  int* outer_iterations = managed_array<int>(1);
  for(int i = 0; i < n; ++i) {
    targets[i] = i % 7;
  }
  nested_kernel<<<1, TPB>>>(n, counters, targets, outer_iterations);
  CUDAEX(cudaDeviceSynchronize());
  printf("nested: %d outer iterations\n", *outer_iterations);
  bool ok = true;
  for(int i = 0; i < n; ++i) {
    ok &= counters[i] == targets[i];
  }
  CHECK(ok);
  CHECK(*outer_iterations == 2); // The warps reach their local fixpoint in the first outer iteration.
  CUDAEX(cudaFree(outer_iterations));
  CUDAEX(cudaFree(targets));
  CUDAEX(cudaFree(counters));
}

/** V. SparseWorklistGPU and DenseWorklistGPU: shortest paths from the vertex 0.
 * With `ThisBlock`, the function `i` relaxes the edge `i`, and depends on the distance of its source.
 * With `WarpsOfBlock`, the function `c` relaxes the 32 edges `32 * c, ..., 32 * c + 31`, one per lane. */

struct Edge { int from, to, weight; };

using Graph = DependencyGraph<bt::managed_allocator>;

/** The kinds of worklist tested. */
struct Sparse {
  template <class Base>
  using worklist_type = SparseWorklistGPU<Graph, bt::global_allocator, Base>;
  static constexpr const char* name = "SparseWorklistGPU";
  static constexpr bool sorted = false;
};

struct Dense {
  template <class Base>
  using worklist_type = DenseWorklistGPU<Graph, bt::global_allocator, TPB, Base>;
  static constexpr const char* name = "DenseWorklistGPU";
  static constexpr bool sorted = true;
};

/** \return `true` if the functions of the schedule `s` are in strictly increasing order, hence without duplicates. */
template <class S>
__device__ bool is_sorted(const S& s) {
  for(int k = 1; k < s.size(); ++k) {
    if(s[k - 1] >= s[k]) {
      return false;
    }
  }
  return true;
}

constexpr int INF = INT_MAX / 2;

/** The number of edges relaxed by a function. */
template <class Group>
constexpr int chunk_size = std::is_same_v<Group, bt::WarpsOfBlock> ? 32 : 1;

struct WorklistResult {
  int iterations, iterations_after_reset, iterations_incremental;
  int stop_iterations, size_after_clear, incremental_size;
  int calls, calls_incremental;
  int touched_size, touched_sum_ok, touched_sorted; // The schedule after touching all the vertices.
};

__device__ void copy_dist(int* to, const int* from, int num_vertices) {
  for(int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
    to[v] = from[v];
  }
  __syncthreads();
}

/** `dist` has three rows of `num_vertices` distances: from scratch, after an early stop and `reset`, and incremental. */
template <class Group, class Kind>
__global__ void worklist_kernel(const Graph* graph, const Edge* edges, int n, const int* initial_dist, int new_source, int* dist, WorklistResult* r) {
  using Worklist = typename Kind::template worklist_type<AllOf>;
  static_assert(DynamicSchedule<Worklist>);
  // The counters of the worklist are in shared memory, and its arrays in global memory.
  __shared__ __align__(8) unsigned char worklist_mem[sizeof(Worklist)];
  Worklist& worklist = *reinterpret_cast<Worklist*>(worklist_mem);
  if(threadIdx.x == 0) {
    new(worklist_mem) Worklist(*graph);
  }
  __syncthreads();
  int num_vertices = graph->num_events();
  int calls = 0;
  int* d = dist;
  auto relax = [&](int i) {
    ++calls;
    Edge e = edges[i];
    int candidate = atomicAdd(&d[e.from], 0) + e.weight;
    if(candidate < atomicMin(&d[e.to], candidate)) {
      worklist.touch(e.to);
      return true;
    }
    return false;
  };
  auto fixpoint = [&](const auto& f, const auto&... must_stop) {
    return FixpointEngine<Group>{}.fixpoint(worklist, [&](int k) {
      if constexpr(chunk_size<Group> == 1) {
        return f(k);
      }
      else {
        int i = chunk_size<Group> * k + bt::ThisWarp{}.rank();
        return i < n && f(i); // The last chunk might be incomplete.
      }
    }, must_stop...);
  };
  // 1. From scratch.
  copy_dist(d, initial_dist, num_vertices);
  int iterations = fixpoint(relax);
  atomicAdd(&r->calls, calls);
  // 2. Stop after one iteration, forget the touched events, and start again.
  d = dist + num_vertices;
  copy_dist(d, initial_dist, num_vertices);
  worklist.reset(); // No barrier needed before: `copy_dist` ends with a barrier.
  __syncthreads();
  int stop_iterations = fixpoint(relax, []{ return true; });
  worklist.clear();
  __syncthreads();
  worklist.refine();
  __syncthreads();
  int size_after_clear = worklist.size();
  copy_dist(d, initial_dist, num_vertices);
  worklist.reset();
  __syncthreads();
  int iterations_after_reset = fixpoint(relax);
  // 3. Touch all the vertices: all the functions are scheduled once.
  worklist.clear();
  __syncthreads();
  for(int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
    worklist.touch(v);
    worklist.touch((v + 1) % num_vertices); // Each event is touched twice.
  }
  __syncthreads();
  worklist.refine();
  __syncthreads();
  if(threadIdx.x == 0) {
    long long sum = 0;
    for(int k = 0; k < worklist.size(); ++k) {
      sum += worklist[k];
    }
    long long m = graph->num_functions();
    r->touched_size = worklist.size();
    r->touched_sum_ok = sum == m * (m - 1) / 2;
    r->touched_sorted = is_sorted(worklist);
  }
  __syncthreads();
  // 4. Add a second source to the first fixpoint, and only propagate this change.
  d = dist + 2 * num_vertices;
  copy_dist(d, dist, num_vertices);
  worklist.clear();
  __syncthreads();
  if(threadIdx.x == 0) {
    d[new_source] = 0;
    worklist.touch(new_source);
  }
  __syncthreads();
  worklist.refine();
  __syncthreads();
  int incremental_size = worklist.size();
  calls = 0;
  int iterations_incremental = fixpoint(relax);
  atomicAdd(&r->calls_incremental, calls);
  if(threadIdx.x == 0) {
    r->iterations = iterations;
    r->stop_iterations = stop_iterations;
    r->size_after_clear = size_after_clear;
    r->iterations_after_reset = iterations_after_reset;
    r->incremental_size = incremental_size;
    r->iterations_incremental = iterations_incremental;
  }
  __syncthreads(); // All the threads are done with `worklist` before it is destroyed.
  if(threadIdx.x == 0) {
    worklist.~Worklist();
  }
}

/** The expected distances, computed on the host from `dist`. */
std::vector<int> shortest_paths(const Edge* edges, int n, std::vector<int> dist) {
  GaussSeidelIteration{}.fixpoint(n, [&](int i) {
    int candidate = dist[edges[i].from] + edges[i].weight;
    if(candidate < dist[edges[i].to]) {
      dist[edges[i].to] = candidate;
      return true;
    }
    return false;
  });
  return dist;
}

Edge* random_edges(int n, int num_vertices) {
  Edge* edges = managed_array<Edge>(n);
  std::mt19937 gen{42};
  std::uniform_int_distribution<int> vertex{0, num_vertices - 1};
  std::uniform_int_distribution<int> weight{1, 100};
  for(int i = 0; i < n; ++i) {
    edges[i] = Edge{vertex(gen), vertex(gen), weight(gen)};
  }
  return edges;
}

/** Map each vertex to the functions relaxing an edge starting from it. */
template <class Group>
auto make_graph(const Edge* edges, int n, int num_vertices) {
  constexpr int chunk = chunk_size<Group>;
  return bt::make_unique<Graph, bt::managed_allocator>(
    Graph((n + chunk - 1) / chunk, num_vertices, [&](int c, auto visit) {
      for(int i = chunk * c; i < std::min(n, chunk * (c + 1)); ++i) { visit(edges[i].from); }
    }));
}

template <class Group, class Kind>
void test_worklist(int n, int num_vertices) {
  Edge* edges = random_edges(n, num_vertices);
  int* initial_dist = managed_array<int>(num_vertices);
  int* dist = managed_array<int>(3 * num_vertices);
  WorklistResult* r = managed_array<WorklistResult>(1);
  std::fill(initial_dist, initial_dist + num_vertices, INF);
  initial_dist[0] = 0;
  const int new_source = num_vertices / 2;
  auto expected = shortest_paths(edges, n, std::vector<int>(initial_dist, initial_dist + num_vertices));
  auto expected_incremental = expected;
  expected_incremental[new_source] = 0;
  expected_incremental = shortest_paths(edges, n, expected_incremental);

  auto graph = make_graph<Group>(edges, n, num_vertices);
  worklist_kernel<Group, Kind><<<1, TPB>>>(graph.get(), edges, n, initial_dist, new_source, dist, r);
  CUDAEX(cudaDeviceSynchronize());
  printf("%s %s: %d iterations and %d calls (%d edges), incremental: %d iterations and %d calls\n",
    Kind::name, chunk_size<Group> == 1 ? "per thread" : "per warp", r->iterations, r->calls, n, r->iterations_incremental, r->calls_incremental);
  CHECK(std::equal(expected.begin(), expected.end(), dist));
  CHECK(std::equal(expected.begin(), expected.end(), dist + num_vertices));
  CHECK(std::equal(expected_incremental.begin(), expected_incremental.end(), dist + 2 * num_vertices));
  CHECK(r->iterations > 1);
  CHECK(r->iterations_after_reset > 1);
  CHECK(r->stop_iterations == 1);
  CHECK(r->size_after_clear == 0);
  CHECK(r->calls >= n);           // The first iteration relaxes all the edges.
  CHECK(r->touched_size == graph->num_functions());
  CHECK(r->touched_sum_ok == 1);
  CHECK(!Kind::sorted || r->touched_sorted == 1);
  // The incremental fixpoint starts with the functions depending on `new_source` only.
  CHECK(r->incremental_size == graph->end(new_source) - graph->begin(new_source));
  CUDAEX(cudaFree(r));
  CUDAEX(cudaFree(dist));
  CUDAEX(cudaFree(initial_dist));
  CUDAEX(cudaFree(edges));
}

/** VI. SparseWorklistGPU and DenseWorklistGPU over an ActiveSetGPU: same as V, but a function is retired when the source distances it read are the final ones.
 * The functions `0, 4, 8, ...` are never retired. */

struct RetireResult {
  int iterations, iterations_after_reset, calls_after_retire;
  int active_size;
  int reset_size, reset_ok;     // The schedule after `worklist.reset()`.
  int touched_size, touched_ok; // The schedule after touching all the vertices.
  int touched_sorted;
};

/** `dist` has two rows of `num_vertices` distances: from scratch, and after activating all the functions again. */
template <class Group, class Kind>
__global__ void retire_kernel(const Graph* graph, const Edge* edges, int n, const int* initial_dist, const int* final_dist, int* dist, RetireResult* r) {
  using ActiveSet = ActiveSetGPU<bt::global_allocator, TPB>;
  using Worklist = typename Kind::template worklist_type<StaticView<ActiveSet>>;
  static_assert(DynamicSchedule<Worklist>);
  bt::unique_ptr<bt::vector<int, bt::global_allocator>, bt::global_allocator> scratchpad_ptr;
  auto& scratchpad = bt::make_unique_block(scratchpad_ptr, ActiveSet::scratchpad_size());
  bt::unique_ptr<ActiveSet, bt::global_allocator> active_ptr;
  ActiveSet& active = bt::make_unique_block(active_ptr, graph->num_functions(), scratchpad);
  bt::unique_ptr<Worklist, bt::global_allocator> worklist_ptr;
  Worklist& worklist = bt::make_unique_block(worklist_ptr, *graph, static_view(active));
  int num_vertices = graph->num_events();
  int* d = dist;
  auto fixpoint = [&]() {
    return FixpointEngine<Group>{}.fixpoint(worklist, [&](int k) {
      if(!active.is_active(k)) {
        atomicAdd(&r->calls_after_retire, 1);
      }
      int i = k;
      if constexpr(chunk_size<Group> > 1) {
        i = chunk_size<Group> * k + bt::ThisWarp{}.rank();
      }
      bool changed = false;
      bool entailed = true; // The lanes without edge do not prevent the last chunk from being retired.
      if(i < n) {
        Edge e = edges[i];
        int from = atomicAdd(&d[e.from], 0);
        entailed = from == final_dist[e.from];
        changed = from + e.weight < atomicMin(&d[e.to], from + e.weight);
        if(changed) {
          worklist.touch(e.to);
        }
      }
      if constexpr(chunk_size<Group> > 1) {
        entailed = !bt::ThisWarp{}.any_sync(!entailed);
      }
      if(entailed && k % 4 != 0) {
        active.deactivate(k);
      }
      return changed;
    });
  };
  /** `ok` is 1 if the worklist only contains functions that are never retired. */
  auto check_schedule = [&](int& size, int& ok) {
    if(threadIdx.x == 0) {
      size = worklist.size();
      ok = 1;
      for(int k = 0; k < worklist.size(); ++k) {
        ok &= worklist[k] % 4 == 0;
      }
    }
    __syncthreads();
  };
  // 1. From scratch.
  copy_dist(d, initial_dist, num_vertices);
  int iterations = fixpoint();
  active.refine(); // No barrier needed before: the fixpoint ends with a barrier.
  __syncthreads();
  int active_size = active.size();
  // 2. The functions retired are not scheduled, neither by `reset` nor by `refine`.
  worklist.reset();
  __syncthreads();
  check_schedule(r->reset_size, r->reset_ok);
  worklist.clear();
  __syncthreads();
  for(int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
    worklist.touch(v);
  }
  __syncthreads();
  worklist.refine();
  __syncthreads();
  check_schedule(r->touched_size, r->touched_ok);
  if(threadIdx.x == 0) {
    r->touched_sorted = is_sorted(worklist);
  }
  __syncthreads();
  // 3. Backtrack: activate all the functions, and start again.
  active.reset();
  worklist.reset();
  d = dist + num_vertices;
  copy_dist(d, initial_dist, num_vertices); // It ends with a barrier.
  int iterations_after_reset = fixpoint();
  if(threadIdx.x == 0) {
    r->iterations = iterations;
    r->active_size = active_size;
    r->iterations_after_reset = iterations_after_reset;
  }
  __syncthreads(); // All the threads are done with `worklist` and `active` before they are destroyed.
}

template <class Group, class Kind>
void test_retire(int n, int num_vertices) {
  Edge* edges = random_edges(n, num_vertices);
  int* initial_dist = managed_array<int>(num_vertices);
  int* final_dist = managed_array<int>(num_vertices);
  int* dist = managed_array<int>(2 * num_vertices);
  RetireResult* r = managed_array<RetireResult>(1);
  std::fill(initial_dist, initial_dist + num_vertices, INF);
  initial_dist[0] = 0;
  auto expected = shortest_paths(edges, n, std::vector<int>(initial_dist, initial_dist + num_vertices));
  std::copy(expected.begin(), expected.end(), final_dist);

  auto graph = make_graph<Group>(edges, n, num_vertices);
  retire_kernel<Group, Kind><<<1, TPB>>>(graph.get(), edges, n, initial_dist, final_dist, dist, r);
  CUDAEX(cudaDeviceSynchronize());
  printf("%s over an active set %s: %d iterations, %d functions still active out of %d, %d calls after retirement\n",
    Kind::name, chunk_size<Group> == 1 ? "per thread" : "per warp", r->iterations, r->active_size, graph->num_functions(), r->calls_after_retire);
  CHECK(std::equal(expected.begin(), expected.end(), dist));
  CHECK(std::equal(expected.begin(), expected.end(), dist + num_vertices));
  CHECK(r->iterations > 1);
  CHECK(r->iterations_after_reset > 1);
  CHECK(r->calls_after_retire == 0);
  int never_retired = (graph->num_functions() + 3) / 4; // The multiples of 4.
  CHECK(r->active_size == never_retired);
  CHECK(r->reset_size == never_retired);
  CHECK(r->reset_ok == 1);
  CHECK(r->touched_size == never_retired); // Each function depends on at least one vertex.
  CHECK(r->touched_ok == 1);
  CHECK(!Kind::sorted || r->touched_sorted == 1);
  CUDAEX(cudaFree(r));
  CUDAEX(cudaFree(dist));
  CUDAEX(cudaFree(final_dist));
  CUDAEX(cudaFree(initial_dist));
  CUDAEX(cudaFree(edges));
}

template <class Kind>
void test_worklists() {
  test_worklist<bt::ThisBlock, Kind>(10007, 2000); // Not a multiple of TPB.
  test_worklist<bt::WarpsOfBlock, Kind>(10007, 2000);
  test_worklist<bt::ThisBlock, Kind>(300, 50); // More warps than rows of 256 flags.
  test_worklist<bt::WarpsOfBlock, Kind>(300, 50);
  test_retire<bt::ThisBlock, Kind>(10007, 2000);
  test_retire<bt::WarpsOfBlock, Kind>(10007, 2000);
}

int main() {
  test_minimum();
  test_stop();
  test_active_set();
  test_nested();
  test_worklists<Sparse>();
  test_worklists<Dense>();
  printf("%s (%d failure(s))\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
