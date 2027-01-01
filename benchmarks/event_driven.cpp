// Compare the schedules on single-source shortest paths: the function `i` relaxes the edge `i`.
// Each block computes the shortest paths from a different source.

#include <climits>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <random>
#include <type_traits>
#include <vector>
#include "battery/allocator.hpp"
#include "battery/unique_ptr.hpp"
#include "battery/vector.hpp"
#include "lala/fixpoint.hpp"

namespace bt = ::battery;
using namespace lala;

constexpr int TPB = 256;
constexpr int INF = INT_MAX / 2;

struct Edge { int from, to, weight; };

enum class Algorithm { AC1, WARP_AC1, WORKLIST, WARP_WORKLIST, NO_ATOMIC, WARP_NO_ATOMIC };
const char* names[] = {"AllOf", "AllOf, nested in warps", "WorklistGPU", "WorklistGPU, warps", "WorklistNoAtomicGPU", "WorklistNoAtomicGPU, warps"};

/** `true` if a function relaxes a chunk of 32 edges, one per lane of a warp. */
constexpr bool per_warp(Algorithm a) { return a == Algorithm::WARP_WORKLIST || a == Algorithm::WARP_NO_ATOMIC; }
constexpr bool per_thread(Algorithm a) { return a == Algorithm::WORKLIST || a == Algorithm::NO_ATOMIC; }

using Graph = DependencyGraph<bt::managed_allocator>;

template <Algorithm A>
using WorklistOf = std::conditional_t<A == Algorithm::NO_ATOMIC || A == Algorithm::WARP_NO_ATOMIC,
  WorklistNoAtomicGPU<Graph, bt::global_allocator, TPB>,
  WorklistGPU<Graph, bt::global_allocator>>;

/** The vertex improved by the block `block` before its incremental fixpoint number `r`. */
CUDA int improved_vertex(unsigned int block, unsigned int r, int num_vertices) {
  return static_cast<int>((block * 7919u + r * 104729u + 1u) % num_vertices);
}

/** `dist` and `calls` are written by the blocks, `repeat` is the number of fixpoints computed by each block.
 * If `incremental` is `true`, `dist` must be a fixpoint, and each fixpoint only propagates the improvement of one vertex. */
template <Algorithm A>
__global__ void solve(const Graph* graph, const Edge* edges, int n, int num_vertices, int repeat, bool incremental, int* all_dist, unsigned long long* calls) {
  using Worklist = WorklistOf<A>;
  __shared__ __align__(8) unsigned char worklist_mem[sizeof(Worklist)];
  Worklist& worklist = *reinterpret_cast<Worklist*>(worklist_mem);
  constexpr bool event_driven = per_thread(A) || per_warp(A);
  if constexpr(event_driven) {
    if(threadIdx.x == 0) {
      new(worklist_mem) Worklist(*graph);
    }
    __syncthreads();
  }
  int* dist = all_dist + static_cast<size_t>(blockIdx.x) * num_vertices;
  unsigned long long local_calls = 0;
  auto relax = [&](int i) {
    ++local_calls;
    Edge e = edges[i];
    int candidate = atomicAdd(&dist[e.from], 0) + e.weight;
    return candidate < atomicMin(&dist[e.to], candidate) ? e.to : -1;
  };
  for(int r = 0; r < repeat; ++r) {
    if(incremental) {
      if constexpr(event_driven) {
        worklist.clear();
        __syncthreads();
      }
      if(threadIdx.x == 0) {
        int v = improved_vertex(blockIdx.x, r, num_vertices);
        dist[v] -= dist[v] / 4;
        if constexpr(event_driven) {
          worklist.touch(v);
        }
      }
      __syncthreads();
      if constexpr(event_driven) {
        worklist.refine();
      }
    }
    else {
      for(int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
        dist[v] = v == blockIdx.x % num_vertices ? 0 : INF;
      }
      if constexpr(event_driven) {
        worklist.reset();
      }
    }
    __syncthreads();
    auto relax_and_touch = [&](int i) {
      int v = relax(i);
      if(v != -1) { worklist.touch(v); }
      return v != -1;
    };
    if constexpr(per_thread(A)) {
      BlockAsynchronousFixpointGPU{}.fixpoint(worklist, relax_and_touch);
    }
    else if constexpr(per_warp(A)) {
      FixpointEngine<bt::WarpsOfBlock>{}.fixpoint(worklist, [&](int c) {
        int i = 32 * c + bt::ThisWarp{}.rank();
        return i < n && relax_and_touch(i); // The last chunk might be incomplete.
      });
    }
    else if constexpr(A == Algorithm::AC1) {
      BlockAsynchronousFixpointGPU{}.fixpoint(n, [&](int i) { return relax(i) != -1; });
    }
    else {
      FixpointEngine<bt::WarpsOfBlock>{}.fixpoint((n + 31) / 32, [&](int c) {
        return WarpAsynchronousFixpointGPU{}.fixpoint(min(32, n - 32 * c), [&](int i) { return relax(32 * c + i) != -1; }) > 1;
      });
    }
  }
  atomicAdd(calls, local_calls);
  __syncthreads();
  if constexpr(event_driven) {
    if(threadIdx.x == 0) {
      worklist.~Worklist();
    }
  }
}

template <class T>
T* managed_array(size_t n) {
  T* ptr;
  CUDAEX(cudaMallocManaged(&ptr, n * sizeof(T)));
  return ptr;
}

/** \return `false` if a distance is wrong. */
template <Algorithm A>
bool run(const std::vector<Edge>& edges, int num_vertices, int num_blocks, int repeat, bool incremental, const std::vector<int>& expected, double& baseline_ms) {
  int n = static_cast<int>(edges.size());
  constexpr int chunk = per_warp(A) ? 32 : 1; // The number of edges per function.
  auto graph = bt::make_unique<Graph, bt::managed_allocator>(
    Graph((n + chunk - 1) / chunk, num_vertices, [&](int c, auto visit) {
      for(int i = chunk * c; i < std::min(n, chunk * (c + 1)); ++i) { visit(edges[i].from); }
    }));
  Edge* device_edges;
  int* dist;
  size_t dist_size = static_cast<size_t>(num_blocks) * num_vertices;
  CUDAEX(cudaMalloc(&device_edges, n * sizeof(Edge)));
  CUDAEX(cudaMemcpy(device_edges, edges.data(), n * sizeof(Edge), cudaMemcpyHostToDevice));
  CUDAEX(cudaMalloc(&dist, dist_size * sizeof(int)));
  auto* calls = managed_array<unsigned long long>(1);
  double best_ms = 0;
  double best_construction_ms = 0;
  auto time_ms = [&](int repeat) {
    auto start = std::chrono::steady_clock::now();
    solve<A><<<num_blocks, TPB>>>(graph.get(), device_edges, n, num_vertices, repeat, incremental, dist, calls);
    CUDAEX(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  // The first run migrates the graph to the device, it is not measured.
  for(int k = 0; k < 4; ++k) {
    // The worklist is constructed once by a single thread of the block: we subtract this time.
    double construction_ms = time_ms(0);
    if(incremental) { // Start from a fixpoint, not measured.
      solve<A><<<num_blocks, TPB>>>(graph.get(), device_edges, n, num_vertices, 1, false, dist, calls);
      CUDAEX(cudaDeviceSynchronize());
    }
    *calls = 0;
    double ms = time_ms(repeat);
    if(k > 0) {
      best_ms = k == 1 ? ms : std::min(best_ms, ms);
      best_construction_ms = k == 1 ? construction_ms : std::min(best_construction_ms, construction_ms);
    }
  }
  best_ms -= best_construction_ms;
  // All the blocks have different sources, we check the first one.
  std::vector<int> result(num_vertices);
  CUDAEX(cudaMemcpy(result.data(), dist, num_vertices * sizeof(int), cudaMemcpyDeviceToHost));
  bool ok = result == expected;
  if(A == Algorithm::AC1) { baseline_ms = best_ms; }
  double fixpoints = static_cast<double>(num_blocks) * repeat;
  printf("  %-28s %10.0f fixpoints/s %7.2fx %12.0f calls/fixpoint  %s\n", names[static_cast<int>(A)],
    fixpoints / best_ms * 1000, baseline_ms / best_ms, *calls / fixpoints, ok ? "ok" : "WRONG");
  CUDAEX(cudaFree(calls));
  CUDAEX(cudaFree(dist));
  CUDAEX(cudaFree(device_edges));
  return ok;
}

bool benchmark(const char* name, const std::vector<Edge>& edges, int num_vertices, int num_blocks, int repeat, bool incremental = false) {
  int n = static_cast<int>(edges.size());
  printf("%s%s: %d vertices, %d edges, %d blocks\n", name, incremental ? ", incremental" : "", num_vertices, n, num_blocks);
  std::vector<int> expected(num_vertices, INF);
  expected[0] = 0;
  auto relax = [&](int i) {
    int candidate = expected[edges[i].from] + edges[i].weight;
    if(candidate < expected[edges[i].to]) {
      expected[edges[i].to] = candidate;
      return true;
    }
    return false;
  };
  GaussSeidelIteration{}.fixpoint(n, relax);
  for(int r = 0; incremental && r < repeat; ++r) {
    int v = improved_vertex(0, r, num_vertices);
    expected[v] -= expected[v] / 4;
    GaussSeidelIteration{}.fixpoint(n, relax);
  }
  double baseline_ms = 0;
  bool ok = run<Algorithm::AC1>(edges, num_vertices, num_blocks, repeat, incremental, expected, baseline_ms);
  ok &= run<Algorithm::WARP_AC1>(edges, num_vertices, num_blocks, repeat, incremental, expected, baseline_ms);
  ok &= run<Algorithm::WORKLIST>(edges, num_vertices, num_blocks, repeat, incremental, expected, baseline_ms);
  ok &= run<Algorithm::WARP_WORKLIST>(edges, num_vertices, num_blocks, repeat, incremental, expected, baseline_ms);
  ok &= run<Algorithm::NO_ATOMIC>(edges, num_vertices, num_blocks, repeat, incremental, expected, baseline_ms);
  ok &= run<Algorithm::WARP_NO_ATOMIC>(edges, num_vertices, num_blocks, repeat, incremental, expected, baseline_ms);
  return ok;
}

std::vector<Edge> random_graph(int num_vertices, int num_edges, std::mt19937& gen) {
  std::uniform_int_distribution<int> vertex{0, num_vertices - 1}, weight{1, 100};
  std::vector<Edge> edges;
  for(int i = 0; i < num_edges; ++i) {
    edges.push_back({vertex(gen), vertex(gen), weight(gen)});
  }
  return edges;
}

/** A square grid: the changes propagate slowly, and each vertex has four neighbors. */
std::vector<Edge> grid_graph(int side, std::mt19937& gen) {
  std::uniform_int_distribution<int> weight{1, 100};
  std::vector<Edge> edges;
  for(int x = 0; x < side; ++x) {
    for(int y = 0; y < side; ++y) {
      int v = x * side + y;
      if(x + 1 < side) { edges.push_back({v, v + side, weight(gen)}); edges.push_back({v + side, v, weight(gen)}); }
      if(y + 1 < side) { edges.push_back({v, v + 1, weight(gen)}); edges.push_back({v + 1, v, weight(gen)}); }
    }
  }
  return edges;
}

int main() {
  cudaDeviceProp prop;
  CUDAEX(cudaGetDeviceProperties(&prop, 0));
  CUDAEX(cudaDeviceSetLimit(cudaLimitMallocHeapSize, size_t{1} << 30));
  int num_blocks = 2 * prop.multiProcessorCount;
  printf("%s, %d threads per block\n", prop.name, TPB);
  std::mt19937 gen{42};
  auto random = random_graph(10000, 40000, gen);
  bool ok = benchmark("random", random, 10000, num_blocks, 10);
  ok &= benchmark("random", random, 10000, num_blocks, 20, true);
  auto grid = grid_graph(100, gen);
  ok &= benchmark("grid", grid, 10000, num_blocks, 3);
  ok &= benchmark("grid", grid, 10000, num_blocks, 20, true);
  std::shuffle(grid.begin(), grid.end(), gen);
  ok &= benchmark("grid, shuffled edges", grid, 10000, num_blocks, 2);
  ok &= benchmark("grid, shuffled edges", grid, 10000, num_blocks, 20, true);
  random = random_graph(50000, 200000, gen);
  ok &= benchmark("large random", random, 50000, num_blocks, 1);
  ok &= benchmark("large random", random, 50000, num_blocks, 4, true);
  return ok ? 0 : 1;
}
