// Compare the schedules on single-source shortest paths: the function `i` relaxes the edge `i`.
// Each block computes the shortest paths from a different source.

#include <climits>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <random>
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

enum class Algorithm { AC1, WARP_AC1, WORKLIST, WARP_WORKLIST };
const char* names[] = {"AllOf", "AllOf, nested in warps", "Worklist", "Worklist, one warp per chunk"};

using Graph = DependencyGraph<bt::managed_allocator>;

/** `dist` and `calls` are written by the blocks, `repeat` is the number of fixpoints computed by each block. */
template <Algorithm A>
__global__ void solve(const Graph* graph, const Edge* edges, int n, int num_vertices, int repeat, int* all_dist, unsigned long long* calls) {
  using Worklist = WorklistGPU<Graph, bt::global_allocator>;
  __shared__ __align__(8) unsigned char worklist_mem[sizeof(Worklist)];
  Worklist& worklist = *reinterpret_cast<Worklist*>(worklist_mem);
  constexpr bool event_driven = A == Algorithm::WORKLIST || A == Algorithm::WARP_WORKLIST;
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
    for(int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
      dist[v] = v == blockIdx.x % num_vertices ? 0 : INF;
    }
    if constexpr(event_driven) {
      worklist.reset();
    }
    __syncthreads();
    auto relax_and_touch = [&](int i) {
      int v = relax(i);
      if(v != -1) { worklist.touch(v); }
      return v != -1;
    };
    if constexpr(A == Algorithm::WORKLIST) {
      BlockAsynchronousFixpointGPU{}.fixpoint(worklist, relax_and_touch);
    }
    else if constexpr(A == Algorithm::WARP_WORKLIST) {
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
bool run(const std::vector<Edge>& edges, int num_vertices, int num_blocks, int repeat, const std::vector<int>& expected, double& baseline_ms) {
  int n = static_cast<int>(edges.size());
  constexpr int chunk = A == Algorithm::WARP_WORKLIST ? 32 : 1; // The number of edges per function.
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
  // The first run migrates the graph to the device, it is not measured.
  for(int k = 0; k < 4; ++k) {
    *calls = 0;
    auto start = std::chrono::steady_clock::now();
    solve<A><<<num_blocks, TPB>>>(graph.get(), device_edges, n, num_vertices, repeat, dist, calls);
    CUDAEX(cudaDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if(k > 0) { best_ms = k == 1 ? ms : std::min(best_ms, ms); }
  }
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

bool benchmark(const char* name, const std::vector<Edge>& edges, int num_vertices, int num_blocks, int repeat) {
  int n = static_cast<int>(edges.size());
  printf("%s: %d vertices, %d edges, %d blocks\n", name, num_vertices, n, num_blocks);
  std::vector<int> expected(num_vertices, INF);
  expected[0] = 0;
  GaussSeidelIteration{}.fixpoint(n, [&](int i) {
    int candidate = expected[edges[i].from] + edges[i].weight;
    if(candidate < expected[edges[i].to]) {
      expected[edges[i].to] = candidate;
      return true;
    }
    return false;
  });
  double baseline_ms = 0;
  bool ok = run<Algorithm::AC1>(edges, num_vertices, num_blocks, repeat, expected, baseline_ms);
  ok &= run<Algorithm::WARP_AC1>(edges, num_vertices, num_blocks, repeat, expected, baseline_ms);
  ok &= run<Algorithm::WORKLIST>(edges, num_vertices, num_blocks, repeat, expected, baseline_ms);
  ok &= run<Algorithm::WARP_WORKLIST>(edges, num_vertices, num_blocks, repeat, expected, baseline_ms);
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
  bool ok = benchmark("random", random_graph(10000, 40000, gen), 10000, num_blocks, 20);
  auto grid = grid_graph(100, gen);
  ok &= benchmark("grid", grid, 10000, num_blocks, 4);
  std::shuffle(grid.begin(), grid.end(), gen);
  ok &= benchmark("grid, shuffled edges", grid, 10000, num_blocks, 4);
  return ok ? 0 : 1;
}
