#include "check_cuda.cuh"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

constexpr int width = 8;

__global__ void reverse_tiles(int* data, int count) {
  __shared__ int tile[width];
  const int start = blockIdx.x * width;
  const int lane = threadIdx.x;
  const int valid = min(width, count - start);

  if (lane < valid) tile[lane] = data[start + lane];
  // Every thread reaches the barrier, including those in a partial tile.
  __syncthreads();
  if (lane < valid) data[start + lane] = tile[valid - 1 - lane];
}

int main() {
  constexpr int count = 19;
  constexpr int blocks = (count + width - 1) / width;
  constexpr auto bytes = count * sizeof(int);
  std::vector<int> values(count);
  std::iota(values.begin(), values.end(), 0);
  auto expected = values;
  for (int i = 0; i < count; i += width) {
    std::reverse(expected.begin() + i, expected.begin() + std::min(i + width, count));
  }

  int* device = nullptr;
  try {
    check_cuda(cudaMalloc(&device, bytes), "allocating data");
    check_cuda(cudaMemcpy(device, values.data(), bytes, cudaMemcpyHostToDevice), "copying inputs");
    reverse_tiles<<<blocks, width>>>(device, count);
    check_cuda(cudaGetLastError(), "launching reverse_tiles");
    check_cuda(cudaDeviceSynchronize(), "waiting for reverse_tiles");
    check_cuda(cudaMemcpy(values.data(), device, bytes, cudaMemcpyDeviceToHost), "copying results");
    if (values != expected) throw std::runtime_error("tile reversal differs from CPU");
    for (int i = 0; i < count; ++i) {
      if (i && i % width == 0) std::cout << "| ";
      std::cout << values[i] << ' ';
    }
    std::cout << "PASS\n";
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    cudaFree(device);
    return EXIT_FAILURE;
  }
  cudaFree(device);
  return EXIT_SUCCESS;
}
