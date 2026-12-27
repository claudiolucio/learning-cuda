#include "check_cuda.cuh"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

__global__ void add_vectors(const float* a, const float* b, float* result, std::size_t count) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    result[index] = a[index] + b[index];
  }
}

int run(std::size_t count) {
  constexpr int threads_per_block = 256;
  const int blocks = static_cast<int>((count + threads_per_block - 1) / threads_per_block);

  std::vector<float> host_a(count);
  for (std::size_t i = 0; i < count; ++i) {
    host_a[i] = static_cast<float>(i);
  }
  std::vector<float> host_b(count, 2.5F);
  std::vector<float> host_result(count);
  float *device_a = nullptr, *device_b = nullptr, *device_result = nullptr;

  try {
    check_cuda(cudaMalloc(&device_a, count * sizeof(float)), "allocating a");
    check_cuda(cudaMalloc(&device_b, count * sizeof(float)), "allocating b");
    check_cuda(cudaMalloc(&device_result, count * sizeof(float)), "allocating result");
    check_cuda(cudaMemset(device_result, 0, count * sizeof(float)), "clearing result");
    check_cuda(cudaMemcpy(device_a, host_a.data(), count * sizeof(float), cudaMemcpyHostToDevice), "copying a");
    check_cuda(cudaMemcpy(device_b, host_b.data(), count * sizeof(float), cudaMemcpyHostToDevice), "copying b");

    add_vectors<<<blocks, threads_per_block>>>(device_a, device_b, device_result, count);
    check_cuda(cudaGetLastError(), "launching add_vectors");
    check_cuda(cudaDeviceSynchronize(), "waiting for add_vectors");
    check_cuda(cudaMemcpy(host_result.data(), device_result, count * sizeof(float), cudaMemcpyDeviceToHost), "copying result");

    for (std::size_t i = 0; i < count; ++i) {
      if (host_result[i] != host_a[i] + host_b[i]) {
        throw std::runtime_error("unexpected vector result at index " + std::to_string(i));
      }
    }
    std::cout << "elements=" << count << " blocks=" << blocks
              << " spare_threads=" << blocks * threads_per_block - count << " PASS\n";
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    cudaFree(device_a);
    cudaFree(device_b);
    cudaFree(device_result);
    return EXIT_FAILURE;
  }

  cudaFree(device_a);
  cudaFree(device_b);
  cudaFree(device_result);
  return EXIT_SUCCESS;
}

int main() {
  for (int count : {1, 255, 256, 257, 1 << 20}) {
    if (run(count) != EXIT_SUCCESS) return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
