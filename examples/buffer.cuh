#pragma once

#include "check_cuda.cuh"
#include <cstddef>

// One allocation visible to both processors. Wait for the GPU before CPU reads.
template <typename T>
struct Buffer {
  T* data = nullptr;
  explicit Buffer(std::size_t count) {
    check_cuda(cudaMallocManaged(&data, count * sizeof(T)), "allocating managed memory");
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data); }
};

inline void finish_kernel() {
  check_cuda(cudaGetLastError(), "launching kernel");
  check_cuda(cudaDeviceSynchronize(), "executing kernel");
}
