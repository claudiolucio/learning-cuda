#pragma once

#include "buffer.cuh"

constexpr int side = 2048;
constexpr int elements = side * side;
constexpr int threads = 256;

template <bool by_column>
__global__ void copy_grid(const int* input, int* output) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= elements) return;
  const int index = by_column ? (id % side) * side + id / side : id;
  output[index] = input[index];
}

struct CopyLab {
  Buffer<int> input{elements}, output{elements};

  CopyLab() {
    for (int i = 0; i < elements; ++i) input.data[i] = i + 1;
  }

  void launch(bool by_column) {
    constexpr int blocks = (elements + threads - 1) / threads;
    if (by_column) copy_grid<true><<<blocks, threads>>>(input.data, output.data);
    else copy_grid<false><<<blocks, threads>>>(input.data, output.data);
  }

  void reset() {
    check_cuda(cudaMemset(output.data, 0, elements * sizeof(int)), "clearing output");
  }

  void verify() {
    for (int i = 0; i < elements; ++i)
      if (output.data[i] != i + 1)
        throw std::runtime_error("wrong copy at index " + std::to_string(i));
  }
};
