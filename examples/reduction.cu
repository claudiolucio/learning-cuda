#include "buffer.cuh"
#include <iostream>
#include <numeric>
#include <utility>

constexpr int width = 256;
static_assert(width > 1 && (width & (width - 1)) == 0);

__global__ void block_sums(const int* input, int* output, int count) {
  __shared__ int partial[width];
  const int lane = threadIdx.x;
  const int i = blockIdx.x * width + lane;
  partial[lane] = i < count ? input[i] : 0;
  __syncthreads();

  for (int step = width / 2; step > 0; step /= 2) {
    if (lane < step) partial[lane] += partial[lane + step];
    __syncthreads();
  }
  if (lane == 0) output[blockIdx.x] = partial[0];
}

void run(int count) {
  Buffer<int> values(count), scratch((count + width - 1) / width);
  for (int i = 0; i < count; ++i) values.data[i] = i % 13 - 5;
  const int expected = std::accumulate(values.data, values.data + count, 0);
  int *input = values.data, *output = scratch.data;
  std::cout << count;
  while (count > 1) {
    const int blocks = (count + width - 1) / width;
    block_sums<<<blocks, width>>>(input, output, count);
    check_cuda(cudaGetLastError(), "launching block sums");
    std::swap(input, output);
    count = blocks;
    std::cout << " -> " << count;
  }
  check_cuda(cudaDeviceSynchronize(), "waiting for reduction");
  if (input[0] != expected) throw std::runtime_error("sum differs from CPU");
  std::cout << " sum=" << input[0] << " PASS\n";
}

int main() try {
  for (int size : {1, 256, 257, 65537}) run(size);
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
