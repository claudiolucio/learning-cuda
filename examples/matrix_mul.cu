#include "buffer.cuh"
#include <iostream>

constexpr int tile = 16;

// Lesson 03: A[m,k] times B[k,n] gives C[m,n].
__global__ void direct(const float* a, const float* b, float* c, int m, int k, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) return;

  float sum = 0;
  for (int p = 0; p < k; ++p)
    sum += a[row * k + p] * b[p * n + col];
  c[row * n + col] = sum;
}

// Lesson 04: a block cooperatively loads two tiles per iteration.
__global__ void tiled(const float* a, const float* b, float* c, int m, int k, int n) {
  __shared__ float left[tile][tile], right[tile][tile];
  const int x = threadIdx.x, y = threadIdx.y;
  const int row = blockIdx.y * tile + y;
  const int col = blockIdx.x * tile + x;
  float sum = 0;
  for (int base = 0; base < k; base += tile) {
    left[y][x] = row < m && base + x < k ? a[row * k + base + x] : 0;
    right[y][x] = col < n && base + y < k ? b[(base + y) * n + col] : 0;
    __syncthreads();
    for (int p = 0; p < tile; ++p)
      sum += left[y][p] * right[p][x];
    __syncthreads();
  }
  if (row < m && col < n) c[row * n + col] = sum;
}

void run(int m, int k, int n) {
  Buffer<float> a(m * k), b(k * n), c(m * n);
  for (int i = 0; i < m * k; ++i) a.data[i] = i % 11 - 5;
  for (int i = 0; i < k * n; ++i) b.data[i] = i % 7 - 3;
  const dim3 block(tile, tile);
  const dim3 grid((n + tile - 1) / tile, (m + tile - 1) / tile);

  for (bool reuse : {false, true}) {
    check_cuda(cudaMemset(c.data, 0xff, m * n * sizeof(float)), "resetting output to NaN");
    if (reuse) tiled<<<grid, block>>>(a.data, b.data, c.data, m, k, n);
    else direct<<<grid, block>>>(a.data, b.data, c.data, m, k, n);
    finish_kernel();
    for (int r = 0; r < m; ++r) {
      for (int s = 0; s < n; ++s) {
        float expected = 0;
        for (int p = 0; p < k; ++p)
          expected += a.data[r * k + p] * b.data[p * n + s];
        if (c.data[r * n + s] != expected)
          throw std::runtime_error("wrong matrix entry at " + std::to_string(r) + "," + std::to_string(s));
      }
    }
    std::cout << (reuse ? "tiled" : "direct") << " " << m << "x" << k << " * "
              << k << "x" << n << " PASS\n";
  }
}

int main() try {
  run(2, 3, 2);
  run(32, 32, 32);
  run(37, 23, 41);
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
