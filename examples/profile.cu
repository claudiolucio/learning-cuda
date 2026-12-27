#include "copy.cuh"
#include <iostream>

int main() try {
  CopyLab lab;
  constexpr int repeats = 20;
  cudaEvent_t start, stop;
  check_cuda(cudaEventCreate(&start), "creating start event");
  check_cuda(cudaEventCreate(&stop), "creating stop event");
  for (bool column : {false, true}) {
    lab.reset();
    lab.launch(column);  // Warm up and bring managed pages to the GPU.
    finish_kernel();
    check_cuda(cudaEventRecord(start), "recording start");
    for (int i = 0; i < repeats; ++i) lab.launch(column);
    check_cuda(cudaGetLastError(), "launching copies");
    check_cuda(cudaEventRecord(stop), "recording stop");
    check_cuda(cudaEventSynchronize(stop), "waiting for copies");
    float total_ms;
    check_cuda(cudaEventElapsedTime(&total_ms, start, stop), "reading time");
    lab.verify();
    const double ms = total_ms / repeats;
    const double bytes = 2.0 * elements * sizeof(int);
    std::cout << (column ? "column" : "row") << " " << ms << " ms/copy, "
              << bytes / (ms * 1e6) << " effective GB/s PASS\n";
  }
  check_cuda(cudaEventDestroy(start), "destroying start event");
  check_cuda(cudaEventDestroy(stop), "destroying stop event");
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
