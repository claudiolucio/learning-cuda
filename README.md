# Learning CUDA

What changes when you add one more element to a vector of length 256?
With 256 threads per block, that single element doubles the number of blocks.
In this lab you'll predict which threads do useful work, then run the code
and check your prediction against a CPU implementation.

If you can follow a C++ loop and read a pointer, you're ready. No previous GPU programming required.

## Learning path

| Start here | Question | Code |
| --- | --- | --- |
| [01 · One thread per element](docs/01-vector-add.md) | How do thousands of threads find their own inputs? | [Vector addition](examples/vector_add.cu) |
| [02 · Working together](docs/02-shared-memory.md) | When can a thread safely read another thread's result? | [Tile reversal](examples/reverse_tiles.cu) |

Each lesson has a prediction, a runnable experiment and a checkpoint with a hidden answer. Both programs exit with an error if the GPU and CPU disagree.

## Build on Linux

You'll need an NVIDIA GPU, a compatible driver, the [CUDA Toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/), a host compiler supported by your toolkit, and CMake 3.24 or newer.

```sh
nvidia-smi
nvcc --version
cmake --version
```

`nvidia-smi` reports driver support. `nvcc` reports the toolkit you actually compile with. If only the first command works, check the toolkit installation and your `PATH`.

```sh
git clone https://github.com/claudiolucio/learning-cuda.git
cd learning-cuda
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build
ctest --test-dir build --output-on-failure
```

Expect two passing tests. `native` targets the GPU visible during configuration.
If you build on a different machine, replace `native` with the [target compute capability](https://developer.nvidia.com/cuda-gpus) without the decimal point (for example, `86` for 8.6).

Tested on a GeForce RTX 2050 with CUDA 13.5 and GCC 16.2.

**[Start lesson 01 →](docs/01-vector-add.md)**

## Further reading

- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) — execution model and memory hierarchy.
- [OLCF CUDA Training Series](https://github.com/olcf/cuda-training-series) — more exercises, including matrix multiplication and stencils.
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) — tools for investigating memory and synchronization bugs.
