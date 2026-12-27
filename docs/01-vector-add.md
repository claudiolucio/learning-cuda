# 01 · One thread per element

[Learning path](../README.md) · [Source](../examples/vector_add.cu)

On the CPU, one loop visits every pair of inputs:

```cpp
for (int i = 0; i < count; ++i)
  result[i] = a[i] + b[i];
```

Each iteration writes a different element. Nothing in iteration 17 depends on iteration 16. That's why we can give each iteration to a different GPU thread.

## Find your index

Open `add_vectors`. The `__global__` qualifier marks a kernel: a function that runs on the GPU. The CPU launches a grid of blocks with `<<<blocks, threads_per_block>>>`. Every thread runs the same function with its own coordinates.

```text
index = blockIdx.x * blockDim.x + threadIdx.x
        block number × width    + position inside block
```

Draw it with just four threads per block and six inputs:

```text
block           0             1
local thread    0  1  2  3    0  1  2  3
global index    0  1  2  3    4  5  6  7
action          +  +  +  +    +  +  -  -
```

Integer division would give `6 / 4 = 1` block and miss two inputs. Rounding up with `(count + width - 1) / width` gives two blocks. The guard `index < count` keeps the last two threads from touching memory outside the vectors.

## Predict, then run

The actual program uses 256 threads per block. For 255, 256 and 257 inputs, how many threads skip the addition?

```sh
./build/vector_add
```

Look for these lines:

```text
elements=255 blocks=1 spare_threads=1 PASS
elements=256 blocks=1 spare_threads=0 PASS
elements=257 blocks=2 spare_threads=255 PASS
```

Trace one value through `run`: `host_a[256]` starts at 256. `cudaMalloc` reserves GPU storage and `cudaMemcpy` transfers the inputs. Thread 0 of block 1 adds 2.5. After the launch, `cudaGetLastError` checks the launch and `cudaDeviceSynchronize` waits for execution. The CPU copies the output back and checks that element 256 is 258.5.

## Experiment

Change `threads_per_block` to 128. Predict the new block count for 257 inputs before rebuilding:

```sh
cmake --build build
./build/vector_add
compute-sanitizer --tool memcheck ./build/vector_add
```

You should see three blocks and 127 spare threads. The sums stay the same. The CPU checks the values; `memcheck` looks for illegal memory accesses. Restore the original width before continuing.

**Checkpoint:** If the kernel used only `threadIdx.x` as its index, which of the five cases would fail the CPU check?

<details>
<summary>Check your reasoning</summary>

257 and 1,048,576. Every block would write the first 256 positions, leaving the rest at zero. The small cases fit in one block, so they would hide the bug.

</details>

[Next: Working together →](02-shared-memory.md)
