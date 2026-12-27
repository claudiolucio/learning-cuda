# 05 · Memory coalescing

[Learning path](../README.md) · [Kernel](../examples/copy.cuh) · [Runner](../examples/coalescing.cu)

Two kernels copy exactly the same integers to exactly the same destinations. Only the assignment of work to threads changes. Can the memory system tell?

## Look at neighboring threads

NVIDIA GPUs group threads into warps of 32. For a memory instruction, the hardware combines requests to nearby addresses into transactions. This is called **coalescing**. On recent GPUs, think in aligned 32-byte sectors.

For a 2048 × 2048 array in row-major order, the first four threads access:

| Thread ID | Row traversal | Column traversal |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 1 | 1 | 2048 |
| 2 | 2 | 4096 |
| 3 | 3 | 6144 |

The column formula swaps the coordinates of the **thread assignment**. Each thread still performs `output[index] = input[index]`. The data itself is never transposed.

## Predict, then run

How many sectors does the first warp touch for one load? Assume a 32-byte-aligned base and four-byte integers.

```sh
./build/coalescing
```

Both `row stride=1` and `column stride=2048` should pass. The first warp reads 128 consecutive bytes in four sectors by row. By column, neighboring addresses are 8192 bytes apart, touching 32 sectors. A passing value check alone can't tell you which kernel runs faster.

**Experiment:** Change `side` in `copy.cuh` to 1024. Rebuild and run again. Calculate the new byte stride. Save your prediction about performance for lesson 07, then restore 2048 for the baseline.

**Checkpoint:** Does touching eight times as many sectors guarantee eight times the runtime?

<details>
<summary>Check your reasoning</summary>

No. Later warps may reuse cached data. Address arithmetic, scheduling and other costs also contribute. Measure both kernels on the same GPU.

</details>

[Next: Parallel reduction →](06-reduction.md)
