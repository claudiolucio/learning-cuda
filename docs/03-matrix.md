# 03 · Matrix multiplication

[Learning path](../README.md) · [Source: `direct`](../examples/matrix_mul.cu)

Imagine pricing two shopping baskets. Each row of A lists quantities of three products. Each column of B lists prices at one store. One output cell is the cost of one basket at one store.

```text
       A                B              C
    1  2  3           2  1          16  16
    0  1  2     ×     1  3     =     9   9
                      4  3
```

For the top-left cell, multiply across the first row and down the first column: `1×2 + 2×1 + 3×4 = 16`. Each thread can compute a different cell independently.

## From a coordinate to an address

The program uses generated inputs, with the same shapes as the example in its first test. Read `direct` first. For `A[m,k] × B[k,n]`, the output has `m` rows and `n` columns. In row-major storage each new row skips one full row of elements:

| Value | Flat index |
| --- | --- |
| A at row `r`, column `p` | `r * k + p` |
| B at row `p`, column `s` | `p * n + s` |
| C at row `r`, column `s` | `r * n + s` |

`threadIdx.x` moves along columns and `threadIdx.y` moves down rows. A block covers 16 × 16 cells. The grid rounds up each dimension independently.

From here on, [Buffer](../examples/buffer.cuh) uses `cudaMallocManaged` so the host and device can use the same pointer. Data can still move between processors. `finish_kernel()` waits before the CPU checks the result.

## Predict, then run

How many blocks cover the 37 × 41 output? Which block contains cell `(36, 40)` using zero-based coordinates?

```sh
./build/matrix_mul
```

Look for `direct 37x23 * 23x41 PASS`. The grid is three blocks wide and three high. Cell `(36, 40)` belongs to block `(x=2, y=2)`, thread `(x=8, y=4)`. The CPU checks every cell using small integer-valued floats, so these sums are exact.

**Experiment:** Add `run(1, 17, 33);` to `main`. Predict how many of the 768 launched threads write an answer. Rebuild and check both kernels.

**Checkpoint:** Why would testing only 32 × 32 square matrices hide a bug in the row stride of A?

<details>
<summary>Check your reasoning</summary>

For squares of the same size, `k` and `n` are equal. Using `n` instead of `k` accidentally gives the correct address. Rectangular inputs separate those dimensions.

</details>

[Next: Tiled matrix multiplication →](04-tiling.md)
