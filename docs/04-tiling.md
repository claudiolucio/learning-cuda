# 04 · Tiled matrix multiplication

[Learning path](../README.md) · [Source: `tiled`](../examples/matrix_mul.cu)

In lesson 03, all 16 threads computing one output row in a full block read the same row of A. Could they fetch that row together and reuse it?

## Follow one block

For each group of 16 positions along the inner dimension `k`:

1. Each thread loads one entry of A into `left` and one of B into `right`. Missing entries become zero.
2. The first barrier makes both tiles ready for the whole block.
3. Thread `(x,y)` multiplies row `y` of `left` by column `x` of `right`, accumulating into its private `sum`.
4. The second barrier keeps fast threads from overwriting tiles that other threads still need.

For a full tile, the direct loop requests `256 × 16 × 2 = 8192` input values. The tiled version loads `2 × 16 × 16 = 512` values from global memory into shared memory. These are source-level counts. Caches, synchronization and occupancy all affect actual runtime.

## Predict, then run

For `k = 23`, how many entries in each row of the second A tile come from the input, assuming a valid row?

```sh
./build/matrix_mul
compute-sanitizer --tool racecheck ./build/matrix_mul
```

Expect `tiled 37x23 * 23x41 PASS`. Seven positions come from columns 16 through 22. Nine are zero. Zero padding lets every thread execute the same loop.

**Experiment:** Change `tile` to 8. Before rebuilding, calculate the shared storage per block and the number of iterations for `k = 23`. Check that both implementations still agree. You should get 512 bytes for two float tiles and three iterations.

**Checkpoint:** Why can't we copy the early return from `direct` into `tiled`?

<details>
<summary>Check your reasoning</summary>

A thread outside the output columns can still load a value of A needed by a valid neighbor. Similarly, a thread outside the rows can load B. Keep the cooperative loads and barriers, then guard the final store.

</details>

[Next: Memory coalescing →](05-coalescing.md)
