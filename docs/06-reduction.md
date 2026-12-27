# 06 · Parallel reduction

[Learning path](../README.md) · [Source](../examples/reduction.cu)

How can thousands of threads produce one sum without all writing to the same address? Give each block its own subtotal, then reduce the subtotals.

## Trace a block of eight

Each step adds the upper half of the active values into the lower half. Only the prefix shown below matters after each barrier.

```text
input      1  2  3  4  5  6  7  8
step 4     6  8 10 12
step 2    16 20
step 1    36
```

The kernel uses a power-of-two block width of 256. Missing inputs contribute zero, so even a block with a single valid value follows all eight steps. Thread 0 writes one subtotal per block.

The host swaps the input and output pointers after each launch. The next kernel in the same stream sees the previous pass's completed writes. Separate buffers keep a block from overwriting values that another block still needs.

## Predict, then run

65,536 inputs would fill exactly 256 blocks. How many passes are needed for one extra input?

```sh
./build/reduction
compute-sanitizer --tool racecheck ./build/reduction
```

Look for `65537 -> 257 -> 2 -> 1 sum=65519 PASS`. Each arrow is one launch. `std::accumulate` computes the reference before the GPU reuses the input storage.

**Experiment:** Change `width` to 128. Predict the new sequence, then rebuild. You should see `65537 -> 513 -> 5 -> 1` with the same sum.

**Checkpoint:** If you adapt the algorithm to find the maximum of a list of negative integers, what goes wrong with zero padding?

<details>
<summary>Check your reasoning</summary>

Zero wins even though it wasn't in the list. Pad with the smallest representable integer, replace addition with maximum, and compare against `std::max_element` on an all-negative input.

</details>

[Next: Performance profiling →](07-profiling.md)
