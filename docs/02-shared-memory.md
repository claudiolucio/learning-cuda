# 02 · Working together

[Learning path](../README.md) · [Source](../examples/reverse_tiles.cu)

In vector addition, thread 0 could finish without waiting for thread 7. Now reverse each group of eight integers **in place**. Thread 0 needs the old value at position 7, and thread 7 needs the old value at position 0.

```text
input     0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 | 16 17 18
output    7 6 5 4 3 2 1 0 | 15 14 13 12 11 10 9 8 | 18 17 16
```

If thread 0 overwrites position 0 before thread 7 reads it, the original zero is lost. How can the threads preserve a snapshot?

## Read, meet, write

1. **Read.** Each block gets its own `__shared__ int tile[width]`. Each active thread copies one integer from global memory into its own slot.
2. **Meet.** `__syncthreads()` waits for the block and makes those writes visible to its threads. Every thread reaches this line, even if it had nothing to copy.
3. **Write.** Each active thread reads its mirror slot from the snapshot and writes to its own position in global memory.

The barrier coordinates one block. Reversing the entire array would require a different plan because the first and last elements belong to different blocks.

## Predict, then run

The last block starts at index 16. Only three values remain. Which shared slot should thread 0 read: `7` or `2`?

```sh
./build/reverse_tiles
compute-sanitizer --tool racecheck ./build/reverse_tiles
```

The last group should print `18 17 16 PASS`. Slot 7 was never filled. The expression `valid - 1 - lane` selects slot 2 for thread 0. `racecheck` checks shared memory accesses for hazards during this run.

## Experiment

Change `width` from 8 to 4. Sketch the new groups for the same 19 inputs. Then rebuild:

```sh
cmake --build build
./build/reverse_tiles
```

The first group becomes `3 2 1 0`. The last group stays `18 17 16` because both widths leave a remainder of three. Try `count = 20` to see a full last group with width 4.

**Checkpoint:** Why are there two `if (lane < valid)` checks instead of one around all three steps?

<details>
<summary>Check your reasoning</summary>

The last block contains threads with no data. They must skip both memory operations, but still participate in the block barrier. Putting the barrier inside a branch taken by only some threads violates its synchronization requirements.

</details>

**Independent challenge:** Replace reversal with a one-position left rotation inside each tile. For `[16, 17, 18]`, expect `[17, 18, 16]`. Update the CPU reference with `std::rotate` first, confirm the old kernel fails, then change the shared slot each thread reads. Test a tile containing just one value.

[Next: Matrix multiplication →](03-matrix.md)
