# 07 · Performance profiling

[Learning path](../README.md) · [Timer](../examples/profile.cu) · [Copy kernels](../examples/copy.cuh)

Return to lesson 05. Both traversals passed the same correctness check. Predict which will finish first and write down an estimated ratio before measuring.

## Time GPU work with CUDA events

A kernel launch can return to the CPU before the GPU finishes. A CPU stopwatch around the launch alone may mostly measure submission time. Instead, `profile` puts two events in the same stream as the copies:

```text
reset → warm-up → wait → START → 20 copies → STOP → wait → CPU check
                         |------ timed region -----|
```

The warm-up touches managed pages before timing. Waiting for the stop event ensures both timestamps are ready. The elapsed stream time divided by 20 gives milliseconds per copy. Allocation, warm-up and CPU verification are outside the interval.

```sh
./build/profile
```

One run on a GeForce RTX 2050 with CUDA 13.5, using `side = 2048`:

| Traversal | Mean ms/copy | Effective GB/s |
| --- | ---: | ---: |
| Row | 0.375 | 89.44 |
| Column | 1.407 | 23.86 |

Here the column traversal took about **3.75×** as long. Your GPU, clock speeds and cache sizes can change that ratio. `PASS` means the output was correct, regardless of speed.

## Reproduce the calculation

Each copy reads and writes 4,194,304 integers. Counting both directions gives 33,554,432 useful bytes. Divide by seconds per copy and by a billion to get decimal GB/s. This is effective bandwidth; a hardware counter would be needed to measure actual DRAM traffic.

**Experiment:** Run five times and record the median time for each pattern. Repeat after changing `side` to 1024 and rebuilding. Then reverse `{false, true}` in the timing loop to check whether running first influences the result.

| Side | Row median (ms) | Column median (ms) | Column / row |
| --- | --- | --- | --- |
| 2048 | | | |
| 1024 | | | |

**Optional:** With NVIDIA Nsight Compute installed and performance counters accessible, inspect the memory workload for one launch of each pattern:

```sh
ncu --section MemoryWorkloadAnalysis ./build/coalescing
```

Compare global load sectors per request. Use the event program for timing because profiling can replay kernels.

**Checkpoint:** Would timing the full executable answer the same question?

<details>
<summary>Check your reasoning</summary>

No. Full runtime includes context startup, allocation, data initialization and validation. It is useful for end-to-end latency. Events isolate the stream interval you selected.

</details>

**Final challenge:** Apply the same measurement method to the two matrix kernels from lessons 03 and 04. Keep matrix shapes identical, warm up each implementation, and check results outside the timed region. Report your GPU, dimensions, tile width and median time. Did the reduction in global loads translate into a speedup?
