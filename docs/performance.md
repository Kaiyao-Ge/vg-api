# Performance and storage

[中文](performance.zh-CN.md)

## What the compiler optimizes

- It fuses consecutive loops, `map` operations and reductions, which saves dispatches and intermediate arrays. See [Which steps are fused](#which-steps-are-fused).
- It leaves out bounds checks that it can prove unnecessary. If a loop calls a small function that only defines local variables and returns a value, the compiler puts the function into the loop, and proves its indices with the range and the conditions of the loop. The remaining checks of a loop can often be replaced by one comparison before the dispatch.
- It does not copy an array when the array is assigned or passed. When an array is modified while another variable still shares its contents, or while the loop still reads the old values, the array moves to new storage, and the old contents are copied first if they are needed. In all other cases the array is updated in place.
- On the `vulkan` target, a loop that reads a matrix across its rows can read a copy with rows and columns exchanged. See [Matrices that are read across their rows](#matrices-that-are-read-across-their-rows).
- It uses indirect dispatches and indirect draws. Later GPU work can then directly use the lengths and scalars that the GPU has computed, and the CPU usually does not have to wait. For the exceptions, see [Which operations wait for the GPU](compute.md#which-operations-wait-for-the-gpu).
- It merges adjacent draws that have the same target, and arranges synchronization according to the actual reads and writes.

To inspect the compiler's decisions without building, use [`vg check FILE --plan`](cli.md#explain). The JSON plan can include alternatives for the same loop. To find out how many dispatches actually ran, read `dispatches` in the [program statistics](#measuring).

For a text summary when building or running, add `--dump-plan`.

```powershell
.\vg build examples/simulation/heat.vg --dump-plan
```

Each `kernel=` line gives the source location and the arrays read and written. `overwrite` means that the new version is filled directly, `preserve by copy` means that the old contents are copied first, and `dynamic overwrite` means that the choice is made at run time by comparing the lengths. `check writers` means that write conflicts are checked at run time. `no bounds checks if …` lists the conditions that are tested before the dispatch.

## Which steps are fused

Fused steps run in the same dispatch. The compiler looks at steps that follow each other in the same function body, in the same body of a CPU loop, or in the same branch, and fuses them in two ways. If a later step uses the results of an earlier one item by item, both become one calculation. After that, neighboring loops over the same range become one loop.

If the CPU reads or modifies an array between two GPU calls, for example with `print(a[0])` or `b = a`, the calls are not fused.

### Steps that use results item by item

An intermediate array that only the fused steps use takes no storage.

| Code | Fused |
|---|---|
| `map`, `sum`, `max`, `dot` or `scan` takes the result of `map` directly, for example `sum(map(a, f))` | Yes |
| Consecutive loops or `map` operations in a function, where the later one uses the results of the earlier one item by item. They use one-dimensional global arrays of the same fixed length directly, and each iteration reads and writes only its own element. Each loop writes only one array, uses the loop variable only as an index, uses each local variable only once, and contains no `if` and no inner loop | Yes |
| Adjacent GPU calls in a CPU function, each with exactly one loop, where the loops meet the conditions of the row above | Yes |
| A `map` directly after a `filter`, where the input of the filter is a global array that is used directly, the function of the `map` uses only the element itself and global scalars, and no other code reads the elements of the filter result. Reading only its length does not prevent fusing | The `map` is fused into the last dispatch of the filter |
| Consecutive `map`, `sum`, `max`, `dot` or `scan` statements, where the later one uses the results of the earlier one item by item. They read one-dimensional arrays of the same length, which can include parameters passed by value, and write global arrays or local arrays of the function | Yes |
| Separate statements, if one of them is a loop that reads or writes a parameter, or if one of them writes a writable parameter | No, but the rules for loops over the same range can apply. The exception is a series of `map` operations on the same array, for example `q = map(p, f); q = map(q, g);` |
| `sum(map(filter(a, p), f))` | The `map` is fused only with the `sum`. The filter result is still an array |
| Several separate sums over the same array | No |

Filters and scans work in blocks. The greater the length, the more levels of blocks and the more dispatches there are. A reduction needs one dispatch if the capacity of its input is at most 128 items, and two if it is larger. The capacity of a filter result is the length before the filter. A `map` in front of a scan or a reduction is fused into its first dispatch. A `map` in front of a filter is dispatched separately.

### Loops over the same range

```cpp
for (int t = 0; t < 100; ++t) {
    diffuse(now, &next);   // Computes next[y,x] from now[y,x] and its neighbors.
    heat(&next, x, y);     // Changes next[y,x].
    diffuse(next, &now);   // Reads the neighbors in next, so it needs a dispatch of its own.
}
```

The first two calls become one loop. Each iteration runs both bodies one after the other, so every round takes two dispatches instead of three. The conditions are:

- Each GPU call contains exactly one `parallel for` or `map`, or the loops follow each other in the same GPU function. They do not use images or arrays with a variable length. A `map` over a multidimensional array is fused with other `map` operations, but not with a multidimensional `parallel for`.
- The ranges are equal in every dimension. If they are array lengths that the compiler does not know, the program compares them before the dispatch, and runs the loops separately if they differ. Loops in the same GPU function are fused only if the compiler knows that their ranges are equal.
- The range of a later loop does not depend on data that an earlier loop writes. A range is computed when its loop starts, so `range(a[0])` reads `a[0]` after the earlier loops have written it.
- No iteration reads or writes an element that another iteration writes. After `b[i] = …`, a later loop can use `b[i]`, but not `b[i-1]`.
- At most one of the loops contains an index that has to be checked while it runs, including the indices in the functions that it calls. Otherwise the program could report a different error than without fusing. If the range is an `int` variable, as in `range(n)`, the indices are usually checked while the loop runs, because the GPU may have computed the variable. A range such as `range(b.length())` avoids this.
- At most one of the loops moves an array to new storage because it still reads the old values. Otherwise the old and the new contents of several arrays would take memory at the same time.
- One dispatch contains at most 16 loops and 12 arrays. With more large arrays in one loop, programs for the `native` target became slower in our measurements.

### Arrays that are not read afterwards

```cpp
for (int t = 0; t < 100; ++t) {
    spot(&warm, x+t, y);          // Writes warm[y,x].
    mix(now, warm, &next);        // Reads warm[y,x] and now[y,x], and writes next[y,x].
    diffuse(next, &now);
}
```

After the first two calls are fused, each iteration writes `warm[y,x]` and then reads it. The compiler keeps this value in a local variable and writes it to the array at the end of the iteration, only once even if it changes several times. If no code reads the contents of `warm` afterwards, this write is left out as well. `warm` then takes no memory, and `warm.length(0)` can still be used. If the only assignment is inside an `if`, the array is always written.

The same rule applies to loops that are not fused, with two more conditions. The compiler must know that the range of the loop equals the lengths of the array in every dimension, and the loop must also write another array that is still needed.

The compiler follows the calls to find later reads, including those in a branch, in the next round of a loop, and in other exported functions. If one of them could run, the array is written as usual. For example, with `print(warm[0,0])` after the loop, every round writes `warm`. The number of dispatches stays the same.

The earlier write can also be left out if a later loop fills the whole array before the read. The compiler must know that the range of this later loop equals the lengths of the array in every dimension, and that each iteration writes a whole element.

When a draw writes several images, the compiler can also omit the allocation, clear and writes of an extra local image that no caller reads. It still evaluates the fragment result, including checks in the unused field. If removing the image could hide a size mismatch, the compiler keeps it.

## Reusing a result across calls

In a program with `main` and no exports, the compiler looks for repeated calls to a `gpu` function that reads fixed-size global arrays and fills its outputs. It can take no arguments or scalar arguments (`int`, `float`, `bool`). Each argument must have the same expression structure at every call, even if unused. The compiler accepts literals and read-only global `int` values, optionally negated or cast. A global `int` can also be read directly. Any potential assignment rules it out. The native target excludes floating-point operations from reuse.

The CPU tracks each result separately. Saving a copy preserves reuse because a later write can detach the copy. A CPU element store invalidates affected results only when it executes. The compiler rules out reuse for arrays that may be rebound, borrowed for writing or passed to an external function, even as an `in` argument.

On Vulkan, a loop with one iteration can tell the GPU whether it actually wrote an input. If it wrote nothing, the GPU can set the work count to zero. For a known neighborhood, the first loop can recompute just the affected region. A stable `filter` reuses its elements and length together. When it runs again, it filters the whole input to preserve order. If the program calls the writer twice before requesting the result again, it recomputes the whole result.

On Vulkan a single eligible writer can supply the condition for one more step when two functions each have one batch with the same iteration range and the second reads only arrays produced by the first. If nothing was written, both can skip the work. If iteration `i` of the second function reads only `a[i]` from a single one-dimensional input, it can share the partial dispatch command. If it reads at an offset, a write triggers a full update downstream. An overwritten command or a gap in the write history also requires a full update.

Use `vg check FILE --plan --json` to inspect each batch's `resources` and optional `reuse` or `reuse_rejected` field. With `--dump-plan`, look for `reuse if unchanged`. The plan shows what can be skipped. To compare timings, rebuild with the environment variable `VG_REUSE=whole` to disable partial updates or `VG_REUSE=off` to disable reuse across calls. Leave it unset to allow both whole and partial updates.

For small arrays or writes at both ends of an array, the cost of tracking writes and issuing indirect dispatches can outweigh the work saved. On Vulkan the default (`auto`) favors whole updates for simple one-dimensional computations with one input, one output and a single batch of at most 32 workgroups. This experimental cutoff comes from measurements on one GPU. To try partial updates even at these sizes, rebuild with `VG_REUSE=region`. The compiler still has to prove the update safe.

## Matrices that are read across their rows

```cpp
parallel for (int n, int o : range(N,O)) {
    float s = 0;
    for (int i=0; i<I; ++i) s += x[n,i]*w[o,i];
    y[n,o] = s;
}
```

Each iteration follows one row of `w`, but the iterations that run next to each other read different rows. At the same moment, the GPU therefore reads elements that are `I` apart. In a copy with rows and columns exchanged, these elements are adjacent. The compiler generates a second version of such a loop that reads the copy, and the runtime chooses between the two before each dispatch. The program does not change, and neither do the results, the order of the additions or the error messages.

The compiler looks for reads of the form `w[base+o*step+i]` or `w[o,i]`, where `o` is the last of at least two loop variables of the `parallel for` and `i` counts up from 0 in an inner loop. A row of an array with three or more dimensions also has this form. The second version exists if all of these conditions are met:

- The elements are `float`, and the loop does not write the array.
- The CPU knows `base`, `step` and the number of columns before the dispatch, and the length of the array does not come from the GPU.
- Every iteration of the `parallel for` reads its complete row. This excludes loops with `break`, `continue` or `return`, reads that depend on a condition, and an inner loop that is itself inside another loop.
- The read is written in the loop itself, not in a function that the loop calls.
- All these reads in one loop use the same part of the same array. Other reads, for example of a bias that follows the weights in the same array, stay as they are.

By default, the runtime considers a copy only if the GPU has its own memory, the rectangle is in bounds, and `step` is at least 32. Since the last change to the array, the estimated number of elements read from that rectangle must reach both 2²² and 32 times the number of elements in the copy. Each eligible dispatch, including the one about to run, counts once as the number of parallel iterations times the row length, even when the loop reads the same row twice.

A separate dispatch makes the copy. Loops that read the same rectangle share it until the array changes. If that happens soon after the copy is made, the cost can outweigh the savings. One example on an RTX 5070 with two reads per version ran 9% slower. The thresholds come from measurements on this GPU and may work differently on other devices.

The runtime tracks up to 64 rectangles per array. When the table is full, a new rectangle can replace an entry that has no copy. The buffers held by all copies together are limited to 256 MiB, including unused capacity in reused buffers and any padding required by the device. The runtime reserves the original loop's array buffers first. If the copy cannot fit or would exceed the device's dispatch limit, the loop reads the original.

To see which loops have a second version, use [`vg check FILE --plan`](cli.md#explain) or `--dump-plan`. At the end of the program, `layout_copies` shows how many copies were made. To compare the times, set the environment variable `VG_LAYOUT=off`, and the program always reads the originals.

## How native runs two-dimensional loops

For some two-dimensional `parallel for` loops, the compiler can prove that each iteration writes a distinct output and reads the right version of every input. It checks any remaining assumptions about dimensions, indices and row strides before starting the loop. If the proof fails or a check fails, VG runs the original loop with its usual diagnostics.

On this path the compiler can compute four adjacent results together, keeping the additions for each result in their original order. For a grid update it can separate the interior from the edges. The runtime can divide consecutive rows among several threads or let the caller handle a small loop alone.

Set the environment variable `VG_TRACE=1` before running with `--target native`. A `vg_rows` line on standard error reports one scheduled loop. A `vg_steps` line reports several updates that used the same row assignments and synchronized between steps. In both cases `threads` includes the caller. The original loop emits neither line.

For a timing comparison, unset `VG_TRACE` and run the same program twice in separate processes, first with `VG_THREADS=1` and then with `VG_THREADS` unset. The first run keeps the compiler's loop optimizations and uses only the calling thread for these loops.

## Writing faster programs

- Use `Array<T,2>` and `Array<T,3>` for multidimensional data. The compiler can prove such indices safe more easily than indices computed by hand as `y*w+x`.
- Use `sum`, `scan` and `scatterAdd` instead of reductions that you write yourself.
- Avoid reading GPU results back to the CPU in the middle of a loop. The CPU has to wait each time. See [Which operations wait for the GPU](compute.md#which-operations-wait-for-the-gpu).
- A dispatch runs in groups of 128 iterations that are consecutive along the last dimension. A two-dimensional loop that uses images runs in groups of 16×8 pixels instead. It is faster if neighboring iterations access neighboring data.
- Let each iteration write only its own element where possible, for example `a[i]` or `c[y,x]`. The compiler can prove that such writes do not conflict, and leaves out the check.

## Where arrays are stored

A program does not say where its arrays are stored. By default, the runtime chooses the location based on the compiler's analysis of how each array is used. You can also choose it with `--storage`. The choice does not change the results of the program:

| Policy | Effect |
|---|---|
| `auto` | The default for standalone programs. Arrays that only the CPU uses are in memory that the CPU can access directly, and arrays that only the GPU uses are in GPU memory. Arrays that both use are directly accessible if they are smaller than 64 KiB, and are in GPU memory otherwise. When an array moves to new storage because it is modified, the new storage is always in GPU memory |
| `mapped` | The default for C++ modules. The CPU accesses all arrays directly |
| `device` | All arrays are in GPU memory |
| `mixed`, `mixed-reverse` | New arrays alternate between `mapped` and `device`. This is meant for tests. `mixed-reverse` starts with `device` |

`auto` uses mapped buffers when Vulkan reports no device-only memory. A unified-memory GPU can still offer both host-visible and device-only memory types. Explicit `device` uses staging buffers for transfers. The CPU still waits for GPU writes before it reads the result. Check `device_only_memory` and `mapped_arrays` in the statistics.

When the CPU reads the elements of an array in GPU memory one by one, the first read transfers only the bytes that it needs. A later read of a part that has not been read back yet transfers up to 64 KiB at once. For arrays of at most 64 MiB, once there have been so many of these transfers that reading back the whole array would have cost less, the runtime reads back the whole array at once. Consecutive writes by the CPU are combined into uploads of at most 64 KiB each.

With the `vulkan` target, an array gets its storage when a dispatch uses it for the first time, or when the CPU first writes one of its elements. A length above the limit of the device is still reported when the array is created.

Arrays that are no longer used return to an array pool, and later arrays reuse their storage. While a program runs, the pool keeps at most 64 free blocks and at most 64 MiB in total. Temporary arrays that are created in a loop are therefore usually not allocated again in every round. With the `native` target, the pool keeps at most 8 free blocks and at most 4 MiB in total.

## Measuring

A program prints statistics when it ends. With the environment variable `VG_PROFILE=1` it also prints times:

```powershell
$env:VG_PROFILE = '1'
.\vg run examples/graphics/room/main.vg -- --headless --frames 300 --device RTX
```

| Statistic | Meaning |
|---|---|
| `gpu_us`, `gpu_p95_us` | Median and 95th percentile of the GPU time per frame, in microseconds |
| `frame_us`, `frame_p95_us` | Interval between the ends of two consecutive frames on the GPU, including waits |
| `program_us` | Total time of the main program, without startup |
| `dispatches`, `draws`, `passes` | Number of dispatches, draws and render passes |
| `barriers`, `queue_submits` | Number of barriers and submissions |
| `host_reads`, `host_waits` | Number of array elements that the CPU read, and number of wait calls. The GPU may already be finished at the time of a wait call, so `host_waits` can be greater than the number of times the CPU actually stopped |
| `upload_bytes`, `download_bytes`, `copy_bytes` | Bytes uploaded, read back, and copied within GPU memory |
| `layout_copies`, `layout_reads`, `layout_elements` | How many [copies with rows and columns exchanged](#matrices-that-are-read-across-their-rows) were made, how many dispatches read one, and the number of elements copied. These copies are not part of `copy_bytes` |
| `peak_layout_bytes` | Peak bytes held by matrix copies. The array pool already includes these buffers |
| `pool_bytes`, `peak_pool_bytes` | Bytes used by arrays and their peak, including matrix copies and excluding images |
| `array_allocations`, `array_reuses` | How often storage was newly allocated and reused |
| `image_allocations`, `image_bytes` | How often an image was created, and the GPU memory that images use |
| `control_*`, `diagnostic_*` | Transfers of lengths and dispatch parameters, and of error states |

The first quarter of the frames is the warm-up and is not included in the times. When you measure, turn off the Vulkan validation layers and close other programs that use the GPU.

## Comparison with hand-written programs

[tests/bench](../tests/bench/README.md) contains the programs of this comparison, and you can run them again. The results below are from December 26, 2026 on an RTX 5070, with the validation layers off. The ratio is the VG time divided by the hand-written time. A ratio below 1 means that VG takes less time. The hand-written versions were written for this project.

### Graphics programs

Four programs at 1280×720, compared with the hand-written [C++ Vulkan versions](../tests/bench/hand/README.md):

| Program | GPU time | Frame interval | Frame interval, 95th percentile | Lines of code, VG / hand-written |
|---|---:|---:|---:|---:|
| `room` | 1.08 | 1.13 | 1.19 | 284 / 398 |
| `flow` | 0.99 | 1.03 | 1.04 | 141 / 306 |
| `deferred` | 1.09 | 1.14 | 1.25 | 205 / 431 |
| `sparks` | 1.02 | 1.02 | 1.05 | 189 / 269 |

The line counts do not include shared files, which are 44 lines for VG and 511 lines for the hand-written versions. In the GPU time column, `room`, `flow` and `deferred` are compared with the hand-written version that waits for the GPU in the same way (`--wait`), and `sparks` is compared with the default mode. The frame intervals are all compared with the default mode, which prepares one frame ahead.

In every frame, `room`, `flow` and `deferred` have indices that must be checked at run time. Before VG shows the picture, it waits until the GPU has finished and the checks have passed. The frame interval therefore contains a period in which the GPU is idle.

### Compute programs

Compared with the hand-written [CUDA versions](../tests/bench/hand.cu). The times include submission and the wait at the end:

| Computation | Ratio | Computation | Ratio |
|---|---:|---|---:|
| Two-dimensional matrix multiplication, 512² | 0.95 | n-body, 8192 bodies | 0.31 |
| Two-dimensional four-neighbor stencil, 2048² | 1.03 | Accumulation by key, 65,536 items | 0.65 |
| Update of 4 million elements | 1.01 | Scan, 1,048,576 items | 1.29 |
| Matrix multiplication with one-dimensional arrays | 2.13 | Sum and read back, 1,048,576 items | 2.7 to 3.1 |
| Four-neighbor stencil with one-dimensional arrays | 1.74 | | |

- The versions with one-dimensional arrays compute `y*w+x` by hand. The compiler cannot prove these indices safe and keeps the checks.
- The sum takes 65 to 70 microseconds in total. About 17.5 microseconds of this are GPU computation. The rest is overhead such as submission, synchronization and reading back.
- The hand-written CUDA code is called from Python, and the cost of the call is included. This cost has a larger effect on short tasks such as accumulation by key.
- The difference for n-body comes mainly from compiler options. The hand-written CUDA code uses the default options of NVRTC, with which division and square root are correctly rounded. With `-prec-div=false -prec-sqrt=false`, the ratio is 0.71.

The measurements vary from run to run. The ranges and the method are in [Measured results](../tests/bench/results.md).
