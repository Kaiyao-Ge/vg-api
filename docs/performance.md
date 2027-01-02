# Performance and storage

[中文](performance.zh-CN.md)

To measure your own build, see [Performance comparison](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.md) for hand-written Vulkan and CUDA benchmarks. [Comparison with the original projects](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/README.md) covers numerical checks and timing for NVIDIA CUDA Samples, micrograd and GPT-2.

## What the compiler optimizes

- It fuses consecutive loops, `map` operations and reductions, which saves dispatches and intermediate arrays. See [Which steps are fused](#which-steps-are-fused).
- It leaves out bounds checks that it can prove unnecessary. If a loop calls a small function that only defines local variables and returns a value, the compiler puts the function into the loop, and proves its indices with the range and the conditions of the loop. The remaining checks of a loop can often be replaced by one comparison before the dispatch.
- It does not copy an array when the array is assigned or passed. When an array is modified while another variable still shares its contents, or while the loop still reads the old values, the array moves to new storage, and the old contents are copied first if they are needed. In all other cases the array is updated in place.
- It can [schedule two-dimensional loops on the CPU](#how-native-runs-two-dimensional-loops).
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
| `map`, `sum`, `min`, `max`, `dot` or `scan` takes the result of `map` directly, for example `sum(map(a, f))` | Yes |
| Consecutive loops or `map` operations in a function, where the later one uses the results of the earlier one item by item. They use one-dimensional global arrays of the same fixed length directly, and each iteration reads and writes only its own element. Each loop writes only one array, uses the loop variable only as an index, uses each local variable only once, and contains no `if` and no inner loop | Yes |
| Adjacent GPU calls in a CPU function, each with exactly one loop, where the loops meet the conditions of the row above | Yes |
| A `map` directly after a `filter`, where the input of the filter is a global array that is used directly, the function of the `map` uses only the element itself and global scalars, and no other code reads the elements of the filter result. Reading only its length does not prevent fusing | The `map` is fused into the last dispatch of the filter |
| Consecutive `map`, `sum`, `min`, `max`, `dot` or `scan` statements, where the later one uses the results of the earlier one item by item. They read one-dimensional arrays of the same length, which can include parameters passed by value, and write global arrays or local arrays of the function | Yes |
| Separate statements, if one of them is a loop that reads or writes a parameter, or if one of them writes a writable parameter | No, but the rules for loops over the same range can apply. The exception is a series of `map` operations on the same array, for example `q = map(p, f); q = map(q, g);` |
| `sum(map(filter(a, p), f))` | The `map` is fused only with the `sum`. The filter result is still an array |
| Several separate sums over the same array | No |

On Vulkan, filters and scans work in blocks. Longer inputs can require more levels of blocks and more dispatches. The parallel reduction path uses one dispatch for up to 128 items and two for larger inputs. The compiler can choose at run time when the size varies. A filter result has the capacity of the original input. A `map` before a scan or reduction can join its first dispatch. A `map` before a filter runs separately.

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

## How native runs two-dimensional loops

For some two-dimensional `parallel for` loops, the compiler can prove that each iteration writes a distinct output and reads the right version of every input. It checks any remaining assumptions about dimensions, indices and row strides before starting the loop. If the proof fails or a check fails, VG runs the original loop with its usual diagnostics.

On this path the compiler can compute four adjacent results together, keeping the additions for each result in their original order. For a grid update it can separate the interior from the edges. The runtime can divide consecutive rows among several threads or let the caller handle a small loop alone. On x86-64 and AArch64 with GCC or Clang, the runtime uses at most six threads including the caller, subject to the hardware concurrency reported by the system. The x64 MSVC build also supports this. Other builds run these rows on the caller.

Set the environment variable `VG_TRACE=1` before running with `--target native`. A `vg_rows` line on standard error reports one scheduled loop. A `vg_steps` line reports several updates that used the same row assignments and synchronized between steps. In both cases `threads` includes the caller. The original loop emits neither line.

For a timing comparison, unset `VG_TRACE` and run the same program twice in separate processes, first with `VG_THREADS=1` and then with `VG_THREADS` unset. The first run keeps the compiler's loop optimizations and uses only the calling thread for these loops. The runtime recognizes only `1` as a thread limit.

<a id="steady"></a>
## Reusing the last result

When the same call runs repeatedly with the same inputs, mark the destination [`steady`](spec.md#steady). Keep it outside the loop that needs the result. To return several values together, put them in a record. Save this example as `pick.vg`.

```vg
gpu bool above(int x, int k) { return x > k; }
gpu Array<int> pick(Array<int> a, int k) { return filter(a, above, k); }

cpu void main() {
    Array<int> data = {2, 8, 5};
    steady Array<int> high = pick(data, 4);
    high = pick(data, 4);
    print(high.length());
    data[0] = 7;
    high = pick(data, 4);
    print(high.length());
}
```

The program prints `2` and `3`. The initialization runs the filter. The second call can reuse the result. Changing `data[0]` makes the third call run again. Each destination remembers just one call, so a sequence of inputs A, B, A requires three computations.

Remove both assignments to `high` after its declaration and VG will issue `W0101` at compile time. Each execution of the local declaration initializes `high` from scratch, so there is no previous result to reuse. The program still runs.

```powershell
.\vg check pick.vg --plan
$env:VG_TRACE = '1'
.\vg run pick.vg --target native
Remove-Item Env:VG_TRACE
```

In this run the summary is `vg_steady name=high requests=3 hits=1 misses=2 first=1 inputs=1`. Both targets print a line per result to standard error when `VG_TRACE` or `VG_PROFILE` is set. `requests` counts the requests for reuse, `hits` the times the previous result was reused, and `misses` the times the function ran. Here `pick` ran twice. A hit skips the whole call, including its dispatches. The counters after `misses` give the reason for each run. See the table below.

| Counter | Why the call ran |
|---|---|
| `first` | No previous result is available |
| `producer` | A different function supplied the previous result |
| `inputs` | An argument, selected view or global dependency changed |
| `output` | The destination no longer holds the previous result |
| `mode` | The host floating-point mode changed or could not be checked |
| `rejected` | The compiler could not establish that reuse was safe. See `reason` and `count` |

If `hits` stays at 0, first check whether the compiler reported [`W0101`](errors.md#w0101-a-steady-variable-cannot-reuse-its-result). That warning means that, as the program is written, every call must run.

A possible GPU write can invalidate a version even if no invocation ends up writing. A scalar passed directly from one GPU call to another can also arrive in a fresh device buffer. VG compares its version without reading it back, so equal numbers can still cause a miss. Compare a run with the modifier removed to measure the cost of the checks and the work saved. The separate `array_reuses` counter measures reuse of storage.

## Writing faster programs

- Use `Array<T,2>` and `Array<T,3>` for multidimensional data. The compiler can prove such indices safe more easily than indices computed by hand as `y*w+x`.
- Use `sum`, `scan` and `scatterAdd` instead of reductions that you write yourself.
- Avoid reading GPU results back to the CPU in the middle of a loop. A read can make the CPU wait. See [Which operations wait for the GPU](compute.md#which-operations-wait-for-the-gpu).
- Aim for neighboring iterations to access neighboring data. On Vulkan a workgroup normally covers 128 iterations with the last dimension varying fastest. VG can swap the axes of a two-dimensional array loop to improve locality. Look for `swapped` in the [plan](cli.md#explain). Two-dimensional image loops use 16×8 tiles.
- Let each iteration write only its own element where possible, for example `a[i]` or `c[y,x]`. The compiler can prove that such writes do not conflict, and leaves out the check.

## Where arrays are stored

For Vulkan programs `--storage` selects where the runtime places arrays. With `auto`, the runtime uses the compiler's analysis and the available memory types. The choice does not change the program's results.

| Policy | Effect |
|---|---|
| `auto` | The standalone default. With device-only memory available, CPU-only arrays use `mapped`. GPU-only arrays and buffers marked for complete overwrite use `device`. Shared arrays use `mapped` below 64 KiB and `device` from 64 KiB up |
| `mapped` | The default for C++ modules. The CPU accesses all arrays directly |
| `device` | All arrays are in GPU memory |
| `mixed`, `mixed-reverse` | New arrays alternate between `mapped` and `device`. This is meant for tests. `mixed-reverse` starts with `device` |

`auto` uses mapped buffers when Vulkan reports no device-only memory. A unified-memory GPU can still offer both host-visible and device-only memory types. Explicit `device` uses staging buffers for transfers. The CPU still waits for GPU writes before it reads the result. Check `device_only_memory` and `mapped_arrays` in the statistics.

When the CPU reads the elements of an array in GPU memory one by one, the first read transfers only the bytes that it needs. A later read of a part that has not been read back yet transfers up to 64 KiB at once. For arrays of at most 64 MiB, once there have been so many of these transfers that reading back the whole array would have cost less, the runtime reads back the whole array at once. Consecutive writes by the CPU are combined into uploads of at most 64 KiB each.

With the `vulkan` target, an array gets its storage when a dispatch uses it for the first time, or when the CPU first writes one of its elements. A length above the limit of the device is still reported when the array is created.

The array pool can reuse storage for later allocations, including temporaries in the next iteration of a loop. Vulkan trims idle storage when acquiring a buffer, allowing up to 64 other idle blocks totaling 64 MiB. Native trims the pool when it grows, allowing up to 8 idle blocks totaling 4 MiB. These budgets do not limit live arrays or the peak size of the pool.

## Measuring

Standalone programs write runtime statistics to standard error on both targets. Redirecting standard output captures the program’s `print` output without those statistics. On Vulkan devices that support timestamps, set `VG_PROFILE=1` to include GPU timings. On native the same variable prints `program_us` and `peak_pool_bytes` to standard error. To disable profiling, unset the variable. Setting it to `0` still enables it.

```powershell
$env:VG_PROFILE = '1'
.\vg run examples/graphics/room/main.vg -- --headless --frames 300
```

| Statistic | Meaning |
|---|---|
| `gpu_us`, `gpu_p95_us` | Median and 95th percentile of the GPU time per frame, in microseconds |
| `frame_us`, `frame_p95_us` | Interval between the ends of two consecutive frames on the GPU, including waits |
| `program_us` | Elapsed time from program entry through the final wait and checks, excluding Vulkan setup and saving the automatic preview |
| `dispatches`, `draws`, `passes` | Number of dispatches, draws and render passes. An indirect dispatch can count even if the GPU set its work count to zero |
| `barriers`, `queue_submits` | Number of barriers and submissions |
| `host_reads`, `host_waits` | Number of array elements that the CPU read, and number of wait calls. The GPU may already be finished at the time of a wait call, so `host_waits` can be greater than the number of times the CPU actually stopped |
| `upload_bytes`, `download_bytes`, `copy_bytes` | Bytes uploaded, read back, and copied within GPU memory |
| `pool_bytes`, `peak_pool_bytes` | Current and peak bytes in the array pool, excluding images |
| `compute_pipelines` | Vulkan compute pipelines created. Several logical steps can share one |
| `array_allocations`, `array_reuses` | How often storage was newly allocated and reused |
| `image_allocations`, `image_bytes` | How often an image was created, and the GPU memory that images use |
| `control_*`, `diagnostic_*` | Transfers of lengths and dispatch parameters, and of error states |

The per-frame statistics exclude the first quarter of frames. Overlapping GPU intervals count only once. For n sorted samples, P95 uses the zero-based index `floor((n-1)*95/100)`. The warmup still counts toward `program_us` and the totals. For timing runs, turn off validation layers and close other programs that use the GPU.

## Comparison with hand-written programs

These [historical measurements](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/results.md) used an RTX 5070 on December 26, 2026 with validation layers off. They predate the current loop scheduler. To test the current compiler, [run the benchmarks](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.md). The ratio is the VG time divided by the hand-written time. A ratio below 1 means that VG takes less time. The hand-written versions were written for this project.

### Graphics programs

Four programs at 1280×720, compared with the hand-written [C++ Vulkan versions](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/hand/README.md):

| Program | GPU time | Frame interval | Frame interval, 95th percentile | Lines of code, VG / hand-written |
|---|---:|---:|---:|---:|
| `room` | 1.08 | 1.13 | 1.19 | 284 / 398 |
| `flow` | 0.99 | 1.03 | 1.04 | 141 / 306 |
| `deferred` | 1.09 | 1.14 | 1.25 | 205 / 431 |
| `sparks` | 1.02 | 1.02 | 1.05 | 189 / 269 |

The line counts do not include shared files, which are 44 lines for VG and 511 lines for the hand-written versions. In the GPU time column, `room`, `flow` and `deferred` are compared with the hand-written version that waits for the GPU in the same way (`--wait`), and `sparks` is compared with the default mode. The frame intervals are all compared with the default mode, which prepares one frame ahead.

In these runs, `room`, `flow` and `deferred` waited for the GPU to finish bounds checks before displaying each frame. The frame intervals include the time the GPU spent idle while the CPU recorded the next frame.

### Compute programs

Compared with the hand-written [CUDA versions](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/hand.cu). The times include submission and the wait at the end:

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

The measurements vary from run to run. The ranges and the method are in [Measured results](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/results.md).
