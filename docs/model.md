# Programming model

[中文](model.zh-CN.md)

In VG you describe how values change. A `cpu` function controls the program. It can call a `gpu` function to update an array in parallel, then pass the result to another calculation or a draw. The compiler tracks what each step reads and writes. The runtime arranges storage, transfers and waits. The [target](support.md) determines where parallel loops run.

## When to use VG

VG fits problems where you can describe the work for one item. In a [fluid solver](../examples/simulation/fluid/README.md), each iteration updates the pressure in one cell. A [particle simulation](../examples/simulation/flow/main.vg) updates one particle per iteration, then draws from the same array.

If each item needs the new value of the previous item, use a sequential loop or look for a whole-array operation such as [a prefix sum](compute.md#whole-array-operations). VG manages GPU workgroups, barriers and command buffers. If you need direct control over them, you can keep that work in a [C++ host](interop.md) and call VG for other computations.

## A snapshot at the start of a loop

Save this as `shift.vg`. Each element except the first takes its left neighbor's value plus one.

```cpp
gpu void shift(Array<int>& a) {
    parallel for (int i : range(a.length()))
        if (i > 0) a[i] = a[i-1] + 1;
}

cpu void main() {
    Array<int> a = {10, 20, 30, 40};
    shift(&a);
    for (int i = 0; i < a.length(); ++i) print(a[i]);
}
```

```text
10
11
21
31
```

Run the first command on the CPU. The second uses Vulkan 1.3. On Linux and macOS use `./vg`.

```powershell
.\vg run shift.vg --target native
.\vg run shift.vg
```

The array changes from `[10, 20, 30, 40]` to `[10, 11, 21, 31]` on either target.

| Index | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| At loop entry | 10 | 20 | 30 | 40 |
| Calculation | Keep 10 | 10 + 1 | 20 + 1 | 30 + 1 |
| After the loop | 10 | 11 | 21 | 31 |

Iteration 2 reads `20` from `a[1]` even if iteration 1 has already written `11` there. Each iteration sees the values at loop entry plus its own writes. The next computation sees the combined updates. A sequential loop from left to right would propagate the new values and produce `[10, 11, 12, 13]`.

Two iterations writing the same array element cause [E0203](errors.md#e0203-two-iterations-write-the-same-element), even if they write the same value. To add several contributions to one element, use `scatterAdd`.

## How data flows through a frame

Follow one frame in section 9 of the [tutorial](tutorial.md). The CPU makes these calls in order.

| Call | Data read or written |
|---|---|
| `move(&dots, deltaTime())` | Each iteration writes the new position and velocity of one particle. The `&` allows the function to modify `dots`. |
| `draw(dots, &picture)` | The draw reads the updated positions. A `parallel for` over [fragments](graphics.md#instances) adds light to the image. |
| `present(picture)` | The completed image goes to the window or to the headless output. |

On Vulkan, `move` can return while the GPU is still working. VG orders the draw after the update without sending the particles back to the CPU.

Run the tutorial program for two frames. Then insert `print(dots[0].at.x);` after the call to `move` and run it again.

```powershell
.\vg run demo.vg -- --headless --frames 2
```

Look for `host_reads` in the summary. It goes from 0 to 2 because the CPU now reads one position per frame and [may have to wait](compute.md#which-operations-wait-for-the-gpu) for the update.

## Language guarantees and optimizations

| What your program can rely on | What the implementation can choose |
|---|---|
| After `Array<int> b = a;`, changing `a` leaves `b` unchanged. | Share storage until a write requires a separate copy. |
| Each iteration observes the [snapshot rules](spec.md#s6). | Keep two versions for neighbor reads, or update in place when each iteration only accesses its own element. |
| A later read sees the result of the earlier computation. | [Fuse loops](performance.md#which-steps-are-fused) and keep intermediate values local to each iteration when safe. |
| In `x = f(g())`, the argument `g()` and its checks run even when `x` is [`steady`](spec.md#steady). | [Reuse the last result](performance.md#steady) if `f` has no other effects and the inputs and destination still match. |

Run `.\vg check shift.vg --plan`. In the [dispatch plan](cli.md#explain), `versions` shows that the loop reads `a` and writes `vgNext_a`. The policy is `overwrite`. Iteration 0 can carry the old first element into the result, so there is no need to copy the entire array first. [Measure a Vulkan run](performance.md#measuring) to see the actual transfers and wait calls.
