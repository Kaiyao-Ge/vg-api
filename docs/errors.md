# Errors and troubleshooting

[中文](errors.zh-CN.md)

A VG error starts with a number and points to the source code. Errors that can be determined at compile time are reported at compile time. The others are reported at run time.

```text
VG E0201  GPU array index out of bounds (index 4, length 4)
  step.vg:3:27 in step()
            if (i>0) dst[i] = src[i+delta];
                              ^
  frame 2
  iteration 3
  called from app.vg:4:5 in run()
  called from app.vg:13:9 in main()
```

The parts are, in order, the number and the reason, the source location, the frame number, the iteration number and the locations of the calls on the CPU. Lines, columns and frame numbers start at 1. Iteration numbers, pixel coordinates and vertex numbers start at 0.

## When errors are reported

An error on the GPU is not always reported by the call that causes it, but it is always reported before the results become visible. That is before the CPU reads a result, prints, shows an image, enters the next frame, calls a native function, returns to C++ or ends the program. Output that was completed before the error is kept. Later output does not appear.

If several iterations fail at the same time, only one of the errors is reported. It is not guaranteed to be the error of the iteration with the lowest number.

## Error numbers

### E0101 Incorrect syntax, name or type

Look at the position that the caret points to. If an imported file gives `Expected cpu void main()` when checked on its own, [check the program that imports it](cli.md#check).

### E0102 The target does not support a feature that is used

Drawing and the use of `mat4` or `ivec2` in `gpu` functions require `--target vulkan`. Both targets support floating-point vectors in `cpu` and `gpu` functions. If the error occurs on Vulkan, check the specific operation. For example, [`srgb8` images](graphics.md#images) can be draw targets but a compute loop cannot write their pixels.

### E0103 A read-only parameter is modified, or an object is lent twice

Write `T& x` for the parameter and `&x` for the argument. One call cannot use `&` to lend the same object twice, for example `f(&a, &a)`.

### E0201 Index out of bounds

Check the range first:

```cpp
float left = x > 0 ? a[y, x-1] : 0;
```

Conditional expressions and `if` execute only the selected branch. `&&` and `||` skip the right side if the left side already determines the result. All of them can therefore protect an index. The compiler can usually prove that such an access is safe and omits the check.

### E0202 Length, shape or capacity does not match

Check whether the two inputs have the same length and whether the destination is large enough. VG does not truncate to the shorter one:

```cpp
gpu float combine(Array<float> a, Array<float> b) { return dot(a, b); }  // E0202 if the lengths differ
```

If every iteration of a loop reads or writes `b[i]`, and the one-dimensional array `b` is shorter than the number of iterations, `E0202` is reported before the loop starts. If the GPU must first compute the length or the number of iterations, for example because it comes from the result of a filter, the access that is out of bounds reports `E0201`. On `native`, the result of a reduction such as `sum` is already computed before the loop starts, so using it as the number of iterations still reports `E0202`. The same two cases apply if `b` is too short in `exclusive(a, &b)`.

### E0203 Two iterations write the same element

```cpp
gpu void count(Array<int> keys, Array<int>& bins) {
    parallel for (int i : range(keys.length())) bins[keys[i]] += 1;  // E0203 if keys repeat
}
```

`+=` reads, adds and writes. Two iterations that write the same element conflict even if they write the same value or different fields. To add all contributions to each bin, use `scatterAdd`.

```cpp
gpu void count(Array<int> keys, Array<int>& bins) {
    scatterAdd(keys, 1, &bins);
}
```

To add `float` values to each bin, use `sumByKey` from [groups.vg](library.md#groups). In other cases, make sure that each element is written by only one iteration.

Writing the result of a filter back to its input in a GPU entry point, for example `a = filter(a, keep);`, also reports `E0203`. Write the result to another array.

### E0301 A native function reports a failure

Look at the reason in the message, for example that a file does not exist.

### E0302 A native call borrows the same array more than once and writes to it

Make a copy first and pass the copy.

## Warnings

### W0101 A `steady` variable cannot reuse its result

Compilation continues. Remove `steady` if every call must run. To reuse a result across loop iterations, declare the variable outside the loop and assign the function result directly to it inside the loop. See [the conditions for reuse](spec.md#steady). To see why VG computed a result again while the program ran, see [Reusing the last result](performance.md#steady).

## Other problems

| Symptom | What to do |
|---|---|
| The folder belongs to another program and the build is refused | See [Output folder](cli.md#output) |
| The image is completely black or white | Check the alpha of the image. All four components of a new image are 0. Call `clear(a, vec4(0,0,0,1))` first |
| Triangles are missing | Remove `front(...)` to see whether the vertex order is reversed. Check whether the depth image is cleared to 1 in every frame |
| The result is correct but slow | Look at it with `--dump-plan` and `VG_PROFILE=1`, see [Performance and storage](performance.md) |
| The output is `VG compiler error` and the exit code is 3 | This is an error in the compiler itself. Please report it with the source file |
