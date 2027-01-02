# Compute

[中文](compute.zh-CN.md)

Use `--target native` to run compute loops on the CPU. Both targets support `vec2`, `vec3` and `vec4` in `cpu` and `gpu` functions. On `native`, `mat4` and `ivec2` are limited to `cpu` functions. See the [target comparison](cli.md#targets) and the [language specification](spec.md).

## Functions and where they run

| Code | Meaning |
|---|---|
| `cpu` function | Runs on the CPU. It can call other `cpu` functions, GPU entry points, and `gpu` functions that only compute values |
| `gpu` function with a `parallel for` or a whole-array operation | A GPU entry point. It is usually declared `gpu void`, and can also return an array or the result of a reduction |
| `gpu` function that returns a value and contains no `parallel for` and no whole-array operation | An element function. A GPU loop calls it for each element, and the CPU can also call it directly |
| `extern cpu` function | Implemented in C or C++. See [Calling C and C++, and being called](interop.md) |

A call can require several dispatches. VG can also [fuse work across calls](performance.md#which-steps-are-fused) into one dispatch.

Functions with the same name can have different parameter types. A `gpu` function that involves only `float` also accepts vectors and is then applied to each component. A return type or parameter type written as `auto` is determined by the argument types of each call. `operator+`, `operator-`, `operator*` and `operator/` define operations for your own structs:

```cpp
struct Dual { float x; float d; };
gpu Dual operator*(Dual a, Dual b) { return {a.x*b.x, a.x*b.d + a.d*b.x}; }
gpu Dual operator+(Dual a, Dual b) { return {a.x + b.x, a.d + b.d}; }
gpu auto cube(auto x) { return x*x*x; }

cpu void main() {
    Dual y = cube(Dual{3, 1}) + Dual{1, 0};
    print(y.x);
    print(y.d);
}
```

```text
28
27
```

## Types

| Type | Description |
|---|---|
| `int`, `float` | 32-bit integers and single-precision floating-point numbers. `int` converts to `float` automatically. For the other direction write `int(x)` |
| `bool` | The result of conditions and comparisons. It can be a local variable or a return value, but not a parameter, a field, a global variable or an array element |
| `vec2`, `vec3`, `vec4`, `mat4` | Floating-point vectors and matrices. Components are selected with `v.x`, `v.rgb` and so on. `mat3` is a struct in the library |
| `struct` | A record whose fields are numeric values or matrices. A composite record can hold arrays and other records and can be passed to a GPU entry point |
| `Array<T>`, `Array<T,2>`, `Array<T,3>` | Arrays with one to three dimensions |
| `Image<T>`, `Images<T>`, `Depth`, `Mesh<V>` | Images, images with several layers, depth images and meshes. See [Graphics](graphics.md) |
| `string` | Strings, which are used only on the CPU |

`const int size = 16;` gives a constant a name. It is written outside functions. The constant can be used in other constants and in the lengths of global arrays.

The last digit of a floating-point result can depend on how the expression is written and on the device. VG lets a target combine a multiplication and the addition that follows it into one instruction. See [section 3.1 of the specification](spec.md#s3). Adding a product whose value is zero can therefore change the result. In the two lines below every `zero[i]` is 0. On some devices `a[i]` and `b[i]` differ in the last digit for part of the elements. When two results of one run must be identical bit for bit, compute both with the same expression. Results from different devices or targets may still differ in the last digit.

```vg
a[i] = x[i] + 0.1 * (1.0 - x[i]);
b[i] = x[i] + 0.1 * ((1.0 - x[i]) + 4.0 * zero[i]);
```

## Arrays

```cpp
Array<int> table = {1, 2, 3};  // A global array lives as long as the program runs
Array<float> field(1024);      // 1024 zeros

cpu void main() {
    int n = 100;
    Array<float,2> local(n, 2*n);  // In a CPU function, the length can be decided at run time
    Array<int> copy = table;       // An independent value
    copy[0] = 9;
    print(table[0]);
    print(local.length());
    print(local.length(1));
    print(field.length());
}
```

```text
1
20000
200
1024
```

- Arrays, images and meshes are assigned, passed and returned by value. The actual copy is postponed until one of them is modified, and is made only if it is needed.
- Array parameters are read-only by default. To modify an array, write the parameter as `Array<int>& a` and the argument as `&a`. One call can use the same array for both, as in `step(a, &a)`. The read-only parameter then keeps the contents from the time of the call.
- Write `a[y,x]` for two dimensions and `a[z,y,x]` for three. The last dimension is contiguous in memory. `reshape(a,h,w)` and `flatten(p)` convert the shape on the CPU.
- Indices that the compiler can prove safe need no check. A [run-time test](cli.md#explain) can establish safety for an entire loop. Remaining accesses are checked individually.

## Parallel loops

```cpp
parallel for (int i : range(n)) { ... }
parallel for (int y, int x : range(h, w)) { ... }
parallel for (int z, int y, int x : range(d, h, w)) { ... }
```

- The iterations run in no particular order. Each iteration reads the contents from the start of the loop and the results it has written itself. It does not see the results that other iterations write.
- The loop body can use `if`, `for`, `while` and local variables, and can call element functions. Local variables cannot be arrays.
- A `continue` directly in the parallel loop ends the current iteration. `break` can only leave a `for` or `while` inside the loop body. It cannot leave the parallel loop, and using it for that is reported as `E0101`.
- Two iterations that write the same element are reported as `E0203`, even if they write the same value. `bins[key[i]] += 1` also fails when a key occurs more than once. Use `scatterAdd` instead.

A GPU entry point can contain several loops, whole-array operations and local arrays. They take effect in source order:

```cpp
gpu void normalizeRows(Array<float,2>& a) {
    Array<float> total(a.length(0));
    parallel for (int y : range(a.length(0))) {
        float s = 0;
        for (int x = 0; x < a.length(1); ++x) s += a[y,x];
        total[y] = s;
    }
    parallel for (int y, int x : range(a.length(0), a.length(1))) a[y,x] /= total[y];
}

cpu void main() {
    Array<float,2> a(2, 3);
    a[0,0] = 1; a[0,1] = 3; a[1,2] = 5;
    normalizeRows(&a);
    print(a[0,1]);
    print(a[1,2]);
}
```

```text
0.75
1
```

For a larger example, open [layers.vg](../examples/compute/gpt/layers.vg) in [GPT-2](../examples/compute/gpt/README.md). Each iteration of `linear` computes one output channel at one position. The inner loop sums over input channels. The original weights store those inputs together. The transposed copy puts adjacent output channels together instead.

## Whole-array operations

Whole-array operations are written in GPU entry points. They can also be written in `gpu` functions that return a scalar or an array.

| Code | Result |
|---|---|
| `map(a, f, k...)` | Each element is `f(a[i], k...)` |
| `map(a, b, f, k...)` | Each element is `f(a[i], b[i], k...)`. Both arrays must have the same shape |
| `filter(a, p, k...)` | The elements for which `p(a[i], k...)` is true, in the same order |
| `scan(a)` | Prefix sums. Item `i` is the sum of items 0 to `i` |
| `sum(a)`, `min(a)`, `max(a)`, `dot(a, b)` | Sum, minimum, maximum, dot product |
| `scatterAdd(keys, values, &bins)` | Performs `bins[keys[i]] += values[i]` for each `i` and combines repeated keys. `values` can also be a single integer |
| `exclusive(a, &b)` | Integer prefix sums without the current item, written to the first `a.length()` items of `b` |

They can be nested, for example `sum(map(filter(a, p), f))`. When a reduction takes the result of a `map` directly, the `map` is fused into the first dispatch of the reduction and produces no intermediate array. The complete rules are in [Which steps are fused](performance.md#which-steps-are-fused).

`map` can take the result of `map` or `filter`, and so can `sum` and `scan`. `min`, `max`, `dot`, `scatterAdd` and `exclusive` can take the result of `map`. The input of `filter` must be an array, and the result of `scan` must first be stored in an array.

`scatterAdd` adds integers. To add `float` values by key, use `sumByKey` from [groups.vg](library.md#groups). It is called in `cpu` code and returns the sum of each group. The same file has `countByKey`, which counts the elements of each group, and `groupByKey`, which arranges the elements by group.

## Live length

The data decides how many items the result of `filter` has. A global array without a length in its declaration can hold such a result:

```cpp
Array<int> numbers(1000);
Array<int> chosen;

gpu bool divides(int x, int k) { return x % k == 0; }
gpu void choose(int k) { chosen = filter(numbers, divides, k); }
gpu void square(Array<int>& a) {
    parallel for (int i : range(a.length())) a[i] = a[i] * a[i];
}

cpu void main() {
    for (int i = 0; i < numbers.length(); ++i) numbers[i] = i;
    choose(300);
    square(&chosen);
    print(chosen.length());
    print(chosen[1]);
}
```

```text
4
90000
```

On Vulkan, `square` uses the length of `chosen` directly on the GPU to decide how much work there is. The CPU waits for the GPU only at `print`, where it needs this length.

The number of elements that an array can hold is its capacity. If the declaration gives a length, the capacity is this length. For a global array without a length, the capacity is the largest capacity among the inputs of all operations that are assigned to it, which is 1000 here. If the capacity is smaller than the input, `E0202` is reported before any element is written.

## Arrays in records

A CPU function can put related arrays into one record, and pass and return them together:

```cpp
struct Waves { Array<float,2> height; Array<float,2> speed; };

gpu void step(Waves& w) {
    parallel for (int y, int x : range(w.height.length(0), w.height.length(1)))
        w.speed[y,x] -= 0.1 * w.height[y,x];
    parallel for (int y, int x : range(w.height.length(0), w.height.length(1)))
        w.height[y,x] += w.speed[y,x];
}

cpu Waves waves(int size) {
    Array<float,2> flat(size, size);
    return Waves{flat, flat};
}

cpu void main() {
    Array<Waves> pools = {waves(16), waves(32)};
    pools[1].height[8,8] = 1;
    Array<Waves> saved = pools;
    step(&pools[1]);
    print(pools[1].height[8,8]);
    print(saved[1].height[8,8]);
}
```

```text
0.9
1
```

The pools have different sizes. CPU code selects the second pool and lends it to `step`, which still takes a single `Waves`. The snapshot keeps the original height. Use `pools[1]=waves(64);` to replace just that pool. For a run-time count, use `Array<Waves> pools(n,waves(16));`. The initializer runs once. Changing one pool leaves the others intact.

CPU code can also select the first few coordinates of a multidimensional array. Given `Array<float,3> layers(8,16,16);`, the value of `layers[2]` is a 16 × 16 matrix. A call to `clearSurface(&layers[2]);` changes just that matrix and leaves the other seven intact. Assigning it to a local variable saves an independent value. A selected part has a fixed shape and cannot be the destination of `filter`. See [array prefixes](spec.md#s5).

## Which operations wait for the GPU

When the CPU calls a GPU entry point, it usually only submits the work and does not wait until it is finished. The following operations may wait for the GPU:

- When a `map` or `scan` entry accepts both a variable-length destination and a fixed row, calls with a fixed row may read the active length from the GPU to check equality before writing.
- The CPU reads an array element that the GPU has written, or computes with, tests or prints a length or scalar that the GPU has computed.
- The CPU writes to an array that it can access directly while earlier submitted work still uses the array. This is often the case for arrays smaller than 64 KiB. See [Where arrays are stored](performance.md#where-arrays-are-stored).
- Reading an element of any array, `print`, `present`, `nextFrame()` and calls of `extern cpu` functions. If earlier computations have run-time checks that are not confirmed yet, these operations first wait for the computations to finish and make sure that there was no error.
- A call of a GPU entry point that needs a scalar computed by the GPU to allocate a temporary array or to determine the range of a multidimensional loop. The CPU does both of these.
- Too much work has been submitted and the queue is full, or too many unconfirmed checks or too much storage waiting for reuse have accumulated.
- The normal end of the program.

In other cases, an `int` or `float` that the GPU has computed stays on the GPU. It can be passed directly to the next GPU function, and the CPU does not have to wait.
