# Library reference

[中文](library.zh-CN.md) · [Numbers](#numbers) · [Vectors and matrices](#vectors-and-matrices) · [Arrays](#arrays) · [Images](#images) · [Drawing](#drawing) · [Frames and output](#frames-and-output) · [groups.vg](#groups) · [system.vg](#system) · [image.vg](#image) · [input.vg](#input)

This page lists the functions that are built into the language and the functions of the standard library `lib/`. The numeric functions and the graphics functions are available automatically. [groups.vg](../lib/groups.vg), [system.vg](../lib/system.vg), [image.vg](../lib/image.vg) and [input.vg](../lib/input.vg) must be imported. Paths are relative to the importing file. For example, if `demo.vg` is in the repository root or the unpacked `vg` folder, write this in `demo.vg`.

```cpp
import "lib/image.vg";
```

In the signatures, `F` stands for `float` or any floating-point vector, `V` for a floating-point vector and `T` for the type of an element or pixel. For vectors, the numeric functions work on each component, and you can mix one vector type with `float`. You can write an integer where a `float` is needed.

For a parameter such as `Image<float>& a`, pass `&a`. For [native functions](interop.md), `in` marks an array the function reads and `out` an array it fills. Pass just the array name in either case, as in `readFloats(path, a)`.

Unless stated otherwise, functions are available in both `cpu` and `gpu` code, subject to the [target limits](cli.md#targets). Both targets support floating-point vectors. Using `mat4` or `ivec2` in a `gpu` function requires `vulkan`.

If an argument has a value that does not meet a requirement stated with "must", the result is undefined and no error is reported at run time. An index out of bounds and a length mismatch are exceptions. They are always reported.

## Numbers

### sin, cos, tan

`F sin(F x)`, `F cos(F x)`, `F tan(F x)`. Trigonometric functions. Angles are in radians.

### asin, acos

`F asin(F x)`, `F acos(F x)`. Arcsine and arccosine. `x` must be between −1 and 1.

### atan

`F atan(F x)`. Arctangent.

`F atan(F y, F x)`. The angle of the point `(x, y)`, from −π to π. The two must not both be zero.

### exp, log, log2

`F exp(F x)`, `F log(F x)`, `F log2(F x)`. Exponential function, natural logarithm and base-2 logarithm. For the logarithms, `x > 0` must hold.

### pow

`F pow(F x, F y)`. `x` to the power of `y`. `x` must be greater than 0, or `x` must be 0 and `y` greater than 0. For an integer power, you can write out the multiplication instead.

### sqrt

`F sqrt(F x)`. Square root. `x` must not be less than 0.

### abs, sign

`F abs(F x)`, `int abs(int x)`, `F sign(F x)`. Absolute value. Sign, with the result −1, 0 or 1.

### floor, ceil, round, fract

`F floor(F x)`, `F ceil(F x)`, `F round(F x)`, `F fract(F x)`. Round down, round up, nearest integer (halves round up), fractional part `x - floor(x)`. The result of `fract` is always less than 1.

### mod

`F mod(F x, F y)`. `x - y*floor(x/y)`. The result has the same sign as `y`. `y` must not be 0. For integers, use `%`, whose result has the same sign as the dividend.

### min, max, clamp

`F min(F a, F b)`, `F max(F a, F b)`, `F clamp(F x, F low, F high)`. The smaller value, the larger value, and `x` limited to the range from `low` to `high`. For `clamp`, `low` must not be greater than `high`.

`int min(int a, int b)`, `int max(int a, int b)`, `int clamp(int x, int low, int high)`. The same operations on integers.

For a whole array, see [`min(a)` and `max(a)`](#sum-min-max-dot).

### mix

`F mix(F a, F b, F t)`. `a + (b - a)*t`. `t` can be outside the range from 0 to 1.

### step, smoothstep

`F step(F edge, F x)`. 0 if `x < edge`, otherwise 1.

`F smoothstep(F low, F high, F x)`. Rises smoothly from 0 to 1 between `low` and `high`. `low < high` must hold.

### radians

`F radians(F degrees)`. Converts degrees to radians.

### int, float

`int(x)`, `float(x)`. Convert the type. A conversion from floating point to integer truncates toward zero. A `bool` becomes 0 or 1. `int` converts to `float` automatically.

### dFdx, dFdy, fwidth

`F dFdx(F x)`, `F dFdy(F x)`, `F fwidth(F x)`. The difference from the neighboring fragment to the right, the difference from the neighboring fragment below, and the sum of the absolute values of both. Only for fragments. They are often used to draw lines of constant width.

## Vectors and matrices

### vec2, vec3, vec4

Constructed from components or shorter vectors, for example `vec4(p, 1)`. A single number is copied to all components. Components are written as `v.x`, `v.rgb`, `v.zyx`.

### mat4

Constructed from four `vec4` columns. `m.x` to `m.w` are the columns.

### mat3

`struct mat3 { vec3 x; vec3 y; vec3 z; }`. The three fields are the columns. Write it as `mat3{x, y, z}`.

### operator*

`vec3 operator*(mat3 m, vec3 v)`, `vec4 operator*(mat4 m, vec4 v)`. Write `m*v` to transform a vector.

`mat3 operator*(mat3 a, mat3 b)`, `mat4 operator*(mat4 a, mat4 b)`. The product `(a*b)*v` applies `b` first and then `a`.

### dot

`float dot(V a, V b)`. Dot product. For the dot product of two arrays, see [Arrays](#sum-min-max-dot).

`int dot(int a, int b)`, `float dot(float a, float b)`. For two numbers, `dot(a, b)` is `a*b`.

### length, distance, normalize

`float length(V v)`, `float distance(V a, V b)`, `V normalize(V v)`. Length, distance, and the unit vector in the same direction. For `normalize`, `v` must not be zero, and its length should be between about 1e-18 and 1e18, so that the square does not overflow or become zero. The length of an array is written as `a.length()`.

### cross

`vec3 cross(vec3 a, vec3 b)`. Cross product, right-handed.

### reflect, refract

`V reflect(V v, V n)`. The direction of `v` after reflection at a surface with the normal `n`.

`V refract(V v, V n, float eta)`. The direction after refraction. `eta` is the refractive index on the incident side divided by the refractive index on the other side. For total internal reflection, the result is the zero vector.

`n` should be a unit vector. For `refract`, `v` should also be a unit vector.

### transpose, inverse

`mat3 transpose(mat3 m)`, `mat4 transpose(mat4 m)`. Swap rows and columns.

`mat4 inverse(mat4 m)`. Returns the inverse. The matrix must be invertible.

### tangentFrame

`mat3 tangentFrame(vec3 normal)`. A rotation matrix whose third column is `normal`, for choosing directions around a surface. `normal` must be a unit vector.

### rotateY

`vec3 rotateY(vec3 p, float degrees)`. Rotates around the Y axis. The angle is in degrees.

## Arrays

Except for `length`, `reshape` and `flatten`, the functions in this section are called in a GPU entry point or in a `gpu` function that returns an array or a scalar. The result of `map`, `filter` and `scan` can be returned or assigned to an array.

`map` can take the result of `map` or `filter`, and so can `sum` and `scan`. `min`, `max`, `dot`, `scatterAdd` and `exclusive` can take the result of `map`. `filter` accepts only an array as its input, and the result of `scan` has to be stored in an array first.

### length

`int a.length()`, `int a.length(k)`. The total number of elements, and the length of dimension `k`, where `k` is a literal number. For arrays and images.

### map

`map(a, f, k...)`. Element `i` is `f(a[i], k...)`.

`map(a, b, f, k...)`. Element `i` is `f(a[i], b[i], k...)`. If the two arrays have different shapes, `E0202` is reported.

```cpp
gpu float weigh(float x, float w, float bias) { return w*x + bias; }
gpu float total(Array<float> x, Array<float> w) { return sum(map(x, w, weigh, 0.5)); }

cpu void main() {
    Array<float> x = {1, 2, 3};
    Array<float> w = {4, 5, 6};
    print(total(x, w));
}
```

```text
33.5
```

### filter

`filter(a, p, k...)`. Keeps the elements that satisfy `p(a[i], k...)`, in their original order. The GPU determines the length of the result, see [Live length](compute.md#live-length).

### scan

`scan(a)`. Prefix sum. Element `i` is the sum of elements 0 to `i`. For one-dimensional `int` or `float` arrays.

### exclusive

`void exclusive(a, &b)`. Prefix sum without the current element: `b[0]` is 0, and `b[i]` is the sum of elements 0 to `i-1` of `a`. Only for integers.

`b` needs at least `a.length()` elements. Additional elements do not change. If `a` is empty, `b` is not written. If `b` is too short, an error is reported: `E0202` if the length of `a` is known before the loop starts, and `E0201` if `a` is the result of a filter.

### sum, min, max, dot

`T sum(a)`, `T min(a)`, `T max(a)`, `T dot(a, b)`. The sum, the smallest element, the largest element and the sum of the products of corresponding elements. For `int` or `float` arrays with any number of dimensions. For an empty array, `sum` and `dot` are 0. `min` and `max` require a fixed positive length. They accept `map` results such as `min(map(a, abs))` but reject variable-length inputs from `filter`.

The implementation determines the order of a floating-point sum. The results of different devices can therefore differ in the last digits.

### scatterAdd

`void scatterAdd(keys, values, &bins)`. Performs `bins[keys[i]] += values[i]` for every `i` and combines repeated keys. All three are one-dimensional integer arrays. `values` can also be a single integer. If a key is out of bounds, `E0201` is reported.

```cpp
gpu void count(Array<int> keys, Array<int>& bins) { scatterAdd(keys, 1, &bins); }

cpu void main() {
    Array<int> keys = {2, 0, 2, 2};
    Array<int> bins(3);
    count(keys, &bins);
    print(bins[2]);
}
```

```text
3
```

### reshape, flatten

`reshape(a, h, w)`, `reshape(a, d, h, w)`, `flatten(p)`. Convert a one-dimensional array to two or three dimensions, and back. The order of the elements does not change. If the sizes do not match, `E0202` is reported. Only for CPU code.

The result shares the storage of the source. The conversion copies no elements and brings none back to the CPU. If the length of `a` is so far known only on the GPU, for example because `a` is the result of `filter` and the CPU has not read its length yet, `reshape` first reads that length, and the CPU waits for the GPU once.

After the conversion the two remain separate values. A write to one does not show in the other. In the following example `bump` changes every element of `p` in place. If `a` still held the original elements at that point, VG would first copy the whole array. The pattern below assigns the result back to the source instead. It copies nothing when `a` is a local variable or a writable parameter.

```vg
gpu void bump(Array<int,2>& p) {
    parallel for (int y, int x : range(p.length(0), p.length(1))) p[y,x] += 1;
}

cpu void main() {
    Array<int> a(6);
    Array<int,2> p = reshape(a, 2, 3);
    bump(&p);
    a = flatten(p);
    print(a[5]);
}
```

```text
1
```

## Images

### sample, tile

`T sample(a, vec2 uv)`, `T tile(a, vec2 uv)`. Interpolate between four neighboring pixels. `uv` runs from `(0,0)` at the top left to `(1,1)` at the bottom right, horizontal first and vertical second. Outside the image, `sample` uses the pixels at the edge, and `tile` repeats the image in all directions.

Add a third argument `float level` to select a level. Without it, a fragment selects the level from the difference between its `uv` and the `uv` of neighboring fragments, and other code uses level 0. Both functions can be used in loops, vertices and fragments.

If you sample inside a conditional branch of a fragment, specify the level. Otherwise the level is undefined. Of these two functions, only `sample` accepts a depth image. The result is the nearest pixel.

### cube

`T cube(m, vec3 direction)`. `m` is a square image with six layers, which are the faces +X, −X, +Y, −Y, +Z, −Z in this order. Returns the color seen from the center in the direction `direction`. You can add a third argument to select a level.

### mipmaps, level, levels

`a = mipmaps(a);` returns the image with all smaller levels. Each level has half the width and half the height of the previous one. `a.levels()` is the number of levels. `a.level(k)` is level `k`, which can be read and written like an image variable. Only for CPU code.

### clear

`void clear(a, value)`. Sets all pixels to `value`. For images and depth images. Only for CPU code.

### volume

`T volume(layers, vec3 p)`. Treats the layers of an `Images` as the slices of a volume and interpolates in three directions. All three coordinates run from 0 to 1, and the center of layer `k` is at `(k + 0.5)/n`. Reads only level 0. Only for GPU code.

### copy

`void copy(Depth z, Image<float>& a)`. Stores a depth image in an `Image<float, f32>` of the same size, for example in one layer `&shadows[k]` of a shadow map.

### linear

`F linear(F c)`. Converts a color that was chosen by its screen values (sRGB) to linear values. Each component must be between 0 and 1.

## Drawing

### mesh, load

`mesh(vertices)`, `mesh(vertices, indices)`. Creates a mesh from an `Array<V>` and an optional `Array<int>`. If an index is out of bounds, `E0201` is reported. Only for CPU code.

`Mesh<V> m = load("file.bin");` reads a global mesh from a file.

### rasterize

`rasterize(mesh, project, destination)`. The fragments that the mesh covers, for use in `parallel for (auto f : ...)`. `project` takes a vertex and returns a `vec4` in clip space.

### instances

`instances(mesh, items, project, payload, destination)`. Draws the mesh once for each element of the array `items`. `project(vertex, item)` returns the position. `payload(vertex, item)` returns the attribute values that are passed to the fragments. They can be a struct, or a single number or vector.

`instances(mesh, items, project, payload, view, destination)`. This form passes `view` to `project(vertex, item, view)`. The arguments to `payload` stay the same.

### coverage, instance

`coverage(positions, values, destination)`. The basis of `rasterize` and `instances`. `positions` and `values` come from the vertices of the same mesh. `positions` is a `map` that computes the positions. `values` provides the values that are passed to the fragments, and can be the vertices themselves or a `map`. In such a `map`, use `instance(items)` to get the element that belongs to the current instance.

### front, back

`front(mesh)`, `back(mesh)`. Draw only the front faces or only the back faces. Use them where a mesh argument is expected. The vertices of a front face are in counterclockwise order on the screen.

### target, smooth, depthOnly

`target(a, b, ..., z)`. The target of a draw: any number of images, optionally followed by a depth image. `in z` means that the depth is only compared. `smooth(a)` means that each pixel takes four samples. `depthOnly(z)` is the same as `target(z)`. For all forms, see [Drawing](graphics.md#drawing).

### emit, over, add, discard

`f.emit(value)` replaces the pixel, `f.over(vec4)` blends the color over it with premultiplied alpha, `f.add(vec3)` adds to it, and `discard` drops the fragment. `f.pixel` is the coordinate of the pixel center.

### ortho, perspective

`mat4 ortho(vec3 eye, vec3 target, vec2 halfSize, float near, float far)`. Orthographic projection. `halfSize` is half the width and half the height of the view.

`mat4 perspective(vec3 eye, vec3 target, float fovY, float aspect, float near, float far)`. Perspective projection. `fovY` is the full vertical angle of view in radians, and `aspect` is the width divided by the height.

Both include the view transform and use right-handed coordinates. The depth is 0 at `near` and 1 at `far`.

### cubeFace

`mat4 cubeFace(vec3 eye, int face, float near, float far)`. The matrix for the view from `eye` through face `face` of a cube. A point `p` that was drawn into `m[face]` is read with `cube(m, p - eye)`. Use `back(mesh)` when drawing, because the faces of a cube are mirrored left to right.

### shadowTest

`float shadowTest(Depth shadow, mat4 view, vec3 p, vec3 normal)`. The fraction of the light that reaches the position `p`, from 0 to 1, averaged over 5×5 pixels of the shadow map. `view` is the matrix that was used to draw the shadow map. Positions outside the shadow map return 1.

`float shadowTest(Images<float> shadows, int k, mat4 view, vec3 p, vec3 normal)`. The shadow map is layer `k`.

Both are only for GPU code.

## Frames and output

The functions in this section are only for CPU code.

### nextFrame

`bool nextFrame()`. Ends the previous frame and starts a new one. Returns false after the window is closed or the number of frames is reached.

### seconds, deltaTime

`float seconds()`, `float deltaTime()`. The seconds since the first frame, and the seconds since the previous frame. Both are 0 in the first frame. Without a window, each frame advances the time by a fixed 1/60 second.

### present

`void present(a)`. Shows an image, at most once per frame. Without a window, this image is the output.

### print

`void print(x)`. Prints an integer, a floating-point number, a `bool` or a string, followed by a newline. A `bool` is printed as 0 or 1. An integer is printed in full. A floating-point number is printed with 6 significant digits and without trailing zeros. Very large and very small numbers use scientific notation.

```vg
cpu void main() {
    print(0.1);
    print(1.0);
    print(1.0 / 3.0);
    print(1234567.0);
    print(0.000012345678);
    print(16777217);
}
```

```text
0.1
1
0.333333
1.23457e+06
1.23457e-05
16777217
```

<a id="groups"></a>
## groups.vg

Sums, counts and grouping by an integer key. Only for CPU code. `keys[i]` is the group of element `i` and lies from 0 to `groups - 1`. A key outside this range reports `E0201`. `groups` must be at least 1, otherwise `E0202` is reported. The inputs can be results of `filter`, also results without elements.

### countByKey

`Array<int> countByKey(Array<int> keys, int groups)`. Element `k` of the result is the number of elements with the key `k`.

### sumByKey

`Array<float> sumByKey(Array<int> keys, Array<float> values, int groups)`, `Array<int> sumByKey(Array<int> keys, Array<int> values, int groups)`. Element `k` of the result is the sum of the `values[i]` with `keys[i] == k`. A group without elements has the sum 0. `keys` and `values` must have the same length. Otherwise `float` values report `E0301` and `int` values report `E0202`.

```cpp
import "lib/groups.vg";

cpu void show() {
    Array<int> keys = {2, 0, 2, 1, 0};
    Array<float> values = {1.5, 2.5, 4.0, 8.0, 16.0};
    Array<float> sums = sumByKey(keys, values, 3);  // 18.5, 8, 5.5
    Array<int> counts = countByKey(keys, 3);        // 2, 1, 2
}
```

`float` values are added in blocks of `max(256, groups)` elements, and the sums of the blocks are added afterwards. The last digits of a sum can therefore differ from those of a sequential loop. One thread adds a block. With many thousand groups a GPU thread therefore runs a long loop, and the call takes much longer. The call reads the length of `keys`. If that length is so far known only on the GPU, the CPU waits for the GPU once.

`int` values are added with `scatterAdd`.

### Groups, groupByKey

`Groups groupByKey(Array<int> keys, int groups)`. Arranges the elements by group. The result has two `int` arrays. `order` lists the indices of the elements group after group, and the elements of one group keep their input order. `starts` has `groups + 1` elements. The elements of group `k` are `order[starts[k]]` to `order[starts[k + 1] - 1]`.

A `gpu void` function can take the result as a parameter and run one loop for each group.

```cpp
import "lib/groups.vg";

// The largest value of each group. The values must not be negative.
gpu void largest(Groups g, Array<float> values, Array<float>& result) {
    parallel for (int k : range(result.length())) {
        float best = 0.0;
        for (int j = g.starts[k]; j < g.starts[k + 1]; ++j) best = max(best, values[g.order[j]]);
        result[k] = best;
    }
}

cpu void show() {
    Array<int> keys = {2, 0, 2, 1, 0};
    Array<float> values = {1.5, 2.5, 4.0, 8.0, 16.0};
    Groups g = groupByKey(keys, 3);  // order 1, 4, 3, 0, 2 and starts 0, 2, 3, 5
    Array<float> result(3);
    largest(g, values, &result);     // 16, 8, 4
}
```

`groupByKey` sorts all elements once for each binary digit of `groups - 1`, for example 10 times for 1,000 groups. If the length of `keys` is so far known only on the GPU, the CPU waits for the GPU once.

<a id="system"></a>
## system.vg

Only for CPU code. If reading or writing fails, the program ends with `E0301`.

### argumentCount, argument

`int argumentCount()` returns the number of program arguments. `string argument(int i)` reads argument `i`, starting at zero. An out-of-range index reports `E0301`. The launcher removes the executable name, `--device` and `--storage` with their values, and `--headless`. A program using either function receives the remaining arguments, including `--frames` and `--size`, and sets its own frame limit and dimensions.

### parseInt, intString

`int parseInt(string text)`, `string intString(int value)`. Convert between integers and strings. `parseInt` accepts only decimal digits with an optional leading minus sign. Any other text is an error.

### startsWith

`int startsWith(string text, string prefix)`. Returns 1 if `text` starts with `prefix`. It compares only the beginning. To test whether two strings are the same, write `a == b` or `a != b`. See the [table of types](spec.md#s3).

### fail

`void fail(string message)`. Ends the program with an error.

### platform, hasWindow

`string platform()` returns `"windows"`, `"linux"` or `"macos"`. `int hasWindow()` returns 1 if there is a window.

### fileStem, joinPath, makeDirectory

`string fileStem(string path)` returns the file name without its extension. `string joinPath(string folder, string file)` joins paths. `void makeDirectory(string path)` creates a folder and its parent folders.

### readText, writeText, appendText

`string readText(string path)`, `void writeText(string path, string text)`, `void appendText(string path, string text)`. Read and write UTF-8 text files.

### loadFloats, floatCount, readFloats, writeFloats, appendFloats, replaceFloats

`Array<float> loadFloats(string path, int limit)`. Reads a whole file. If the file is empty or holds more than `limit` numbers, the program ends with an error.

`int floatCount(string path)` returns the number of values in the file.

`void readFloats(string path, out Array<float> a)` fills the array from the file. The file must hold exactly as many values as the array.

`void writeFloats(string path, in Array<float> a)` writes the array to the file. `void appendFloats(string path, in Array<float> a)` adds the values to the end of the file.

`void replaceFloats(string path, in Array<float> a)` writes the array to a new file in the same folder. After closing it successfully, the function atomically renames it to `path`. If the call fails, any previous file at `path` remains intact. The replacement affects only the directory entry at `path` (including a symbolic link itself), so other hard links still refer to the old file and the new file may have different permissions.

The files hold little-endian 32-bit floating-point numbers without a file header. NaN or infinity is an error both when reading and when writing.

<a id="image"></a>
## image.vg

Only for CPU code. `readImage` and `writePng` need Vulkan. The other functions work on both targets.

### readImage, writePng

`Image<vec4> readImage(string path)`, `void writePng(string path, Image<vec4> a)`. Read and write PNG files. The file stores sRGB colors and the image stores linear colors. The conversion between them is automatic. When writing, values outside the range from 0 to 1 are clamped.

### previewPath

`void previewPath(string path)` selects the PNG file for the last image presented by a standalone offscreen program. The launcher saves it on successful exit. An empty path restores the default `preview.png` in the working directory. If a program with `main` presents no image, the launcher leaves existing files untouched and reports the skipped export on standard error when an explicit path is set. Programs such as [Tidal Ruins](../examples/graphics/tide/README.md) implement `--preview` by calling this function.

### pngSize, readPng, storePng

`void pngSize(string path, out Array<int> shape)` fills a two-element array with the width and then the height.

`void readPng(string path, int w, int h, out Array<int> rgba)` reads four integers from 0 to 255 per pixel in red, green, blue, alpha order.

`void storePng(string path, int w, int h, in Array<int> rgba)` writes the same layout. It uses only the low 8 bits of each number, so limit the numbers to 0 to 255 first.

### writePgm

`void writePgm(string path, int w, int h, in Array<int> pixels)`. Writes a 16-bit grayscale image.

<a id="input"></a>
## input.vg

The input is read once in `nextFrame()` and does not change during a frame. Without a window, or if the window does not have focus, all keys and buttons are 0 and the pointer coordinates are −1.

### keyDown

`int keyDown(int code)`. Returns 1 if the key is down. A key that was pressed and released between two readings also counts as pressed once. `code` is a Windows virtual key code, and is the same on Linux and macOS. For example, the arrow keys left, up, right and down are 37 to 40, the space bar is 32, and a letter key has the ASCII code of its uppercase letter.

### mouseDown

`int mouseDown(int button)`. Mouse buttons. 1 is the left button and 2 is the right button.

### mouseX, mouseY

`int mouseX()`, `int mouseY()`. The position of the pointer in pixels of the most recently shown image, or −1 outside the image.

### windowWidth, windowHeight

`int windowWidth()` and `int windowHeight()` report the window’s content area in pixels at the start of the frame. Without a window they default to 1440 and 1080. When the launcher handles `--size WxH`, it sets the initial window size or replaces those offscreen defaults. When the program reads its own arguments, `--size` is ordinary input and has no automatic effect on these functions. Images keep the dimensions given at creation.
