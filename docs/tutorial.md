# Tutorial

[中文](tutorial.zh-CN.md)

Start with one array and end with a program that moves and draws 20,000 points. [Install VG](install.md), then save each complete example in turn as `demo.vg` in the unpacked `vg` folder or the repository root. Run the commands there. On Linux and macOS, use `./vg`.

For sections 1 through 6, you can run on the CPU alone.

```powershell
.\vg run demo.vg --target native
```

With Vulkan 1.3, you can run every example with the default target. The graphics examples starting in section 7 require it.

```powershell
.\vg run demo.vg
```

The output blocks show only what `print` writes. VG also prints a summary that depends on the target.

## 1. The first program

```cpp
gpu void twice(Array<float>& a) {
    parallel for (int i : range(a.length())) a[i] = a[i] * 2;
}

cpu void main() {
    Array<float> a(1024);
    a[0] = 42;
    twice(&a);
    print(a[0]);
}
```

```text
84
```

- The program starts at `cpu void main()`. It calls `gpu void twice` to run a parallel loop on the selected target.
- `Array<float> a(1024);` creates 1024 zeros. The CPU and the GPU use the same `a`. VG arranges uploads, downloads and waits.
- `parallel for` runs the loop body once for each `i`. The iterations run in no particular order.
- `Array<float>& a` means that the function modifies `a`. The call must say `&a` as well, so the call shows what is going to be modified.

On Vulkan, `twice(&a)` may return before the GPU has finished. `print(a[0])` needs the value, so the runtime waits there.

## 2. Arrays are values

An assignment gives you an independent array. If you modify one of the two afterwards, the other one keeps its contents.

```cpp
gpu void add(Array<int>& a, int k) {
    parallel for (int i : range(a.length())) a[i] += k;
}

cpu void main() {
    Array<int> a = {1, 2, 3};
    Array<int> before = a;
    add(&a, 10);
    print(a[0]);
    print(before[0]);
}
```

```text
11
1
```

`before = a` does not copy the data. Both names share the same storage at first. They get separate storage only when one of the arrays is about to be modified. An array parameter without `&` is read-only. Writing to it is the compile-time error `E0103`.

## 3. Reading neighbors

An iteration sees what it has written itself, and does not see what other iterations write. A smoothing step can therefore work on one array, without a second array.

```cpp
gpu void soften(Array<float>& a) {
    parallel for (int i : range(a.length()))
        if (i > 0 && i + 1 < a.length()) a[i] = (a[i-1] + a[i] + a[i+1]) / 3;
}

cpu void main() {
    Array<float> a = {0, 0, 9, 0, 0};
    soften(&a);
    for (int i = 0; i < a.length(); ++i) print(a[i]);
}
```

```text
0
3
3
3
0
```

Every read here returns the value from the start of the loop. The compiler detects that iterations read elements that other iterations write, and keeps the old contents for this loop.

Two iterations that write the same element are an error, reported as `E0203`. To add several values to the same place, use `scatterAdd` from the next section.

## 4. Whole-array operations

`map`, `filter`, `sum`, `scan` and similar operations work on a whole array and can be nested.

```cpp
struct Order { int customer; float price; };

gpu bool large(Order o, float limit) { return o.price >= limit; }
gpu float price(Order o) { return o.price; }
gpu float revenue(Array<Order> orders, float limit) {
    return sum(map(filter(orders, large, limit), price));
}

gpu int customer(Order o) { return o.customer; }
gpu void visits(Array<Order> orders, Array<int>& counts) {
    scatterAdd(map(orders, customer), 1, &counts);
}

cpu void main() {
    Array<Order> orders = { {1, 20}, {2, 5}, {1, 50}, {3, 8} };
    print(revenue(orders, 10));
    Array<int> counts(4);
    visits(orders, &counts);
    print(counts[1]);
}
```

```text
70
2
```

`large` and `price` are ordinary functions that handle one element at a time. `limit`, written after the function name, is an additional argument. The length of the `filter` result is known only when the GPU has computed it. The `map` and `sum` that follow use this length directly on the GPU.

## 5. Two-dimensional arrays

```cpp
gpu void spread(Array<float,2>& t) {
    parallel for (int y, int x : range(t.length(0), t.length(1))) {
        float around = 0;
        if (x > 0) around += t[y, x-1];
        if (y > 0) around += t[y-1, x];
        if (x + 1 < t.length(1)) around += t[y, x+1];
        if (y + 1 < t.length(0)) around += t[y+1, x];
        t[y, x] = 0.5 * t[y, x] + 0.125 * around;
    }
}

cpu void main() {
    Array<float,2> t(64, 64);
    t[32, 32] = 1024;
    for (int k = 0; k < 2; ++k) spread(&t);
    print(t[32, 32]);
    print(t[32, 33]);
}
```

```text
320
128
```

The shape is part of the array. `t.length(0)` is the number of rows and `t.length(1)` is the number of columns. Each dimension has its own bounds check. `t[y, -1]` is an error even if there is a row before `y`, and does not read the end of that row.

## 6. What an error shows

If you change the condition in section 3 to `if (i > 0)`, the last iteration reads past the end of the array:

```text
VG E0201  GPU array index out of bounds (index 5, length 5)
  demo.vg:3:44 in soften()
            if (i > 0) a[i] = (a[i-1] + a[i] + a[i+1]) / 3;
                                               ^
  iteration 4
  called from demo.vg:8:5 in main()
```

The error shows the index, the length, the source location, the number of the iteration and the location of the call. Accesses that the compiler can prove safe need no check. [Errors and troubleshooting](errors.md) explains the error codes.

## 7. The first picture

From here on, you need Vulkan.

```cpp
gpu void paint(Image<vec4>& picture, float t) {
    parallel for (int y, int x : range(picture.length(0), picture.length(1))) {
        vec2 p = vec2(x, y) / picture.length(0);
        float wave = 0.5 + 0.5 * sin(20 * length(p - vec2(0.67, 0.5)) - 4 * t);
        picture[y, x] = vec4(vec3(0.1, 0.4, 0.9) * wave, 1);
    }
}

cpu void main() {
    Image<vec4> picture(480, 640);
    while (nextFrame()) {
        paint(&picture, seconds());
        present(picture);
    }
}
```

`Image<vec4>` is used like a two-dimensional array in which each pixel is a `vec4`. `nextFrame()` starts a new frame, and returns false after the window is closed. `present` shows the image. You can also run the program without a window and save the picture to a file:

```powershell
.\vg run demo.vg -- --headless --frames 30
```

The bright rings in frame 30 mark the peaks of the wave. VG saves the last image passed to `present` as `preview.png` in the current folder. If you remove the call to `present`, this offscreen run still succeeds and leaves any existing preview untouched.

![Blue rings around the center of the image at frame 30](../assets/tutorial-waves.png)

## 8. Drawing a triangle

```cpp
struct Vertex { vec2 at; vec3 color; };
Mesh<Vertex> triangle = {
    { vec2( 0.0, -0.7), vec3(1.0, 0.3, 0.1) },
    { vec2( 0.7,  0.6), vec3(0.1, 0.8, 0.4) },
    { vec2(-0.7,  0.6), vec3(0.2, 0.3, 1.0) },
};

gpu vec4 place(Vertex v) { return vec4(v.at, 0, 1); }

gpu void draw(Image<vec4>& picture) {
    parallel for (auto f : rasterize(triangle, place, target(picture)))
        f.emit(f.color);
}

cpu void main() {
    while (nextFrame()) {
        Image<vec4> picture(720, 960);
        clear(picture, vec4(0.02, 0.02, 0.05, 1));
        draw(&picture);
        present(picture);
    }
}
```

- In a `Mesh<Vertex>`, every three vertices form a triangle. A vertex is an ordinary struct.
- `place` computes the position of each vertex on the screen. `x` goes from −1 to 1 from left to right, and `y` goes from −1 to 1 from top to bottom.
- `rasterize` gives the pixels that the triangle covers, and the loop runs once for each of them. `f.color` is the interpolated value of the three vertex colors at this pixel.
- `f.emit` writes the pixel. All four components of a new image are 0, so `clear` first fills it with an opaque dark color.

Drawing is a `parallel for` as well. VG generates the shaders, the bindings and the pipeline. The triangle stays still, so one frame is enough to see how the colors blend.

```powershell
.\vg run demo.vg -- --headless --frames 1
```

![Triangle with an orange top, blue lower left and green lower right](../assets/tutorial-triangle.png)

## 9. Computing and drawing with the same data

```cpp
struct Corner { vec2 at; };
struct Dot { vec2 at; vec2 speed; };

Mesh<Corner> square = {
    {vec2(-1,-1)}, {vec2(1,-1)}, {vec2(1,1)},
    {vec2(-1,-1)}, {vec2(1,1)}, {vec2(-1,1)}
};

gpu float random(int i) { return fract(sin(i * 12.9898) * 43758.5453); }

gpu void start(Array<Dot>& dots) {
    parallel for (int i : range(dots.length())) {
        float angle = 6.2832 * random(i);
        dots[i] = { vec2(0), (0.1 + random(i + 7)) * vec2(cos(angle), sin(angle)) };
    }
}

gpu void move(Array<Dot>& dots, float dt) {
    parallel for (int i : range(dots.length())) {
        Dot d = dots[i];
        d.at += d.speed * dt;
        if (abs(d.at.x) > 1) d.speed.x = -d.speed.x;
        if (abs(d.at.y) > 1) d.speed.y = -d.speed.y;
        dots[i] = d;
    }
}

gpu vec4 place(Corner c, Dot d) { return vec4(d.at + 0.005 * c.at, 0, 1); }
gpu Corner glow(Corner c, Dot d) { return c; }

gpu void draw(Array<Dot> dots, Image<vec4>& picture) {
    parallel for (auto f : instances(square, dots, place, glow, target(picture)))
        f.add(vec3(0.2, 0.5, 1.0) * max(1 - dot(f.at, f.at), 0));
}

cpu void main() {
    Array<Dot> dots(20000);
    start(&dots);
    while (nextFrame()) {
        move(&dots, deltaTime());
        Image<vec4> picture(800, 800);
        clear(picture, vec4(0, 0, 0, 1));
        draw(dots, &picture);
        present(picture);
    }
}
```

`move` writes `dots` and `draw` reads it. VG orders the draw after the update. The CPU never needs to read the particles back. [Storage policy](performance.md#where-arrays-are-stored) determines where the array lives. `instances` draws `square` once for each `Dot`. `f.add` adds the color to the existing color of the pixel.

`seconds()` and `deltaTime()` give the time. With `--headless`, time advances by 1/60 of a second per frame. Try saving the 60th frame to `preview.png`.

```powershell
.\vg run demo.vg -- --headless --frames 60
```

![Blue points spreading out from the center at frame 60](../assets/tutorial-particles.png)

The center is empty because even the slowest points move at a speed of at least `0.1`. Try `--frames 30` and look for a smaller gap.

## Next steps

- [Compute](compute.md) and [Graphics](graphics.md) describe all capabilities by topic.
- Explore the [examples](../examples/README.md). [Tidal Ruins](../examples/graphics/tide/README.md) uses one instance per exposed face of a block.
- [Calling C and C++, and being called](interop.md) explains how to use VG in an existing project.
- [Performance and storage](performance.md) explains how to measure and what the compiler optimizes.
