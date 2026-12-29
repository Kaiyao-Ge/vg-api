# Graphics

[中文](graphics.zh-CN.md)

Drawing in VG is a `parallel for` as well. Vertex transformations and pixel computations are ordinary `gpu` functions, and images and meshes are ordinary values. VG handles bindings, layouts and resource states. Graphics requires the `vulkan` target.

## Frames

```cpp
while (nextFrame()) {
    draw(seconds(), &picture);
    present(picture);
}
```

`nextFrame()` ends the previous frame and starts a new one. It returns false when the window closes or the launcher's frame limit is reached. Programs that [parse their own arguments](cli.md#program-options) set their own stopping conditions. `seconds()` is the time since the first frame, and `deltaTime()` is the time since the previous frame, both in seconds. Without a window, each frame advances by exactly 1/60 of a second. `present(image)` can be called at most once per frame. The image can have any size. It is scaled to the window and keeps its aspect ratio.

[input.vg](../lib/input.vg) provides the keyboard, the mouse and the window size. See the [library reference](library.md#input).

## Images

```cpp
Image<vec4> color(720, 1280);         // Height, width. The pixels are 0 at first
Image<vec4, unorm8> small(256, 256);  // 8 bits per component
Image<float, f32> height(512, 512);   // One 32-bit floating-point number per pixel
Images<vec4> layers(4, 720, 1280);    // Four images of the same size
Depth z(720, 1280);                   // Depth, 1 at first
```

The pixel type is `float`, `vec2` or `vec4`. The default storage format is 16-bit floating point. The others are `f32`, `unorm8` and `srgb8`. Computations always use 32-bit floating point. `srgb8` is available only for `vec4`. Such an image can be drawn into and assigned, but a loop cannot write it.

| Code | Effect | Where |
|---|---|---|
| `a[y,x]` | Reads or writes one pixel | GPU loops. Fragments can only read |
| `sample(a, uv)`, `tile(a, uv)` | Interpolates between pixels. `uv` from 0 to 1 covers the whole image. `tile` repeats outside the image | Loops, vertices and fragments |
| `sample(a, uv, level)` | Selects a mipmap level. 0 is the original image, and each further level halves the side lengths | As above |
| `cube(m, direction)` | Samples six layers as a cube map | As above |
| `a = mipmaps(a);` | Generates the smaller levels | CPU |
| `m[i]`, `a.level(k)` | One layer or one level of an image. It can be passed and assigned like an image variable | CPU |
| `clear(a, value);` | Sets all pixels to the same value | CPU |
| `readImage(path)`, `writePng(path, a)` | Reads and writes PNG files, requires importing [image.vg](../lib/image.vg) | CPU |

Images hold linear color. The color is converted to sRGB when the image is shown or written to a PNG file.

The program below computes an image and then adds its smaller levels to it, which gives a glow:

```cpp
gpu void rings(Image<vec4>& a) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) {
        float r = length(vec2(x, y) - vec2(320, 240));
        a[y,x] = vec4(vec3(1.0, 0.5, 0.2) * step(abs(mod(r, 80) - 40), 1.5), 1);
    }
}
gpu void glow(Image<vec4> sharp, Image<vec4>& result) {
    parallel for (int y, int x : range(result.length(0), result.length(1))) {
        vec2 uv = (vec2(x, y) + 0.5) / vec2(result.length(1), result.length(0));
        vec3 light = sharp[y,x].rgb;
        for (int k = 1; k < 6; ++k) light += sample(sharp, uv, k).rgb;
        result[y,x] = vec4(light, 1);
    }
}

cpu void main() {
    Image<vec4> sharp(480, 640);
    rings(&sharp);
    sharp = mipmaps(sharp);
    Image<vec4> picture(480, 640);
    glow(sharp, &picture);
    while (nextFrame()) present(picture);
}
```

## Meshes

```cpp
struct Vertex { vec3 position; vec3 normal; };
Mesh<Vertex> triangle = { {vec3(0,1,0), vec3(0,0,1)}, {vec3(-1,-1,0), vec3(0,0,1)}, {vec3(1,-1,0), vec3(0,0,1)} };
Mesh<Vertex> model = load("model.bin");
```

A vertex is an ordinary struct. Without indices, every three vertices form a triangle. CPU code can create a mesh from arrays with `mesh(vertices)` or `mesh(vertices, indices)`. A GPU loop can compute these arrays. `load` reads vertex data without a file header. [Section 11.1 of the specification](spec.zh-CN.md#s11) (in Chinese) describes the layout.

`parallel for (auto v : mesh.vertices)` modifies the vertices one by one.

## Drawing

```cpp
parallel for (auto f : rasterize(mesh, project, target(color, z))) f.emit(...);
```

- `project` takes a vertex and returns a `vec4` in clip space.
- `f` is a fragment. `f.name` is the interpolated value of the vertex field `name`, and `f.pixel` is the center of the pixel.
- Every path through the loop body ends with one output or with `discard`.

This loop also says where to draw, how to compare the depth and how to blend:

| Code | Effect |
|---|---|
| `target(a, z)` | Writes the color, compares and writes the depth |
| `target(a, b, z)` | Writes several images at once. `f.emit` takes a struct whose fields correspond to the images in order |
| `target(a, in z)` | Only compares the depth and does not write it |
| `target(a)`, `target(z)` | Uses no depth, writes only the depth |
| `target(smooth(a), z)` | Four samples per pixel, averaged when drawing ends |
| `f.emit(value)` | Replaces the pixel. If only the depth is written, use `f.emit()` |
| `f.over(color)` | Blends the color over the existing pixel with premultiplied alpha |
| `f.add(rgb)` | Adds the color to the pixel |
| `front(mesh)`, `back(mesh)` | Draws only the front faces, only the back faces. The vertices of a front face are in counterclockwise order on the screen |

A complete three-dimensional example follows. `camera` is a global variable. The CPU updates it in every frame, and the vertex function reads it directly:

```cpp
struct Vertex { vec3 position; vec3 normal; };
mat4 camera;

gpu vec3 axis(int k) { return vec3(float(k == 0), float(k == 1), float(k == 2)); }
gpu void faces(Array<Vertex,2>& v) {
    parallel for (int f, int k : range(6, 6)) {
        vec3 n = (f % 2 == 0 ? 1.0 : -1.0) * axis(f / 2);
        vec3 a = axis((f / 2 + 1) % 3);
        vec3 b = cross(n, a);
        int c = k < 3 ? k : 6 - k;  // 0 1 2 3 2 1
        v[f,k] = { n + (c % 2 == 0 ? -1.0 : 1.0) * a + (c < 2 ? -1.0 : 1.0) * b, n };
    }
}

gpu vec4 project(Vertex v) { return camera * vec4(v.position, 1); }

gpu void draw(Mesh<Vertex> cube, Image<vec4>& color, Depth& z) {
    parallel for (auto f : rasterize(front(cube), project, target(smooth(color), z))) {
        float light = 0.2 + 0.8 * max(dot(f.normal, normalize(vec3(2, 3, 4))), 0);
        f.emit(vec3(0.9, 0.6, 0.3) * light);
    }
}

cpu void main() {
    Array<Vertex,2> corners(6, 6);
    faces(&corners);
    Mesh<Vertex> cube = mesh(flatten(corners));
    while (nextFrame()) {
        vec3 eye = rotateY(vec3(0, 3, 6), 40 * seconds());
        camera = perspective(eye, vec3(0), 0.8, 16.0 / 9, 0.1, 100);
        Image<vec4> color(720, 1280);
        Depth z(720, 1280);
        clear(color, vec4(0.05, 0.07, 0.1, 1));
        draw(cube, &color, &z);
        present(color);
    }
}
```

## Instances

`instances(mesh, items, project, payload, destination)` draws the mesh once for each item of an array. `project(vertex, item)` returns the position. `payload(vertex, item)` returns the attribute value that is passed to the fragments. It can be a struct, a number or a vector. `items` is an array. It can be an array that holds the result of `filter`, and the draw then uses its length directly on the GPU. Section 9 of the [tutorial](tutorial.md) has a complete program.

To pass a camera matrix or other values to `project`, write `instances(mesh, items, project, payload, view, destination)`.

In [Tidal Ruins](../examples/graphics/tide/README.md), [faces.vg](../examples/graphics/tide/faces.vg) filters six candidates per cell into `surfaceIds`. In [view.vg](../examples/graphics/tide/view.vg), `mainFaces` draws one quad per ID. Moving the camera alone lets VG [reuse the list and its length](process.md#reusing-the-face-list-in-tidal-ruins) while drawing a new view.

In `surfaces`, no one reads the extra face ID image `tag`. VG can [omit that attachment](performance.md#arrays-that-are-not-read-afterwards) in both the main and reflected views. The fragment expression still runs its checks. The image pool separately recycles storage when images go out of use.

## Cameras and shadows

- `perspective(eye, target, fovY, aspect, near, far)` and `ortho(eye, target, halfSize, near, far)` return a matrix that combines view and projection.
- To draw shadows, draw a depth image from the position of the light, and then use `shadowTest(shadow, view, position, normal)`, which returns the fraction of the light that arrives. [courtyard.vg](../examples/graphics/courtyard.vg) is the shortest example.
- For a point light, `cubeFace` can be used to draw six faces. For cascaded shadows, `copy` can store the depth in the layers of an `Images<float,f32>`.

## How to write common algorithms

| Algorithm | Example |
|---|---|
| Shadow maps, cascaded shadows, PCSS soft shadows | [courtyard.vg](../examples/graphics/courtyard.vg), [gbuffer.vg](../examples/graphics/gbuffer.vg), [soft-shadows.vg](../examples/graphics/soft-shadows.vg) |
| Physically based materials, normal maps, multisampling | [room](../examples/graphics/room/main.vg) |
| Deferred rendering, ambient occlusion, bloom | [deferred](../examples/graphics/deferred/main.vg) |
| Screen-space reflections, accelerated with image levels that hold the nearest surface | [reflections.vg](../examples/graphics/reflections.vg) |
| Volumetric fog | [gbuffer.vg](../examples/graphics/gbuffer.vg) |
| Sorted blending of transparent surfaces, additive blending, text | [sparks](../examples/graphics/sparks/main.vg) |
| Accumulation over frames | [flow](../examples/simulation/flow/main.vg), [views.vg](../examples/graphics/views.vg) |
| Exposed voxel faces, planar water reflections | [Tidal Ruins](../examples/graphics/tide/README.md) |

## Using a GPU debugger

The generated SPIR-V contains VG file names and line numbers that tools such as RenderDoc can show. `vg build` with `--dump-plan` summarizes each batch using its first loop’s source location. A render pass can combine several draws. Use [`vg check FILE --plan`](cli.md#explain) to see the source location of each draw in `loops[].site`.
