# How programs are compiled

[中文](process.zh-CN.md)

A change of one line can add a GPU dispatch, split a render pass or make the CPU wait. The first four examples change the source. The last example keeps the code in [Tidal Ruins](../examples/graphics/tide/README.md) fixed and changes a compiler setting.

On the [web page](https://kaiyao-ge.github.io/vg-api/process/) you can switch between versions. Hover over a step or its source line to highlight both. You can also use Tab. Expand the JSON below the code to see the corresponding batches from the [Vulkan plan](cli.md#explain). To inspect a complete plan, run the following command from the unpacked `vg` folder or the repository root.

```powershell
.\vg check examples/compute/pressure.vg --target vulkan --plan
```

A **dispatch** launches a computation on the GPU. A **render pass** groups draws into the same set of images. A **barrier** makes earlier writes visible to later work. In the JSON, `vgNext_p` holds new values of `p`, `vg_dw` represents the local variable `dw` and `vgFault` records errors found at run time.

The plan lists possible work. The tables report [run-time statistics](performance.md#measuring). We ran the first four examples at revision `7ffbf74` on Windows with an RTX 5070, the Vulkan target and default storage. For the graphics examples we used `--headless --frames 10 --device RTX`. A call counted by `host_waits` can return immediately if the GPU has already finished.

## Pressure iteration in a fluid solver

In the [pressure solver](../examples/compute/pressure.vg), each cell adds the four neighboring pressures, subtracts the source term and multiplies by 0.25. All cells need their neighbors’ values from the start of the round. A VG parallel iteration can see its own writes, but other iterations’ writes become visible only after the loop. That lets the solver express the update with a single array `p`.

In the second version, each cell reads only its own old value. The two versions use different formulas and compute different pressures. Only their use of storage is compared here.

```diff
 gpu void relax(Array<float,2> source, Array<float,2>& p) {
     parallel for (int y, int x : range(p.length(0), p.length(1))) {
-        float left  = x > 0 ? p[y,x-1] : 0;
-        float right = x+1 < p.length(1) ? p[y,x+1] : 0;
-        float up    = y > 0 ? p[y-1,x] : 0;
-        float down  = y+1 < p.length(0) ? p[y+1,x] : 0;
-        p[y,x] = 0.25*(left + right + up + down - source[y,x]);
+        p[y,x] = 0.8*p[y,x] - source[y,x];
     }
 }
@@
     for (int i = 0; i < 20; ++i) relax(source, &p);
```

| 1024 × 1024 cells, 20 rounds | Reads the neighbors | Reads only its own old value |
|---|---:|---:|
| Dispatches | 20 | 20 |
| Peak array storage (`peak_pool_bytes`) | 12 MiB + 64 B | 8 MiB + 64 B |

In both versions the plan lists two batches for `relax`. The second omits index checks when both dimensions of `source` are large enough. Each round runs just one of these alternatives.

When a cell reads its neighbors, the compiler allocates separate storage for the new values of `p`. Once it is filled, it replaces the old storage. When each cell reads only its own old value, that value can be overwritten as soon as it has been read, so `p` is updated in place. In the complete [fluid solver](../examples/simulation/fluid/solver.vg), the pressure iteration is of the first kind, and the multiplication of the pressure by 0.8 before the iteration is of the second kind.

## Selecting the visible lanterns

The [program](../examples/graphics/lanterns.vg) first filters the lanterns on the GPU and keeps the visible ones, computes a brightness weight for each of these and sums the weights. It then draws one instance for each lantern that the filter kept, and uses the sum of the weights to adjust the exposure when it composes the picture. The data decides how many lanterns remain. The GPU uses this number directly as the instance count of the draw, without sending it back to the CPU first.

```diff
 gpu void rise(float time) {
     parallel for (int i : range(seeds.length())) {
         float k = float(i);
         float size = 0.022 + 0.16 * exp(-0.079 * k);
         float x = 2.4 * fract(k * 0.618 + 0.31) - 1.2;
         float y = 0.61 - 2.1 * fract(k * 0.75488 + 0.049 * sin(7.0 * k) + 0.19 + time * (0.018 + size * 0.1));
         seeds[i] = {vec2(x + 0.04 * sin(k + time),y), size};
     }
     chosen = filter(seeds, visible);
     lamps = map(chosen, light);
     weights = map(lamps, emissionWeight);
     totalWeight = sum(weights);
 }
@@
 gpu void draw(Array<Lamp> lights, Image<vec4>& layer, Depth& z) {
     parallel for (auto f : instances(quad, lights, place, paper, target(layer, z))) {
@@
 gpu void compose(Image<vec4> lights, Image<vec4>& picture, Depth& z) {
     parallel for (auto f : rasterize(screen, project, target(picture,z))) {
@@
 cpu void main() {
     while (nextFrame()) {
         rise(seconds());
+        if (chosen.length() > 0) print(chosen[0].size);
         Image<vec4> layer = illuminate(lamps);
```

| 10 frames | The CPU does not read `chosen` | The CPU reads `chosen` |
|---|---:|---:|
| Dispatches | 70 | 80 |
| Barriers | 80 | 90 |
| CPU wait calls | 11 | 21 |

In the first plan the four dispatches of `filter` write `lamps` directly. The last dispatch applies `light`, so `chosen` needs no array of its own. Both versions fold `emissionWeight` into the first dispatch of `sum`, saving storage for `weights`.

Printing the first chosen lantern makes its value observable on the CPU. Now the filter writes `chosen` and a separate `map` produces `lamps`. That adds one dispatch per frame. The CPU also waits for the filter result before printing.

## Drawing the hall

The [program](../examples/graphics/room/main.vg) renders a shadow map from the direction of the sun and then the picture. Each time there are three draws, for the rings, the balls and the hall. Switching between render passes has a cost, which is especially noticeable on GPUs with tile-based rendering. It is therefore best to keep draws into the same set of images together.

```diff
 Array<Lamp> lamps(96);
+Array<float> middle(1280);
@@
 gpu void cast(Mesh<Vertex> ring, Mesh<Vertex> ball, Mesh<Vertex> hall, Array<Thing> rings, Array<Thing> balls,
               Array<Thing> still, Depth& shadow) {
     parallel for (auto f : instances(front(ring), rings, fromSun, fromSun, target(shadow))) f.emit();
     parallel for (auto f : instances(front(ball), balls, fromSun, fromSun, target(shadow))) f.emit();
     parallel for (auto f : instances(front(hall), still, fromSun, fromSun, target(shadow))) f.emit();
 }
 gpu void draw(Mesh<Vertex> ring, Mesh<Vertex> ball, Mesh<Vertex> hall, Array<Thing> rings, Array<Thing> balls,
               Array<Thing> still, Depth shadow, Images<vec4> colors, Images<vec4> bumps,
               Image<vec4>& picture, Depth& z) {
     parallel for (auto f : instances(front(ring), rings, fromEye, placed, target(smooth(picture), z)))
         f.emit(shaded(f, shadow, colors, bumps));
     parallel for (auto f : instances(front(ball), balls, fromEye, placed, target(smooth(picture), z)))
         f.emit(shaded(f, shadow, colors, bumps));
+    parallel for (int x : range(middle.length())) middle[x] = z[360,x];
     parallel for (auto f : instances(front(hall), still, fromEye, placed, target(smooth(picture), z)))
         f.emit(shaded(f, shadow, colors, bumps));
 }
```

| 10 frames | Draws without interruption | Depth read in between |
|---|---:|---:|
| Draws | 60 | 60 |
| Render passes | 20 | 30 |
| Barriers | 60 | 110 |

The compiler puts adjacent draws with the same target into one render pass. In the second version, a compute loop between two draws reads one row of the depth, for example for autofocus. Vulkan does not allow compute inside a render pass, so the pass ends there and a new one starts afterwards. If you move this loop after the three draws, the number of render passes is 20 again. The loop then reads the depth after the hall has been drawn, so this change is suitable only if you need the depth of the complete scene.

Reading the depth in between also changes the picture. The picture below shows the same place in frame 10, enlarged four times. On the left the draws are not interrupted, on the right the depth is read in between.

<img src="../assets/room-edges.png" width="720" alt="A pale blue edge appears when a depth read splits the render pass">

The reason is `smooth(picture)`, which gives each pixel four samples to smooth the edges of objects. Without the interruption, the three draws share these four samples. When the pass ends, only one color and one depth remain for each pixel. The color is the average of the four samples, and the depth is that of the first sample. When drawing continues, all four samples start from this color and depth, and their differences are lost. In a pixel at the edge of an object, the samples that the object does not cover still have the sky color from the clear. Once the colors are averaged, the hall that is drawn later cannot replace this part, so a light blue line remains at the edge. Of the 921,600 pixels, 10,313 have different colors in the two versions. Without `smooth`, the pictures of the two versions are identical.

## Gradient descent

The [program](../examples/compute/descent.vg) fits a straight line to 100,000 points. Each step first computes two gradients and the loss (the sum of the squared errors), and then updates `w` and `b`. The loss that is printed is therefore the one before the update of this step. Only GPU functions read and write `w` and `b`.

```diff
 gpu void learn(Array<Sample> samples) {
     float dw = sum(map(samples, slope));
     float db = sum(map(samples, error));
     loss = sum(map(samples, square));
     w = w - dw/samples.length();
     b = b - db/samples.length();
 }
@@
     for (int i = 0; i < 100; ++i) {
         learn(samples);
+        print(loss);
     }
-    print(loss);
```

| 100 steps | Loss printed at the end | Loss printed in each step |
|---|---:|---:|
| Dispatches | 800 | 800 |
| Barriers | 612 | 612 |
| Submissions | 26 | 100 |
| CPU wait calls | 23 and 25 in two runs | 100 |

Both versions perform the same computation. When the loss is printed in each step, the CPU submits the next step only after it has received the loss of this one, so there are more submissions and more waits. If you print only once every few steps, the number of waits goes down accordingly.

The runtime submits a group after 32 queued jobs, or sooner if the CPU needs a result. It keeps up to 64 unfinished jobs, including transfers. Reusing a busy slot can make the CPU wait even in the first version. The count varies with timing.

The plan for `learn` is the same in both versions. The compiler keeps the three sums separate, each with two dispatches. Two scalar updates bring the total to eight per step.

## Reusing the face list in Tidal Ruins

[faces.vg](../examples/graphics/tide/faces.vg) marks the exposed faces of each block, then filters the candidates in order. The [main loop](../examples/graphics/tide/main.vg) calls `extract()` every frame, even if only the camera moved. What runs on the GPU?

```cpp
gpu void extract() {
    parallel for (int i : range(candidates.length())) {
        int cell = i/6;
        candidates[i] = exposed(cell%128,cell/128%64,cell/8192,i%6) ? i : -1;
    }
    surfaceIds = filter(candidates,validFace);
}
```

| `--bench 2`, 121 frames at 320×180 | `VG_REUSE=auto` | `VG_REUSE=off` |
|---|---:|---:|
| Planned batches in `extract` | 9 | 9 |
| Dispatches for the whole program | 2740 | 3802 |
| Draws | 850 | 850 |
| Render passes | 850 | 850 |

Check `examples/graphics/tide/main.vg` with `--plan` and look for the batches whose `function` is `extract`. With the default setting, their [`reuse` fields](performance.md#reusing-a-result-across-calls) explain three cases after the initial build.

- When only the camera moves, the CPU can skip all nine dispatches.
- When an edit misses, the GPU can set the work count to zero without reporting the miss to the CPU. An indirect dispatch can still count toward `dispatches`. This run had no misses.
- When `commit` changes a block, `conditional region` lets the first loop revisit just the affected neighborhood. A single change can shift every later face in the list, so the eight `conditional full` batches filter the entire candidate array.

The face list changes on three frames. Frame 0 builds it, frame 60 removes blocks and frame 120 undoes the edit. On each of the other 118 frames the CPU can skip all nine dispatches in `extract`, accounting for the difference of `(121 - 3) × 9 = 1062`. The count alone tells us neither how many invocations ran on the GPU nor how long they took. Reversing the run order gave the same counts and final images, but reversed which version finished faster. These runs show no consistent speedup for the whole program.

We measured revision `7ffbf74` on Windows with an RTX 5070, Vulkan and default storage. The final PNG files were byte-for-byte identical. We compared only the last frame. To repeat the comparison with your compiler, rebuild for each setting and compare the two hashes.

```powershell
& {
    $reuse = $env:VG_REUSE
    $profileSetting = $env:VG_PROFILE
    try {
        $env:VG_PROFILE = '1'
        foreach ($mode in 'auto','off') {
            $env:VG_REUSE = $mode
            .\vg run examples/graphics/tide/main.vg --out "build/tide-$mode" -- `
                --headless --size 320x180 --bench 2 --frames 121 --preview "build/tide-$mode.png"
            if ($LASTEXITCODE) { throw "VG_REUSE=$mode failed" }
        }
        Get-FileHash build/tide-auto.png,build/tide-off.png
    } finally {
        $env:VG_REUSE = $reuse
        $env:VG_PROFILE = $profileSetting
    }
}
```
