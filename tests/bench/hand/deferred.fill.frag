#version 460
layout(location = 0) in vec3 world;
layout(location = 1) in vec3 facing;
layout(location = 2) flat in int seed;
layout(location = 0) out vec4 surface;  // color and gloss
layout(location = 1) out vec4 normal;
layout(location = 2) out vec4 glow;

float hash(int x, int y, int k) {
    int a = (x * 157 + y * 311 + k * 71 + 17) % 1009;
    a = (a * a + x * 37 + y) % 1013;
    a = (a * a + y * 53 + k) % 1009;
    return a / 1008.0;
}

void main() {
    normal = vec4(facing, 0);
    glow = vec4(0);
    if (seed == 0) {
        vec2 lane = abs(fract(world.xz / 2.5) - 0.5);
        float mark = max(lane.x, lane.y) > 0.485 ? 1.0 : 0.0;
        surface = vec4(mix(vec3(0.05, 0.055, 0.065), vec3(0.7, 0.6, 0.3), mark), 0.6);
        return;
    }
    vec3 stone = mix(vec3(0.42, 0.36, 0.32), vec3(0.22, 0.30, 0.40), hash(seed, 3, 1));
    surface = vec4(stone, 0.2);
    if (facing.y != 0) return;
    vec2 at = vec2(facing.x != 0 ? world.z : world.x, world.y) / vec2(0.22, 0.30);
    ivec2 cell = ivec2(floor(at)) + ivec2(400, 0);
    vec2 inside = abs(at - floor(at) - 0.5);
    if (inside.x > 0.32 || inside.y > 0.34) return;
    surface = vec4(0.03, 0.04, 0.05, 0.9);
    float lit = hash(cell.x, cell.y, seed);
    if (lit > 0.72) glow = vec4(mix(vec3(2.6, 1.3, 0.45), vec3(0.8, 1.5, 2.4), step(0.95, lit)) * (4 * lit - 2.4), 0);
}
