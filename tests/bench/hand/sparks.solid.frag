#version 460
#extension GL_GOOGLE_include_directive : require
#include "sparks.scene.glsl"
layout(location = 0) in vec3 world;
layout(location = 1) in vec3 facing;
layout(location = 0) out vec4 color;

void main() {
    ivec2 tile = ivec2(floor(world.xz + 100));
    vec3 stone = facing.y > 0 && (tile.x + tile.y) % 2 == 0 ? vec3(0.10, 0.11, 0.13) : vec3(0.16, 0.16, 0.18);
    vec3 sum = stone * (0.35 + 0.15 * facing.z);
    for (int i = 0; i < 5; ++i) {
        vec3 d = bowl(i) + vec3(0, 0.6, 0) - world;
        sum += stone * vec3(6, 2.6, 0.9) * max(dot(facing, normalize(d)), 0) / (dot(d, d) + 0.3);
    }
    color = vec4(sum, 1);
}
