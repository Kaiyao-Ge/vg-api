#version 460
#extension GL_GOOGLE_include_directive : require
#include "flow.scene.glsl"
layout(binding = 1) uniform sampler2D height;
layout(location = 0) in vec3 world;
layout(location = 0) out vec4 color;

vec3 sky(vec3 d) {
    float up = max(d.y, 0);
    vec3 moon = vec3(9, 8, 6.5) * pow(max(dot(d, normalize(vec3(-0.3, 0.45, -1))), 0), 400);
    return mix(vec3(0.30, 0.16, 0.16), vec3(0.015, 0.03, 0.09), sqrt(up)) + moon;
}

float at(vec2 p) { return textureLod(height, cellUv(p), 0).r; }

void main() {
    const float e = extent / cells;
    vec2 p = world.xz;
    vec3 n = normalize(vec3(at(p - vec2(e, 0)) - at(p + vec2(e, 0)), 2 * e, at(p - vec2(0, e)) - at(p + vec2(0, e))));
    vec3 v = normalize(eye.xyz - world);
    float facing = max(dot(n, v), 0), mirror = 0.02 + 0.98 * pow(1 - facing, 5);
    vec3 below = vec3(0.004, 0.035, 0.05) + vec3(0.02, 0.16, 0.15) * max(world.y + 0.08, 0) * 4;
    color = vec4(mix(below, sky(reflect(-v, n)), mirror), 1);
}
