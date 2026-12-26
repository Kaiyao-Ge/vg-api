#version 460
#extension GL_GOOGLE_include_directive : require
#include "sparks.scene.glsl"
layout(std430, binding = 0) readonly buffer Seeds { vec4 seeds[]; };
layout(location = 0) in vec2 corner;
layout(location = 0) out vec2 at;
layout(location = 1) out vec4 color;

void main() {
    vec4 s = seeds[gl_InstanceIndex];
    float age = fract(s.y + 0.5 * time), t = 2 * age, turn = 6.2831853 * s.x, wide = 1.6 * s.z;
    vec3 p = bowl(gl_InstanceIndex) + t * vec3(wide * cos(turn), 5 + 3 * s.w - 4.9 * t, wide * sin(turn));
    at = corner;
    color = vec4(mix(vec3(1.0, 0.75, 0.35), vec3(0.9, 0.15, 0.02), age) * (1 - age), 0);
    gl_Position = camera * vec4(p + 0.022 * (corner.x * right.xyz + corner.y * up.xyz), 1);
}
