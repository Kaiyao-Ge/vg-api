#version 460
#extension GL_GOOGLE_include_directive : require
#include "sparks.scene.glsl"
layout(std430, binding = 0) readonly buffer Seeds { vec4 seeds[]; };
layout(location = 0) in vec2 corner;
layout(location = 0) out vec2 at;
layout(location = 1) out vec4 color;

void main() {
    vec4 s = seeds[gl_InstanceIndex];
    float age = fract(s.x + 0.2 * time), wide = 0.35 + 0.9 * age, turn = 6.2831853 * s.y;
    vec3 p = bowl(gl_InstanceIndex) + wide * sqrt(s.z) * vec3(cos(turn), 0, sin(turn));
    p += vec3(0.5 * sin(3 * age + time + s.w) + 1.2 * age * age, 5 * age * (0.7 + 0.3 * s.w), 0);
    float alpha = 0.08 * min(12 * age, 1) * (1 - age);
    vec3 tint = mix(vec3(1.8, 0.55, 0.12), mix(vec3(0.22, 0.25, 0.32), vec3(0.42, 0.40, 0.40), s.w), min(4 * age, 1));
    at = corner;
    color = vec4(tint, 1) * alpha;
    gl_Position = camera * vec4(p + (0.12 + 0.26 * age) * (corner.x * right.xyz + corner.y * up.xyz), 1);
}
