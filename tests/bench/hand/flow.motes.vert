#version 460
#extension GL_GOOGLE_include_directive : require
#include "flow.scene.glsl"
layout(std430, binding = 0) readonly buffer Motes { Mote motes[]; };
layout(binding = 1) uniform sampler2D height;
layout(location = 0) in vec2 corner;
layout(location = 0) out vec2 at;
layout(location = 1) out vec3 light;

void main() {
    Mote m = motes[gl_InstanceIndex];
    vec4 p = camera * vec4(m.at.x, textureLod(height, cellUv(m.at), 0).r + 0.03, m.at.y, 1);
    float warm = min(length(m.speed) / 2, 1);
    at = corner;
    light = 0.35 * mix(vec3(0.05, 0.25, 0.6), vec3(1.0, 0.45, 0.1), warm * warm);
    gl_Position = p + vec4(0.02 * corner * vec2(0.5625, 1), 0, 0);
}
