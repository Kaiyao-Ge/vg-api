#version 460
#extension GL_GOOGLE_include_directive : require
#include "deferred.scene.glsl"
layout(std430, binding = 2) readonly buffer Lamps { Lamp lamps[]; };
layout(location = 0) in vec2 corner;
layout(location = 0) out vec2 at;
layout(location = 1) out vec3 tint;

void main() {
    vec4 p = camera * vec4(placeOf(lamps[gl_InstanceIndex]), 1);
    at = corner;
    tint = lamps[gl_InstanceIndex].color.rgb / 6;
    gl_Position = p + vec4(0.6 * corner * vec2(0.5625, 1), 0, 0);
}
