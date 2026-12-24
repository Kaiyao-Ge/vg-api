#version 460
#extension GL_GOOGLE_include_directive : require
#include "flow.scene.glsl"
layout(binding = 2) uniform sampler2D scene;
layout(binding = 3) uniform sampler2D last;
layout(location = 0) out vec4 history;
layout(location = 1) out vec4 color;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 now = texelFetch(scene, p, 0).rgb;
    vec3 s = first == 1 ? now : mix(texelFetch(last, p, 0).rgb, now, 0.2);
    history = vec4(s, 1);
    color = vec4(clamp(s * (2.51 * s + 0.03) / (s * (2.43 * s + 0.59) + 0.14), 0, 1), 1);
}
