#version 460
layout(binding = 0) uniform sampler2D color;
layout(binding = 1) uniform sampler2D bloom;
layout(location = 0) out vec4 result;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(color, 0));
    vec3 s = texelFetch(color, p, 0).rgb + 0.25 * textureLod(bloom, uv, 0).rgb;
    result = vec4(clamp(s * (2.51 * s + 0.03) / (s * (2.43 * s + 0.59) + 0.14), 0, 1), 1);
}
