#version 460
layout(location = 0) in vec2 at;
layout(location = 1) in vec3 tint;
layout(location = 0) out vec4 color;

void main() {
    float r = length(at);
    float ring = clamp(1 - abs(r - 0.8) / 0.12, 0, 1), core = clamp((0.4 - r) / 0.1, 0, 1);
    color = vec4(tint * ring + core, 1) * vec4(vec3(1), max(ring, core));
}
