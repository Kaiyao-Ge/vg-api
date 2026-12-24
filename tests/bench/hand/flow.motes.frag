#version 460
layout(location = 0) in vec2 at;
layout(location = 1) in vec3 light;
layout(location = 0) out vec4 color;

void main() {
    float w = max(1 - dot(at, at), 0);
    color = vec4(light * w * w, 0);
}
