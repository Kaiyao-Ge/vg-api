#version 460
layout(location = 0) in vec2 at;
layout(location = 1) in vec4 color;
layout(location = 0) out vec4 result;

void main() {
    float w = max(1 - dot(at, at), 0);
    result = color * w * w;
}
