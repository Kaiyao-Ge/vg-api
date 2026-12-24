#version 460
struct Letter { vec2 at; float size; int glyph; };  // at: top left corner in pixels
layout(std430, binding = 2) readonly buffer Letters { Letter letters[]; };
layout(location = 0) in vec2 corner;
layout(location = 0) out vec2 uv;

void main() {
    Letter l = letters[gl_InstanceIndex];
    vec2 c = 0.5 * corner + 0.5;
    uv = (vec2(l.glyph % 8, l.glyph / 8) + c) / 8;
    gl_Position = vec4((l.at + l.size * c) / vec2(640, 360) - 1, 0, 1);
}
