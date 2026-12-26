#version 460
layout(binding = 3) uniform sampler2DArray glyphs;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

void main() { color = vec4(1, 0.93, 0.8, 1) * texture(glyphs, vec3(uv, 0)).r; }
