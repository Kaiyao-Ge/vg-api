#version 460
#extension GL_GOOGLE_include_directive : require
#include "flow.scene.glsl"
layout(binding = 1) uniform sampler2D height;
layout(location = 0) in vec2 position;
layout(location = 0) out vec3 world;

void main() {
    world = vec3(position.x, textureLod(height, cellUv(position), 0).r, position.y);
    gl_Position = camera * vec4(world, 1);
}
