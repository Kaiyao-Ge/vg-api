#version 460
#extension GL_GOOGLE_include_directive : require
#include "sparks.scene.glsl"
struct Block { vec4 center, size; };
layout(std430, binding = 1) readonly buffer Blocks { Block blocks[]; };
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 0) out vec3 world;
layout(location = 1) out vec3 facing;

void main() {
    Block b = blocks[gl_InstanceIndex];
    world = b.center.xyz + b.size.xyz * position;
    facing = normal;
    gl_Position = camera * vec4(world, 1);
}
