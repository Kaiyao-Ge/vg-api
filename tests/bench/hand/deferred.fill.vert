#version 460
#extension GL_GOOGLE_include_directive : require
#include "deferred.scene.glsl"
struct Block { vec4 center, size; };  // size.w: seed
layout(std430, binding = 0) readonly buffer Blocks { Block blocks[]; };
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 0) out vec3 world;
layout(location = 1) out vec3 facing;
layout(location = 2) flat out int seed;

void main() {
    Block b = blocks[gl_InstanceIndex];
    world = b.center.xyz + b.size.xyz * position;
    facing = normal;
    seed = int(b.size.w);
    gl_Position = camera * vec4(world, 1);
}
