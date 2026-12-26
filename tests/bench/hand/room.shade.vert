#version 460
#extension GL_GOOGLE_include_directive : require
#include "room.scene.glsl"
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 tangent;
layout(location = 3) in vec2 uv;
layout(location = 4) in int material;
layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec3 outTangent;
layout(location = 3) out vec2 outUv;
layout(location = 4) flat out int outMaterial;

void main() {
    Instance it = instances[gl_InstanceIndex];
    mat3 turn = spin(it.angle * eye.w);
    outWorld = it.place.xyz + it.place.w * (turn * position);
    outNormal = turn * normal;
    outTangent = turn * tangent;
    outUv = uv;
    outMaterial = material + it.material;
    gl_Position = camera * vec4(outWorld, 1);
}
