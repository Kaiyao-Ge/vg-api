#version 460
#extension GL_GOOGLE_include_directive : require
#include "room.scene.glsl"
layout(location = 0) in vec3 position;

void main() {
    Instance it = instances[gl_InstanceIndex];
    gl_Position = sun * vec4(it.place.xyz + it.place.w * (spin(it.angle * eye.w) * position), 1);
}
