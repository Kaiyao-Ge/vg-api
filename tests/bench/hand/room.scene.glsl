struct Instance { vec4 place; float angle; int material; };  // place: position and scale
struct Light { vec4 position, color; };                       // position.w: radius

layout(push_constant) uniform Push { mat4 camera; vec4 eye; };  // eye.w: time
layout(std430, binding = 0) readonly buffer Instances { Instance instances[]; };
layout(std430, binding = 1) readonly buffer Lights { mat4 sun; Light lights[]; };

mat3 spin(float angle) {
    float c = cos(angle), s = sin(angle), d = cos(0.6 * angle), t = sin(0.6 * angle);
    return mat3(c, 0, -s, 0, 1, 0, s, 0, c) * mat3(1, 0, 0, 0, d, t, 0, -t, d);
}
