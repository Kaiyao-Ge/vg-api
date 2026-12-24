layout(push_constant) uniform Push { mat4 camera; vec4 right, up; float time; };

vec3 bowl(int i) { return vec3(2.6 * (i % 5) - 5.2, 1, i % 5 % 2 == 0 ? 0 : -1.5); }
