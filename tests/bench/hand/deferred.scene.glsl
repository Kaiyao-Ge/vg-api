struct Lamp { vec4 orbit, color; };  // orbit: center and start angle

// A point at distance t along the view axis is eye + t * (forward + x * right + y * up), x and y in [-1, 1].
layout(push_constant) uniform Push { mat4 camera; vec4 eye, right, up, forward; };  // eye.w: time

const float near = 0.1, far = 150, radius = 5;

float distanceOf(float depth) { return near * far / (far - depth * (far - near)); }

vec3 worldOf(ivec2 p, ivec2 size, float depth) {
    vec2 at = (vec2(p) + 0.5) / vec2(size) * 2 - 1;
    return eye.xyz + distanceOf(depth) * (forward.xyz + at.x * right.xyz + at.y * up.xyz);
}

vec3 placeOf(Lamp lamp) {
    float angle = lamp.orbit.w + 0.5 * eye.w;
    return lamp.orbit.xyz + vec3(2.4 * sin(angle), 0, 0);
}
