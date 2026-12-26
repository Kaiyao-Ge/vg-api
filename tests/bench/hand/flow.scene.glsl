const int cells = 2048;       // of the water, along each side
const float extent = 16;      // its size in the world, centered on the origin

struct Mote { vec2 at, speed; };

layout(push_constant) uniform Push { mat4 camera; vec4 eye; int tick, first; };

vec2 cellUv(vec2 p) { return p / extent + 0.5; }
