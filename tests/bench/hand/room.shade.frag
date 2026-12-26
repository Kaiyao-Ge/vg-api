#version 460
#extension GL_GOOGLE_include_directive : require
#include "room.scene.glsl"
layout(binding = 2) uniform sampler2D shadow;
layout(binding = 3) uniform sampler2DArray albedos;
layout(binding = 4) uniform sampler2DArray normals;
layout(location = 0) in vec3 world;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 tangent;
layout(location = 3) in vec2 uv;
layout(location = 4) flat in int material;
layout(location = 0) out vec4 color;

const vec3 toSun = normalize(vec3(0.5, 1, 0.35));

// Averages the shadow test over a box of 4x4 texels around p. Border texels are weighted by their covered fraction.
float sunlit(vec3 p) {
    vec3 q = (sun * vec4(p, 1)).xyz;
    vec2 at = (q.xy * 0.5 + 0.5) * vec2(textureSize(shadow, 0)) - 0.5;
    ivec2 base = ivec2(floor(at));
    vec2 f = at - vec2(base);
    float sum = 0;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            float weight = (x == -2 ? 1 - f.x : x == 2 ? f.x : 1.0) * (y == -2 ? 1 - f.y : y == 2 ? f.y : 1.0);
            ivec2 texel = clamp(base + ivec2(x, y), ivec2(0), textureSize(shadow, 0) - 1);
            sum += weight * step(q.z - 0.0005, texelFetch(shadow, texel, 0).r);
        }
    return sum / 16;
}

vec3 reflected(vec3 albedo, float gloss, vec3 n, vec3 v, vec3 l) {
    float power = exp2(2 + 8 * gloss);
    float highlight = (0.04 + 0.3 * gloss) * (power + 8) / 8 * pow(max(dot(n, normalize(l + v)), 0), power);
    return (albedo + highlight) * max(dot(n, l), 0);
}

void main() {
    vec4 surface = texture(albedos, vec3(uv, material));
    vec3 bump = texture(normals, vec3(uv, material)).xyz * 2 - 1;
    vec3 n = normalize(normal), t = normalize(tangent - dot(tangent, n) * n);
    vec3 v = normalize(eye.xyz - world);
    vec3 facing = n;
    n = normalize(bump.x * t + bump.y * cross(n, t) + bump.z * n);
    vec3 sum = surface.rgb * vec3(0.10, 0.12, 0.16);
    sum += vec3(2.0, 1.8, 1.5) * sunlit(world + 0.03 * facing) * reflected(surface.rgb, surface.a, n, v, toSun);
    for (int i = 0; i < lights.length(); ++i) {
        vec3 d = lights[i].position.xyz - world;
        float r2 = dot(d, d), radius = lights[i].position.w;
        float window = max(1 - r2 / (radius * radius), 0);
        if (window > 0)
            sum += lights[i].color.rgb * window * window / (r2 + 0.1) *
                   reflected(surface.rgb, surface.a, n, v, d / sqrt(r2));
    }
    color = vec4(clamp(sum * (2.51 * sum + 0.03) / (sum * (2.43 * sum + 0.59) + 0.14), 0, 1), 1);
}
