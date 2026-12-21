#include <glm/glm.hpp>
#include <cmath>
#include <fstream>
#include <vector>

using glm::vec3;

// Offline sample asset. The padding matches the three vec3 fields in courtyard.vg.
struct Vertex {
  glm::vec4 position, normal, albedo;
};
static_assert(sizeof(Vertex) == 48);

// A small sunlit courtyard. All parts share one triangle list.
int main(int argc, char** argv) {
  if (argc != 2)
    return 1;
  std::vector<Vertex> mesh;
  const vec3 chalk(.91f, .77f, .56f), sand(.71f, .48f, .3f), clay(.8f, .24f, .115f),
      apricot(.95f, .49f, .235f), terracotta(.52f, .116f, .055f), jade(.012f, .22f, .19f);
  auto quad = [&](vec3 a, vec3 b, vec3 c, vec3 d, vec3 tint) {
    auto n = glm::normalize(glm::cross(b - a, d - a));
    for (auto v : {a, b, c, a, c, d})
      mesh.push_back({{v, 0}, {n, 0}, {tint, 0}});
  };
  auto box = [&](vec3 center, vec3 size, vec3 tint) {
    for (int i = 0; i < 3; ++i) {
      auto h = glm::mat3(1)[i] * (size[i] / 2);
      auto u = glm::mat3(1)[(i + 1) % 3] * (size[(i + 1) % 3] / 2);
      auto v = glm::mat3(1)[(i + 2) % 3] * (size[(i + 2) % 3] / 2);
      for (float side : {-1.f, 1.f}) {
        auto p = center + h * side;
        auto s = u * side;
        quad(p - s - v, p + s - v, p + s + v, p - s + v, tint);
      }
    }
  };
  // Axisymmetric walls, pots and foliage.
  auto ring = [&](vec3 base, float r, float top, float h, vec3 tint, int count = 24) {
    auto radial = [&](int i) {
      float a = 6.2831853f * i / count;
      return vec3(cosf(a), 0, sinf(a));
    };
    auto end = base + vec3(0, h, 0);
    for (int i = 0; i < count; ++i) {
      auto u = radial(i), v = radial(i + 1);
      quad(base + v * r, base + u * r, end + u * top, end + v * top, tint);
      quad(end, end + v * top, end + u * top, end + u * top, tint);
    }
  };
  auto tree = [&](float x, float z, float h) {
    ring({x, 0, z}, .26f, .34f, .46f, terracotta);
    ring({x, .42f, z}, .36f, .36f, .09f, clay);
    ring({x, .51f, z}, .22f, .36f, h * .32f, jade, 10);
    ring({x, .51f + .32f * h, z}, .36f, .16f, h * .51f, jade * 1.06f, 10);
    ring({x, .51f + .83f * h, z}, .16f, .015f, h * .17f, jade * 1.15f, 10);
  };
  box({0, -.66f, 0}, {60, .2f, 60}, {.47f, .41f, .365f});
  box({0, -.32f, 0}, {9.6f, .48f, 7.6f}, sand);
  box({0, -.09f, 0}, {9.75f, .16f, 7.75f}, chalk);
  for (int i = -6; i < 6; ++i)
    for (int j = -5; j < 5; ++j)
      box({(i + .5f) * .8f, -.01f, (j + .5f) * .76f}, {.784f, .02f, .744f},
          chalk * (.87f + .02f * ((i * 31 + j * 13 + 300) % 5)));

  // A portico with three open semicircular arches.
  for (int i = 0; i < 4; ++i) {
    float x = -2.1f + 1.7f * i;
    box({x, 1.41f, -1.62f}, {.3f, 2.82f, .6f}, apricot);
    box({x, .15f, -1.62f}, {.44f, .3f, .74f}, clay);
    box({x, 1.61f, -1.62f}, {.42f, .13f, .7f}, chalk);
    if (i == 3)
      break;
    auto arc = [&](int j) {
      float a = 3.14159265f * j / 32;
      return vec3(x + .85f - .7f * cosf(a), 1.68f + .7f * sinf(a), -1.32f);
    };
    vec3 dz(0, 0, -.6f);
    for (int j = 0; j < 32; ++j) {
      auto a = arc(j), b = arc(j + 1);
      vec3 c(b.x, 2.82f, b.z), d(a.x, 2.82f, a.z);
      quad(a, b, c, d, apricot);
      quad(b + dz, a + dz, d + dz, c + dz, apricot);
      quad(b, a, a + dz, b + dz, apricot);
    }
  }
  box({.45f, 2.85f, -1.62f}, {5.58f, .15f, .82f}, clay);
  box({.45f, 2.975f, -1.62f}, {5.68f, .1f, .88f}, chalk);

  // Domed tower and small inset shutters.
  box({-3.15f, 2.03f, -2.06f}, {2.1f, 4.06f, 2.22f}, clay);
  box({-3.15f, 3.94f, -2.06f}, {2.22f, .12f, 2.34f}, terracotta);
  box({-3.15f, 4.09f, -2.06f}, {2.34f, .18f, 2.46f}, chalk);
  ring({-3.15f, 4.18f, -2.06f}, .89f, .89f, .17f, sand, 48);
  for (int i = 0; i < 14; ++i) {
    float a = 1.57f * i / 14, b = 1.57f * (i + 1) / 14;
    ring({-3.15f, 4.35f + .92f * sinf(a), -2.06f}, .89f * cosf(a), .89f * cosf(b),
         .92f * (sinf(b) - sinf(a)), jade, 48);
  }
  ring({-3.15f, 5.26f, -2.06f}, .07f, .012f, .28f, sand);
  for (float x : {-3.46f, -2.84f}) {
    box({x, 3.12f, -.94f}, {.29f, .82f, .06f}, terracotta);
    box({x, 3.12f, -.9f}, {.21f, .72f, .04f}, jade * .35f);
    box({x, 2.71f, -.89f}, {.39f, .085f, .15f}, chalk);
  }
  for (int i = 0; i < 9; ++i) {
    float h = .19f * (9 - i);
    box({-3.17f, h / 2, -.78f + .34f * i}, {1.84f, h, .341f}, sand);
    box({-3.17f, h, -.78f + .34f * i}, {1.87f, .046f, .36f}, chalk);
  }
  box({-3.16f, 2.06f, -.933f}, {.96f, 1.02f, .07f}, jade);
  box({-3.16f, 2.59f, -.83f}, {1.15f, .1f, .39f}, apricot);
  // Sunken turquoise mosaic water with an ivory lip.
  box({.34f, .09f, 1.42f}, {4.54f, .18f, 2.74f}, sand);
  for (float s : {-1.f, 1.f}) {
    box({.34f + s * 2.18f, .23f, 1.42f}, {.24f, .15f, 2.84f}, chalk);
    box({.34f, .23f, 1.42f + s * 1.3f}, {4.12f, .15f, .24f}, chalk);
  }
  for (int i = 0; i < 64; ++i)
    for (int j = 0; j < 36; ++j) {
      float x = -1.72f + i * 4.12f / 64, z = .24f + j * 2.36f / 36;
      float wave = sinf(i * .43f + sinf(j * 1.37f)) + sinf(j * 1.13f + i * .23f);
      vec3 water = vec3(.018f, .51f, .51f) * (.95f + .12f * wave);
      if (wave > 1.87f)
        water += vec3(.36f);
      float x1 = -1.72f + (i + 1) * 4.12f / 64, z1 = .24f + (j + 1) * 2.36f / 36;
      quad({x, .215f, z}, {x, .215f, z1}, {x1, .215f, z1}, {x1, .215f, z}, water);
    }
  tree(3.78f, -2.5f, 3.6f);
  tree(3.94f, -1.12f, 2.3f);
  tree(3.58f, 2.45f, 1.65f);
  tree(-3.92f, 2.85f, 1.95f);
  tree(1.52f, -2.88f, 3.95f);
  std::ofstream out(argv[1], std::ios::binary);
  out.write(reinterpret_cast<const char*>(mesh.data()), mesh.size() * sizeof(Vertex));
  out.close();
  return out ? 0 : 1;
}
