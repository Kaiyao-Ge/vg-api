// A textured hall with 576 turning objects, eight materials, one shadow map and 96 lamps.
#include "setup.hpp"
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>

using glm::vec2, glm::vec3, glm::vec4, glm::mat4;

struct Surface {
  vec3 normal, tangent;
  vec2 uv;
  int material;
};
struct Instance {
  vec4 place;
  float angle;
  int material, unused[2]{};
};
struct Light {
  vec4 position, color;
};
struct Push {
  mat4 camera;
  vec4 eye;
};
struct Draw {
  uint32_t count, first, instances, firstInstance;
};

struct Geometry {
  std::vector<vec3> positions;
  std::vector<Surface> surfaces;
  std::vector<uint32_t> indices;

  uint32_t vertex(vec3 p, vec3 n, vec3 t, vec2 uv, int material = 0) {
    positions.push_back(p);
    surfaces.push_back({n, t, uv, material});
    return uint32_t(positions.size()) - 1;
  }
  // Counterclockwise seen from the side the normal points to.
  void triangle(uint32_t a, uint32_t b, uint32_t c) {
    const vec3 side = glm::cross(positions[b] - positions[a], positions[c] - positions[a]);
    if (glm::dot(side, surfaces[a].normal + surfaces[b].normal + surfaces[c].normal) < 0) std::swap(b, c);
    indices.insert(indices.end(), {a, b, c});
  }
  void box(vec3 center, vec3 size, int material) {
    for (int axis = 0; axis < 3; ++axis)
      for (float sign : {-1.0f, 1.0f}) {
        vec3 n(0), t(0);
        n[axis] = sign;
        t[axis == 0 ? 2 : 0] = 1;
        const vec3 b = glm::cross(n, t);
        const vec2 half = 0.5f * vec2(glm::dot(size, glm::abs(t)), glm::dot(size, glm::abs(b)));
        uint32_t corner[4];
        for (int i = 0; i < 4; ++i) {
          const vec2 at = half * vec2(i & 1 ? 1 : -1, i & 2 ? 1 : -1);
          corner[i] = vertex(center + 0.5f * size * n + at.x * t + at.y * b, n, t, 0.5f * (at + half), material);
        }
        triangle(corner[0], corner[1], corner[3]);
        triangle(corner[0], corner[3], corner[2]);
      }
  }
  // Rows of 48 x 24 quads. shape returns the position, normal and tangent at (u, v) in [0, 1].
  void grid(auto shape) {
    const uint32_t base = uint32_t(positions.size());
    for (int j = 0; j <= 24; ++j)
      for (int i = 0; i <= 48; ++i) {
        const vec2 at(i / 48.0f, j / 24.0f);
        auto [p, n, t] = shape(at.x * glm::two_pi<float>(), at.y);
        vertex(p, n, t, at * vec2(4, 2));
      }
    for (uint32_t j = 0; j < 24; ++j)
      for (uint32_t i = 0; i < 48; ++i) {
        const uint32_t a = base + j * 49 + i;
        if (glm::distance(positions[a], positions[a + 1]) > 1e-5f) triangle(a, a + 1, a + 50);
        if (glm::distance(positions[a + 49], positions[a + 50]) > 1e-5f) triangle(a, a + 50, a + 49);
      }
  }
};

struct Point {
  vec3 p, n, t;
};
Point torus(float u, float v) {
  v *= glm::two_pi<float>();
  const vec3 out(std::cos(u), 0, std::sin(u)), n = std::cos(v) * out + vec3(0, std::sin(v), 0);
  return {0.32f * out + 0.13f * n, n, {-std::sin(u), 0, std::cos(u)}};
}
Point sphere(float u, float v) {
  v = (v - 0.5f) * glm::pi<float>();
  const vec3 n(std::cos(v) * std::cos(u), std::sin(v), std::cos(v) * std::sin(u));
  return {0.42f * n, n, {-std::sin(u), 0, std::cos(u)}};
}

// Eight 512 x 512 materials: a pattern in [0, 1] chooses between two colors and gives the height.
constexpr int side = 512;

float hash(int x, int y, int k) {
  int a = (x * 157 + y * 311 + k * 71 + 17) % 1009;
  a = (a * a + x * 37 + y) % 1013;
  a = (a * a + y * 53 + k) % 1009;
  return a / 1008.0f;
}
float noise(int x, int y, int k) {
  float sum = 0, weight = 8.0f / 15;
  for (int cell = 64; cell >= 8; cell /= 2, weight /= 2) {
    const int n = side / cell, i = x / cell, j = y / cell;
    const vec2 f(x % cell / float(cell), y % cell / float(cell)), s = f * f * (3.0f - 2.0f * f);
    const float a = glm::mix(hash(i, j, k), hash((i + 1) % n, j, k), s.x);
    const float b = glm::mix(hash(i, (j + 1) % n, k), hash((i + 1) % n, (j + 1) % n, k), s.x);
    sum += weight * glm::mix(a, b, s.y);
  }
  return sum;
}
float bricks(int x, int y, int w, int h, int gap, int shift) {
  x = (x + y / h % 2 * shift) % side;
  return x % w < gap || y % h < gap ? 0.0f : 1.0f;
}
float pattern(int x, int y, int k, float rough) {
  switch (k) {
    case 0: return bricks(x, y, 128, 128, 6, 0) * (x / 128 % 2 == y / 128 % 2 ? 1.0f : 0.6f);
    case 1: return bricks(x, y, 128, 64, 8, 64);
    case 2: return bricks(x, y, 256, 64, 3, 96) * (0.6f + 0.4f * noise(x / 8, y, 9));
    case 3: return rough;
    case 4: return x % 32 < 16 ? 1.0f : 0.0f;
    case 5: return (x % 64 - 32) * (x % 64 - 32) + (y % 64 - 32) * (y % 64 - 32) < 400 ? 1.0f : 0.0f;
    case 6: return std::abs(std::sin(glm::two_pi<float>() * (x + y) / 256 + 8 * rough));
    default: return glm::smoothstep(0.45f, 0.55f, rough);
  }
}
struct Material {
  vec3 low, high;
  float gloss;
};
constexpr Material materials[8] = {
    {{0.30f, 0.30f, 0.32f}, {0.80f, 0.77f, 0.70f}, 0.6f},   // tiles
    {{0.60f, 0.58f, 0.54f}, {0.62f, 0.27f, 0.18f}, 0.15f},  // bricks
    {{0.25f, 0.14f, 0.07f}, {0.66f, 0.43f, 0.24f}, 0.35f},  // planks
    {{0.20f, 0.45f, 0.32f}, {0.35f, 0.75f, 0.50f}, 0.7f},   // green stone
    {{0.85f, 0.60f, 0.12f}, {0.10f, 0.10f, 0.12f}, 0.8f},   // warning stripes
    {{0.92f, 0.90f, 0.86f}, {0.12f, 0.28f, 0.70f}, 0.9f},   // dotted china
    {{0.28f, 0.27f, 0.32f}, {0.90f, 0.88f, 0.86f}, 0.85f},  // marble
    {{0.55f, 0.24f, 0.08f}, {0.52f, 0.55f, 0.58f}, 0.45f},  // rust
};

struct Texels {
  std::vector<uint8_t> albedo, normal;
};
Texels paint() {
  Texels result;
  auto put = [](std::vector<uint8_t>& to, vec4 c) {
    for (int i = 0; i < 4; ++i) to.push_back(uint8_t(std::floor(glm::clamp(c[i], 0.0f, 1.0f) * 255 + 0.5f)));
  };
  std::vector<float> height(side * side);
  for (int k = 0; k < 8; ++k) {
    for (int y = 0; y < side; ++y)
      for (int x = 0; x < side; ++x) {
        const float rough = noise(x, y, k), mask = pattern(x, y, k, rough);
        height[y * side + x] = 0.8f * mask + 0.4f * rough;
        put(result.albedo, vec4(glm::mix(materials[k].low, materials[k].high, mask) * (0.75f + 0.5f * rough),
                                materials[k].gloss));
      }
    auto at = [&](int x, int y) { return height[(y + side) % side * side + (x + side) % side]; };
    for (int y = 0; y < side; ++y)
      for (int x = 0; x < side; ++x) {
        const vec3 n(at(x - 1, y) - at(x + 1, y), at(x, y - 1) - at(x, y + 1), 1);
        put(result.normal, vec4(glm::normalize(n) * 0.5f + 0.5f, 1));
      }
  }
  return result;
}

void room(Gpu& gpu) {
  Geometry mesh;
  std::vector<Instance> instances;
  std::vector<Draw> draws;
  for (int kind = 0; kind < 2; ++kind) {
    const uint32_t first = uint32_t(mesh.indices.size());
    mesh.grid(kind ? sphere : torus);
    draws.push_back({uint32_t(mesh.indices.size()) - first, first, 288, uint32_t(instances.size())});
    for (int j = 0; j < 24; ++j)
      for (int i = 0; i < 24; ++i)
        if ((i + j) % 2 == kind)
          instances.push_back({{i - 11.5f, 0.9f + 0.5f * hash(i, j, 0), j - 11.5f, 1},
                               0.5f + 0.1f * ((i * 7 + j * 3) % 10), (i + 2 * j) % 8});
  }
  // The hall comes last, so the objects hide most of its floor before it is shaded.
  const uint32_t first = uint32_t(mesh.indices.size());
  mesh.box({0, -0.25f, 0}, {32, 0.5f, 32}, 0);
  mesh.box({0, 0.1f, 0}, {25, 0.2f, 25}, 2);
  for (float s : {-16.25f, 16.25f}) {
    mesh.box({s, 3.5f, 0}, {0.5f, 7, 33}, 1);
    mesh.box({0, 3.5f, s}, {32, 7, 0.5f}, 1);
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      if (i % 3 == 0 || j % 3 == 0) mesh.box({9 * i - 13.5f, 3.5f, 9 * j - 13.5f}, {1.2f, 7, 1.2f}, 6);
  draws.push_back({uint32_t(mesh.indices.size()) - first, first, 1, uint32_t(instances.size())});
  instances.push_back({{0, 0, 0, 1}, 0, 0});

  std::vector<vec4> lit(4);
  const vec3 toSun = glm::normalize(vec3(0.5f, 1, 0.35f));
  auto sun = glm::orthoRH_ZO(-22.0f, 22.0f, 22.0f, -22.0f, 1.0f, 60.0f) *
             glm::lookAtRH(30.0f * toSun, vec3(0), vec3(0, 1, 0));
  std::memcpy(lit.data(), &sun, sizeof sun);
  for (int k = 0; k < 96; ++k) {
    const vec3 phase = float(k % 12) / 12 + vec3(0, 1, 2) / 3.0f;
    lit.push_back({2.5f * (k % 12) - 13.75f, 2 + k % 3, 4 * (k / 12) - 14, 7});
    lit.push_back({2.0f * (0.5f + 0.5f * glm::cos(glm::two_pi<float>() * phase)), 0});
  }

  auto positions = gpu.upload(mesh.positions, Usage::eVertexBuffer);
  auto surfaces = gpu.upload(mesh.surfaces, Usage::eVertexBuffer);
  auto indices = gpu.upload(mesh.indices, Usage::eIndexBuffer);
  auto placed = gpu.upload(instances, Usage::eStorageBuffer);
  auto lights = gpu.upload(lit, Usage::eStorageBuffer);
  auto texels = paint();
  auto albedos = gpu.texture(side, 8, Format::eR8G8B8A8Srgb, texels.albedo);
  auto normals = gpu.texture(side, 8, Format::eR8G8B8A8Unorm, texels.normal);

  constexpr uint32_t shadowSize = 2048;
  constexpr auto depthFormat = Format::eD32Sfloat, colorFormat = Format::eR8G8B8A8Srgb;
  auto shadow = gpu.image({shadowSize, shadowSize, depthFormat,
                           ImageUsage::eDepthStencilAttachment | ImageUsage::eSampled});
  auto depth = gpu.image({width, height, depthFormat, ImageUsage::eDepthStencilAttachment |
                          ImageUsage::eTransientAttachment, 1, 1, Samples::e4});
  auto samples = gpu.image({width, height, colorFormat, ImageUsage::eColorAttachment |
                            ImageUsage::eTransientAttachment, 1, 1, Samples::e4});
  auto color = gpu.image({width, height, colorFormat, ImageUsage::eColorAttachment | ImageUsage::eTransferSrc});
  auto repeat = gpu.sampler(vk::Filter::eLinear, vk::SamplerAddressMode::eRepeat);
  auto nearest = gpu.sampler(vk::Filter::eNearest, vk::SamplerAddressMode::eClampToEdge);
  auto bindings = gpu.bind({Gpu::storage(placed), Gpu::storage(lights), Gpu::sampled(*shadow.view, *nearest),
                            Gpu::sampled(*albedos.view, *repeat), Gpu::sampled(*normals.view, *repeat)});

  std::vector<vk::VertexInputBindingDescription> streams{{0, sizeof(vec3)}, {1, sizeof(Surface)}};
  std::vector<vk::VertexInputAttributeDescription> attributes{
      {0, 0, Format::eR32G32B32Sfloat, 0},
      {1, 1, Format::eR32G32B32Sfloat, offsetof(Surface, normal)},
      {2, 1, Format::eR32G32B32Sfloat, offsetof(Surface, tangent)},
      {3, 1, Format::eR32G32Sfloat, offsetof(Surface, uv)},
      {4, 1, Format::eR32Sint, offsetof(Surface, material)}};
  auto cast = gpu.graphics({.vertex = "room.shadow.vert", .fragment = {}, .streams = {streams[0]},
                            .attributes = {attributes[0]}, .colors = {}, .depth = depthFormat}, bindings, sizeof(Push));
  auto shade = gpu.graphics({.vertex = "room.shade.vert", .fragment = "room.shade.frag", .streams = streams,
                             .attributes = attributes, .colors = {colorFormat}, .depth = depthFormat,
                             .samples = Samples::e4}, bindings, sizeof(Push));

  gpu.run([&](vk::CommandBuffer cmd, uint32_t frame, const Gpu::Mark& mark) {
    const float time = frame / 60.0f, turn = 0.4f + 0.1f * time;
    const vec3 eye(14.5f * std::cos(turn), 5, 14.5f * std::sin(turn));
    auto lens = glm::perspectiveRH_ZO(glm::radians(55.0f), float(width) / height, 0.1f, 60.0f);
    lens[1][1] = -lens[1][1];
    const Push push{lens * glm::lookAtRH(eye, vec3(0, 0.8f, 0), vec3(0, 1, 0)), vec4(eye, time)};
    auto draw = [&](const Pipeline& pipeline) {
      Gpu::use(cmd, vk::PipelineBindPoint::eGraphics, pipeline, bindings, push);
      cmd.bindVertexBuffers(0, {*positions.handle, *surfaces.handle}, {0, 0});
      cmd.bindIndexBuffer(*indices.handle, 0, vk::IndexType::eUint32);
      for (auto& d : draws) cmd.drawIndexed(d.count, d.instances, d.first, 0, d.firstInstance);
    };
    constexpr auto tests = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
    constexpr auto depthUse = Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite;

    sync(cmd, {barrier(shadow, Layout::eUndefined, Layout::eDepthAttachmentOptimal, Stage::eFragmentShader, {},
                       tests, depthUse),
               barrier(depth, Layout::eUndefined, Layout::eDepthAttachmentOptimal, tests,
                       Access::eDepthStencilAttachmentWrite, tests, depthUse),
               barrier(samples, Layout::eUndefined, Layout::eColorAttachmentOptimal, Stage::eColorAttachmentOutput,
                       Access::eColorAttachmentWrite, Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite),
               barrier(color, Layout::eUndefined, Layout::eColorAttachmentOptimal, Stage::eColorAttachmentOutput,
                       Access::eColorAttachmentWrite, Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite)});
    vk::RenderingAttachmentInfo z{.imageView = *shadow.view, .imageLayout = Layout::eDepthAttachmentOptimal,
                                  .loadOp = vk::AttachmentLoadOp::eClear, .storeOp = vk::AttachmentStoreOp::eStore,
                                  .clearValue = vk::ClearDepthStencilValue{1, 0}};
    Gpu::begin(cmd, shadowSize, shadowSize, {}, &z);
    draw(cast);
    cmd.endRendering();
    mark("shadow");

    sync(cmd, {barrier(shadow, Layout::eDepthAttachmentOptimal, Layout::eShaderReadOnlyOptimal, tests,
                       Access::eDepthStencilAttachmentWrite, Stage::eFragmentShader, Access::eShaderSampledRead)});
    z.imageView = *depth.view;
    z.storeOp = vk::AttachmentStoreOp::eDontCare;
    const vk::ClearColorValue sky{std::array{0.25f, 0.45f, 0.75f, 1.0f}};
    Gpu::begin(cmd, width, height,
               {{.imageView = *samples.view, .imageLayout = Layout::eColorAttachmentOptimal,
                 .resolveMode = vk::ResolveModeFlagBits::eAverage, .resolveImageView = *color.view,
                 .resolveImageLayout = Layout::eColorAttachmentOptimal, .loadOp = vk::AttachmentLoadOp::eClear,
                 .storeOp = vk::AttachmentStoreOp::eDontCare, .clearValue = sky}}, &z);
    draw(shade);
    cmd.endRendering();
    mark("shade");
  });
  gpu.save(color, Layout::eColorAttachmentOptimal);
}

int main(int argc, char** argv) {
  return guarded(argc, argv, room);
}
