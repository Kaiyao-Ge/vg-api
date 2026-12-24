// 102400 puffs of smoke blended in buffer order, 40960 additive sparks, then text without depth.
#include "setup.hpp"
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

using glm::vec2, glm::vec3, glm::vec4, glm::mat4;

constexpr uint32_t puffs = 102400, sparkCount = 40960;

struct Corner {
  vec3 position, normal;
};
struct Block {
  vec4 center, size;
};
struct Letter {
  vec2 at;
  float size;
  int glyph;
};
struct Push {
  mat4 camera;
  vec4 right, up;
  float time;
};

float hash(int x, int y, int k) {
  int a = (x * 157 + y * 311 + k * 71 + 17) % 1009;
  a = (a * a + x * 37 + y) % 1013;
  a = (a * a + y * 53 + k) % 1009;
  return a / 1008.0f;
}

// 0 to 9 and A to Z, 5 x 7 dots each. The highest of the 35 bits is the top left dot.
constexpr uint64_t font[36] = {
    0x3a33ae62e, 0x11842108e, 0x3a211111f, 0x7c441062e, 0x08ca97c42, 0x7e1e0862e, 0x1910f462e, 0x7c2222108,
    0x3a317462e, 0x3a317844c, 0x3a31fc631, 0x7a31f463e, 0x3a308422e, 0x7a318c63e, 0x7e10f421f, 0x7e10f4210,
    0x3a30bc62f, 0x4631fc631, 0x38842108e, 0x1c4210a4c, 0x4654c5251, 0x42108421f, 0x4775ac631, 0x47359c631,
    0x3a318c62e, 0x7a31f4210, 0x3a318d64d, 0x7a31f5251, 0x3e107043e, 0x7c8421084, 0x46318c62e, 0x46318c544,
    0x4631ad771, 0x462a22a31, 0x462a21084, 0x7c222221f,
};

// 8 x 8 cells of 64 x 64 texels. A dot covers 8 x 8 texels, and the first one starts at (12, 4).
std::vector<uint8_t> drawGlyphs() {
  std::vector<uint8_t> texels;
  for (int y = 0; y < 512; ++y)
    for (int x = 0; x < 512; ++x) {
      const int glyph = y / 64 * 8 + x / 64;
      auto dot = [&](int i, int j) {
        return glyph < 36 && i >= 0 && i < 5 && j >= 0 && j < 7 ? float(font[glyph] >> (34 - 5 * j - i) & 1) : 0.0f;
      };
      const vec2 p = (vec2(x % 64, y % 64) + 0.5f - vec2(12, 4)) / 8.0f - 0.5f, base = glm::floor(p), f = p - base;
      const int i = int(base.x), j = int(base.y);
      const float ink = glm::mix(glm::mix(dot(i, j), dot(i + 1, j), f.x),
                                 glm::mix(dot(i, j + 1), dot(i + 1, j + 1), f.x), f.y);
      texels.insert(texels.end(), 4, uint8_t(glm::smoothstep(0.3f, 0.6f, ink) * 255 + 0.5f));
    }
  return texels;
}

void sparks(Gpu& gpu) {
  std::vector<Corner> corners;
  std::vector<uint32_t> order;
  for (int face = 0; face < 6; ++face) {
    vec3 n(0), t(0);
    n[face / 2] = face % 2 ? 1 : -1;
    t[(face / 2 + 1) % 3] = 1;
    const vec3 b = glm::cross(n, t);
    const uint32_t a = uint32_t(corners.size());
    for (vec3 p : {n - t - b, n + t - b, n - t + b, n + t + b}) corners.push_back({0.5f * p, n});
    order.insert(order.end(), {a, a + 1, a + 2, a + 2, a + 1, a + 3});
  }
  std::vector<Block> placed;
  for (int i = 0; i < 5; ++i) placed.push_back({{2.6f * i - 5.2f, 0.5f, i % 2 ? -1.5f : 0, 0}, {0.9f, 1, 0.9f, 0}});
  for (int i = 0; i < 4; ++i) placed.push_back({{2.6f * i - 3.9f, 1.5f, 1, 0}, {0.3f, 3, 0.3f, 0}});
  placed.push_back({{0, -0.5f, 0, 0}, {40, 1, 40, 0}});
  std::vector<vec4> random;
  for (int i = 0; i < int(puffs); ++i) {
    const int x = i % 1000, y = i / 1000;
    random.push_back({hash(x, y, 0), hash(x, y, 1), hash(x, y, 2), hash(x, y, 3)});
  }
  std::vector<Letter> text;
  auto write = [&](vec2 at, float size, const char* line) {
    for (; *line; ++line, at.x += 0.75f * size)
      if (*line != ' ') text.push_back({at, size, *line >= 'A' ? *line - 'A' + 10 : *line - '0'});
  };
  write({32, 24}, 96, "SPARKS");
  write({40, 124}, 32, "102400 PUFFS IN BUFFER ORDER");
  write({40, 160}, 32, "40960 SPARKS ADDED");
  write({40, 672}, 24, "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 TEXT IGNORES DEPTH");

  auto cube = gpu.upload(corners, Usage::eVertexBuffer);
  auto cubeOrder = gpu.upload(order, Usage::eIndexBuffer);
  auto quad = gpu.upload(std::vector<vec2>{{-1, -1}, {1, -1}, {-1, 1}, {1, 1}}, Usage::eVertexBuffer);
  auto quadOrder = gpu.upload(std::vector<uint32_t>{0, 1, 2, 2, 1, 3}, Usage::eIndexBuffer);
  auto seeds = gpu.upload(random, Usage::eStorageBuffer);
  auto blocks = gpu.upload(placed, Usage::eStorageBuffer);
  auto letters = gpu.upload(text, Usage::eStorageBuffer);
  auto glyphs = gpu.texture(512, 1, Format::eR8G8B8A8Unorm, drawGlyphs());
  constexpr auto depthFormat = Format::eD32Sfloat, output = Format::eR8G8B8A8Srgb;
  auto depth = gpu.image({width, height, depthFormat, ImageUsage::eDepthStencilAttachment});
  auto color = gpu.image({width, height, output, ImageUsage::eColorAttachment | ImageUsage::eTransferSrc});
  auto linear = gpu.sampler(vk::Filter::eLinear, vk::SamplerAddressMode::eClampToEdge);
  auto bindings = gpu.bind({Gpu::storage(seeds), Gpu::storage(blocks), Gpu::storage(letters),
                            Gpu::sampled(*glyphs.view, *linear)});

  auto solid = gpu.graphics({.vertex = "sparks.solid.vert", .fragment = "sparks.solid.frag",
                             .streams = {{0, sizeof(Corner)}},
                             .attributes = {{0, 0, Format::eR32G32B32Sfloat, 0},
                                            {1, 0, Format::eR32G32B32Sfloat, offsetof(Corner, normal)}},
                             .colors = {output}, .depth = depthFormat}, bindings, sizeof(Push));
  using Factor = vk::BlendFactor;
  auto quads = [&](const char* vertex, const char* fragment, Factor under, bool tested) {
    return gpu.graphics({.vertex = vertex, .fragment = fragment, .streams = {{0, sizeof(vec2)}},
                         .attributes = {{0, 0, Format::eR32G32Sfloat, 0}}, .colors = {output}, .depth = depthFormat,
                         .depthTest = tested, .depthWrite = false, .cull = vk::CullModeFlagBits::eNone,
                         .blend = {{.blendEnable = true, .srcColorBlendFactor = Factor::eOne,
                                    .dstColorBlendFactor = under, .srcAlphaBlendFactor = Factor::eOne,
                                    .dstAlphaBlendFactor = under, .colorWriteMask = allChannels}}},
                        bindings, sizeof(Push));
  };
  auto smoke = quads("sparks.smoke.vert", "sparks.round.frag", Factor::eOneMinusSrcAlpha, true);
  auto spark = quads("sparks.spark.vert", "sparks.round.frag", Factor::eOne, true);
  auto letter = quads("sparks.text.vert", "sparks.text.frag", Factor::eOneMinusSrcAlpha, false);

  gpu.run([&](vk::CommandBuffer cmd, uint32_t frame, const Gpu::Mark& mark) {
    constexpr auto tests = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
    constexpr auto wrote = Access::eColorAttachmentWrite;
    const float time = frame / 60.0f, turn = 0.25f * std::sin(0.3f * time);
    const vec3 eye(11 * std::sin(turn), 3.2f, 11 * std::cos(turn)), at(0, 2.6f, 0);
    const vec3 right = glm::normalize(glm::cross(at - eye, vec3(0, 1, 0)));
    auto lens = glm::perspectiveRH_ZO(glm::radians(45.0f), float(width) / height, 0.1f, 60.0f);
    lens[1][1] = -lens[1][1];
    const Push push{lens * glm::lookAtRH(eye, at, vec3(0, 1, 0)), vec4(right, 0),
                    vec4(glm::normalize(glm::cross(right, at - eye)), 0), time};
    auto draw = [&](const Pipeline& pipeline, const Buffer& vertices, const Buffer& indices, uint32_t count,
                    uint32_t instances) {
      Gpu::use(cmd, vk::PipelineBindPoint::eGraphics, pipeline, bindings, push);
      cmd.bindVertexBuffers(0, *vertices.handle, {0});
      cmd.bindIndexBuffer(*indices.handle, 0, vk::IndexType::eUint32);
      cmd.drawIndexed(count, instances, 0, 0, 0);
    };

    sync(cmd, {barrier(depth, Layout::eUndefined, Layout::eDepthAttachmentOptimal, tests,
                       Access::eDepthStencilAttachmentWrite, tests,
                       Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite),
               barrier(color, Layout::eUndefined, Layout::eColorAttachmentOptimal, Stage::eColorAttachmentOutput, wrote,
                       Stage::eColorAttachmentOutput, wrote | Access::eColorAttachmentRead)});
    vk::RenderingAttachmentInfo z{.imageView = *depth.view, .imageLayout = Layout::eDepthAttachmentOptimal,
                                  .loadOp = vk::AttachmentLoadOp::eClear, .storeOp = vk::AttachmentStoreOp::eDontCare,
                                  .clearValue = vk::ClearDepthStencilValue{1, 0}};
    const vk::ClearColorValue night{std::array{0.01f, 0.013f, 0.03f, 1.0f}};
    Gpu::begin(cmd, width, height, {{.imageView = *color.view, .imageLayout = Layout::eColorAttachmentOptimal,
                                     .loadOp = vk::AttachmentLoadOp::eClear, .storeOp = vk::AttachmentStoreOp::eStore,
                                     .clearValue = night}}, &z);
    draw(solid, cube, cubeOrder, 36, uint32_t(placed.size()));
    mark("solid");
    draw(smoke, quad, quadOrder, 6, puffs);
    mark("smoke");
    draw(spark, quad, quadOrder, 6, sparkCount);
    mark("sparks");
    draw(letter, quad, quadOrder, 6, uint32_t(text.size()));
    cmd.endRendering();
    mark("text");
  });
  gpu.save(color, Layout::eColorAttachmentOptimal);
}

int main(int argc, char** argv) {
  return guarded(argc, argv, sparks);
}
