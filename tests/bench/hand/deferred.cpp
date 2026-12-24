// A city at night: three surface images, occlusion, lighting and bloom in compute, then lamp markers on the result.
#include "setup.hpp"
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

using glm::vec2, glm::vec3, glm::vec4, glm::mat4;

struct Corner {
  vec3 position, normal;
};
struct Block {
  vec4 center, size;
};
struct Lamp {
  vec4 orbit, color;
};
struct Push {
  mat4 camera;
  vec4 eye, right, up, forward;
};

float hash(int x, int y, int k) {
  int a = (x * 157 + y * 311 + k * 71 + 17) % 1009;
  a = (a * a + x * 37 + y) % 1013;
  a = (a * a + y * 53 + k) % 1009;
  return a / 1008.0f;
}

void deferred(Gpu& gpu) {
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
  constexpr int side = 48;
  std::vector<Block> placed;
  for (int j = 0; j < side; ++j)
    for (int i = 0; i < side; ++i) {
      const float x = 2.5f * (i - 23.5f), z = 2.5f * (j - 23.5f), a = hash(i, j, 0), seed = 1 + i + side * j;
      const float wide = 1.1f + 0.7f * hash(i, j, 1), deep = 1.1f + 0.7f * hash(i, j, 2), tall = 0.8f + 7 * a * a * a;
      placed.push_back({{x, tall / 2, z, 0}, {wide, tall, deep, seed}});
      placed.push_back({{x, tall + 0.2f, z, 0}, {0.5f * wide, 0.4f, 0.4f * deep, seed}});
    }
  placed.push_back({{0, -0.5f, 0, 0}, {122, 1, 122, 0}});
  std::vector<Lamp> lit;
  for (int k = 0; k < 576; ++k) {
    const vec3 phase = hash(k, 0, 5) + vec3(0, 1, 2) / 3.0f;
    lit.push_back({{5.0f * (k % 24) - 57.5f, 0.6f + 2.5f * hash(k, 1, 5), 5.0f * (k / 24) - 57.5f, 2.4f * k},
                   {3.0f + 3.0f * glm::cos(glm::two_pi<float>() * phase), 0}});
  }

  auto cube = gpu.upload(corners, Usage::eVertexBuffer);
  auto indices = gpu.upload(order, Usage::eIndexBuffer);
  auto quad = gpu.upload(std::vector<vec2>{{-1, -1}, {1, -1}, {-1, 1}, {1, 1}}, Usage::eVertexBuffer);
  auto quadOrder = gpu.upload(std::vector<uint32_t>{0, 1, 2, 2, 1, 3}, Usage::eIndexBuffer);
  auto blocks = gpu.upload(placed, Usage::eStorageBuffer);
  auto lamps = gpu.upload(lit, Usage::eStorageBuffer);

  constexpr auto hdr = Format::eR16G16B16A16Sfloat, output = Format::eR8G8B8A8Srgb, depthFormat = Format::eD32Sfloat;
  constexpr auto drawn = ImageUsage::eColorAttachment | ImageUsage::eSampled;
  constexpr auto computed = ImageUsage::eStorage | ImageUsage::eSampled;
  auto surface = gpu.image({width, height, output, drawn});
  auto normal = gpu.image({width, height, hdr, drawn});
  auto glow = gpu.image({width, height, hdr, drawn});
  auto depth = gpu.image({width, height, depthFormat, ImageUsage::eDepthStencilAttachment | ImageUsage::eSampled});
  auto open = gpu.image({width, height, Format::eR32Sfloat, computed});
  auto color = gpu.image({width, height, hdr, computed});
  auto result = gpu.image({width, height, output, ImageUsage::eColorAttachment | ImageUsage::eTransferSrc});
  constexpr int levels = 5;
  Image bloom[levels];
  for (int i = 0; i < levels; ++i) bloom[i] = gpu.image({width >> (i + 1), height >> (i + 1), hdr, computed});

  // Images written by compute stay in the general layout.
  auto linear = gpu.sampler(vk::Filter::eLinear, vk::SamplerAddressMode::eClampToEdge);
  auto read = [&](const Image& image) { return Gpu::sampled(*image.view, *linear); };
  auto readComputed = [&](const Image& image) {
    auto binding = read(image);
    binding.image.imageLayout = Layout::eGeneral;
    return binding;
  };
  auto write = [](const Image& image) { return Gpu::storage(*image.view); };
  auto filling = gpu.bind({Gpu::storage(blocks)});
  auto occluding = gpu.bind({read(depth), read(normal), write(open)});
  auto lighting = gpu.bind({read(depth), read(surface), read(normal), read(glow), readComputed(open),
                            Gpu::storage(lamps), write(color)});
  auto showing = gpu.bind({readComputed(color), readComputed(bloom[0]), Gpu::storage(lamps)});
  Bindings down[levels], up[levels - 1];
  for (int i = 0; i < levels; ++i) {
    down[i] = gpu.bind({readComputed(i ? bloom[i - 1] : color), write(bloom[i])});
    if (i + 1 < levels) up[i] = gpu.bind({readComputed(bloom[i + 1]), write(bloom[i])});
  }

  using Factor = vk::BlendFactor;
  const std::vector<vk::VertexInputAttributeDescription> flat{{0, 0, Format::eR32G32Sfloat, 0}};
  auto fill = gpu.graphics({.vertex = "deferred.fill.vert", .fragment = "deferred.fill.frag",
                            .streams = {{0, sizeof(Corner)}},
                            .attributes = {{0, 0, Format::eR32G32B32Sfloat, 0},
                                           {1, 0, Format::eR32G32B32Sfloat, offsetof(Corner, normal)}},
                            .colors = {output, hdr, hdr}, .depth = depthFormat}, filling, sizeof(Push));
  auto occlude = gpu.compute("deferred.occlude.comp", occluding, sizeof(Push));
  auto light = gpu.compute("deferred.light.comp", lighting, sizeof(Push));
  auto shrink = gpu.compute("deferred.down.comp", down[0], sizeof(float));
  auto grow = gpu.compute("deferred.up.comp", up[0], sizeof(float));
  auto show = gpu.graphics({.vertex = "deferred.show.vert", .fragment = "deferred.show.frag", .streams = {},
                            .attributes = {}, .colors = {output}, .depth = depthFormat, .depthTest = false,
                            .cull = vk::CullModeFlagBits::eNone}, showing, sizeof(Push));
  auto marker = gpu.graphics({.vertex = "deferred.marks.vert", .fragment = "deferred.marks.frag",
                              .streams = {{0, sizeof(vec2)}}, .attributes = flat, .colors = {output},
                              .depth = depthFormat, .depthWrite = false, .cull = vk::CullModeFlagBits::eNone,
                              .blend = {{.blendEnable = true, .srcColorBlendFactor = Factor::eOne,
                                         .dstColorBlendFactor = Factor::eOneMinusSrcAlpha,
                                         .srcAlphaBlendFactor = Factor::eOne,
                                         .dstAlphaBlendFactor = Factor::eOneMinusSrcAlpha,
                                         .colorWriteMask = allChannels}}}, showing, sizeof(Push));

  gpu.run([&](vk::CommandBuffer cmd, uint32_t frame, const Gpu::Mark& mark) {
    using Point = vk::PipelineBindPoint;
    using Load = vk::AttachmentLoadOp;
    using Store = vk::AttachmentStoreOp;
    constexpr auto tests = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
    constexpr auto depthUse = Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite;
    constexpr auto wrote = Access::eColorAttachmentWrite;
    constexpr auto target = Layout::eColorAttachmentOptimal, input = Layout::eShaderReadOnlyOptimal;
    auto groups = [](uint32_t n) { return (n + 7) / 8; };
    auto computed = [&](vk::PipelineStageFlags2 reader) {
      sync(cmd, {}, {{.srcStageMask = Stage::eComputeShader, .srcAccessMask = Access::eShaderStorageWrite,
                      .dstStageMask = reader,
                      .dstAccessMask = Access::eShaderSampledRead | Access::eShaderStorageRead}});
    };
    auto fresh = [](const Image& image, vk::PipelineStageFlags2 reader) {
      return barrier(image, Layout::eUndefined, Layout::eGeneral, reader, {}, Stage::eComputeShader,
                     Access::eShaderStorageWrite);
    };

    const float time = frame / 60.0f, turn = 0.6f + 0.05f * time, tangent = std::tan(glm::radians(25.0f));
    const vec3 eye(30 * std::cos(turn), 13, 30 * std::sin(turn)), at(0, 1, 0);
    const vec3 forward = glm::normalize(at - eye), right = glm::normalize(glm::cross(forward, vec3(0, 1, 0)));
    auto lens = glm::perspectiveRH_ZO(glm::radians(50.0f), float(width) / height, 0.1f, 150.0f);
    lens[1][1] = -lens[1][1];
    const Push push{lens * glm::lookAtRH(eye, at, vec3(0, 1, 0)), vec4(eye, time),
                    vec4(right * tangent * float(width) / float(height), 0),
                    vec4(-tangent * glm::cross(right, forward), 0), vec4(forward, 0)};

    auto canvas = [&](const Image& image) {
      return barrier(image, Layout::eUndefined, target, Stage::eComputeShader, {},
                     Stage::eColorAttachmentOutput, wrote);
    };
    sync(cmd, {canvas(surface), canvas(normal), canvas(glow),
               barrier(depth, Layout::eUndefined, Layout::eDepthAttachmentOptimal, tests,
                       Access::eDepthStencilAttachmentWrite, tests, depthUse)});
    vk::RenderingAttachmentInfo z{.imageView = *depth.view, .imageLayout = Layout::eDepthAttachmentOptimal,
                                  .loadOp = Load::eClear, .storeOp = Store::eStore,
                                  .clearValue = vk::ClearDepthStencilValue{1, 0}};
    auto whole = [&](const Image& image) {
      return vk::RenderingAttachmentInfo{.imageView = *image.view, .imageLayout = target, .loadOp = Load::eDontCare,
                                         .storeOp = Store::eStore};
    };
    // Pixels without geometry are recognized by their depth, so the colors need no clear.
    Gpu::begin(cmd, width, height, {whole(surface), whole(normal), whole(glow)}, &z);
    Gpu::use(cmd, Point::eGraphics, fill, filling, push);
    cmd.bindVertexBuffers(0, *cube.handle, {0});
    cmd.bindIndexBuffer(*indices.handle, 0, vk::IndexType::eUint32);
    cmd.drawIndexed(36, uint32_t(placed.size()), 0, 0, 0);
    cmd.endRendering();
    mark("fill");

    auto filled = [&](const Image& image) {
      return barrier(image, target, input, Stage::eColorAttachmentOutput, wrote, Stage::eComputeShader,
                     Access::eShaderSampledRead);
    };
    sync(cmd, {filled(surface), filled(normal), filled(glow),
               barrier(depth, Layout::eDepthAttachmentOptimal, input, tests, Access::eDepthStencilAttachmentWrite,
                       Stage::eComputeShader, Access::eShaderSampledRead),
               fresh(open, Stage::eComputeShader), fresh(color, Stage::eFragmentShader)});
    Gpu::use(cmd, Point::eCompute, occlude, occluding, push);
    cmd.dispatch(groups(width), groups(height), 1);
    mark("occlude");

    computed(Stage::eComputeShader);
    Gpu::use(cmd, Point::eCompute, light, lighting, push);
    cmd.dispatch(groups(width), groups(height), 1);
    mark("light");

    sync(cmd, {fresh(bloom[0], Stage::eFragmentShader), fresh(bloom[1], Stage::eComputeShader),
               fresh(bloom[2], Stage::eComputeShader), fresh(bloom[3], Stage::eComputeShader),
               fresh(bloom[4], Stage::eComputeShader)});
    for (int i = 0; i < levels; ++i) {
      computed(Stage::eComputeShader);
      Gpu::use(cmd, Point::eCompute, shrink, down[i], i ? 0.0f : 1.0f);
      cmd.dispatch(groups(width >> (i + 1)), groups(height >> (i + 1)), 1);
    }
    for (int i = levels - 2; i >= 0; --i) {
      computed(Stage::eComputeShader);
      Gpu::use(cmd, Point::eCompute, grow, up[i], 0.0f);
      cmd.dispatch(groups(width >> (i + 1)), groups(height >> (i + 1)), 1);
    }
    mark("bloom");

    computed(Stage::eFragmentShader);
    sync(cmd, {barrier(depth, input, Layout::eDepthAttachmentOptimal, Stage::eComputeShader, {}, tests, depthUse),
               barrier(result, Layout::eUndefined, target, Stage::eColorAttachmentOutput, wrote,
                       Stage::eColorAttachmentOutput, wrote | Access::eColorAttachmentRead)});
    z.loadOp = Load::eLoad;
    z.storeOp = Store::eDontCare;
    Gpu::begin(cmd, width, height, {whole(result)}, &z);
    Gpu::use(cmd, Point::eGraphics, show, showing, push);
    cmd.draw(3, 1, 0, 0);
    mark("show");
    Gpu::use(cmd, Point::eGraphics, marker, showing, push);
    cmd.bindVertexBuffers(0, *quad.handle, {0});
    cmd.bindIndexBuffer(*quadOrder.handle, 0, vk::IndexType::eUint32);
    cmd.drawIndexed(6, uint32_t(lit.size()), 0, 0, 0);
    cmd.endRendering();
    mark("marks");
  });
  gpu.save(result, Layout::eColorAttachmentOptimal);
}

int main(int argc, char** argv) {
  return guarded(argc, argv, deferred);
}
