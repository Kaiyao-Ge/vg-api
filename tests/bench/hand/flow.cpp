// Waves on an image and 1048576 glowing motes in a buffer, drawn in the same frame and blended with the last one.
#include "setup.hpp"
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

using glm::vec2, glm::vec3, glm::vec4, glm::mat4;

constexpr uint32_t cells = 2048, quads = 512, motes = 1024 * 1024, steps = 16;

struct Mote {
  vec2 at, speed;
};
struct Push {
  mat4 camera;
  vec4 eye;
  int tick, first;
};

void flow(Gpu& gpu) {
  std::vector<vec2> points;
  std::vector<uint32_t> order;
  for (uint32_t j = 0; j <= quads; ++j)
    for (uint32_t i = 0; i <= quads; ++i) points.push_back(vec2(i, j) * (16.0f / quads) - 8.0f);
  for (uint32_t j = 0; j < quads; ++j)
    for (uint32_t i = 0; i < quads; ++i) {
      const uint32_t a = j * (quads + 1) + i, b = a + quads + 1;
      order.insert(order.end(), {a, b, a + 1, a + 1, b, b + 1});
    }
  std::vector<Mote> placed;
  for (uint32_t i = 0; i < motes; ++i)
    placed.push_back({(vec2(i % 1024, i / 1024) + 0.5f) * (15.0f / 1024) - 7.5f, {}});

  auto positions = gpu.upload(points, Usage::eVertexBuffer);
  auto indices = gpu.upload(order, Usage::eIndexBuffer);
  auto corners = gpu.upload(std::vector<vec2>{{-1, -1}, {1, -1}, {-1, 1}, {1, 1}}, Usage::eVertexBuffer);
  auto corner = gpu.upload(std::vector<uint32_t>{0, 1, 2, 2, 1, 3}, Usage::eIndexBuffer);
  auto moving = gpu.upload(placed, Usage::eStorageBuffer);
  auto speeds = gpu.upload(std::vector<float>(cells * cells), Usage::eStorageBuffer);

  constexpr auto hdr = Format::eR16G16B16A16Sfloat, depthFormat = Format::eD32Sfloat, output = Format::eR8G8B8A8Srgb;
  constexpr auto drawn = ImageUsage::eColorAttachment | ImageUsage::eSampled;
  Image heights[2], histories[2];
  for (auto& h : heights)
    h = gpu.image({cells, cells, Format::eR32Sfloat,
                   ImageUsage::eStorage | ImageUsage::eSampled | ImageUsage::eTransferDst});
  for (auto& h : histories) h = gpu.image({width, height, hdr, drawn});
  auto scene = gpu.image({width, height, hdr, drawn});
  auto depth = gpu.image({width, height, depthFormat, ImageUsage::eDepthStencilAttachment});
  auto color = gpu.image({width, height, output, ImageUsage::eColorAttachment | ImageUsage::eTransferSrc});
  gpu.once([&](vk::CommandBuffer cmd) {
    sync(cmd, {barrier(heights[0], Layout::eUndefined, Layout::eTransferDstOptimal, Stage::eNone, {},
                       Stage::eTransfer, Access::eTransferWrite)});
    cmd.clearColorImage(*heights[0].handle, Layout::eTransferDstOptimal, vk::ClearColorValue{}, heights[0].range);
    sync(cmd, {barrier(heights[0], Layout::eTransferDstOptimal, Layout::eShaderReadOnlyOptimal, Stage::eTransfer,
                       Access::eTransferWrite, Stage::eComputeShader, {}),
               barrier(histories[1], Layout::eUndefined, Layout::eShaderReadOnlyOptimal, Stage::eNone, {},
                       Stage::eFragmentShader, {})});
  });

  // Set i reads version i of the heights, or writes version i of the history.
  auto linear = gpu.sampler(vk::Filter::eLinear, vk::SamplerAddressMode::eClampToEdge);
  Bindings waving[2], showing[2];
  for (int i = 0; i < 2; ++i) {
    waving[i] = gpu.bind({Gpu::storage(*heights[i].view), Gpu::storage(*heights[1 - i].view), Gpu::storage(speeds)});
    showing[i] = gpu.bind({Gpu::storage(moving), Gpu::sampled(*heights[0].view, *linear),
                           Gpu::sampled(*scene.view, *linear), Gpu::sampled(*histories[1 - i].view, *linear)});
  }
  auto wave = gpu.compute("flow.waves.comp", waving[0], sizeof(Push));
  auto move = gpu.compute("flow.motes.comp", showing[0], sizeof(Push));
  const std::vector<vk::VertexInputBindingDescription> streams{{0, sizeof(vec2)}};
  const std::vector<vk::VertexInputAttributeDescription> attributes{{0, 0, Format::eR32G32Sfloat, 0}};
  auto water = gpu.graphics({.vertex = "flow.water.vert", .fragment = "flow.water.frag", .streams = streams,
                             .attributes = attributes, .colors = {hdr}, .depth = depthFormat},
                            showing[0], sizeof(Push));
  using Factor = vk::BlendFactor;
  auto glow = gpu.graphics({.vertex = "flow.motes.vert", .fragment = "flow.motes.frag", .streams = streams,
                            .attributes = attributes, .colors = {hdr}, .depth = depthFormat, .depthWrite = false,
                            .cull = vk::CullModeFlagBits::eNone,
                            .blend = {{.blendEnable = true, .srcColorBlendFactor = Factor::eOne,
                                       .dstColorBlendFactor = Factor::eOne, .srcAlphaBlendFactor = Factor::eOne,
                                       .dstAlphaBlendFactor = Factor::eOne, .colorWriteMask = allChannels}}},
                           showing[0], sizeof(Push));
  auto show = gpu.graphics({.vertex = "flow.show.vert", .fragment = "flow.show.frag", .streams = {}, .attributes = {},
                            .colors = {hdr, output}, .depthTest = false,
                            .cull = vk::CullModeFlagBits::eNone}, showing[0], sizeof(Push));

  const vec3 eye(0, 5.5f, 11);
  auto lens = glm::perspectiveRH_ZO(glm::radians(45.0f), float(width) / height, 0.1f, 60.0f);
  lens[1][1] = -lens[1][1];
  Push push{lens * glm::lookAtRH(eye, vec3(0, -0.6f, 0), vec3(0, 1, 0)), vec4(eye, 0), 0, 1};

  gpu.run([&](vk::CommandBuffer cmd, uint32_t frame, const Gpu::Mark& mark) {
    using Point = vk::PipelineBindPoint;
    constexpr auto tests = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
    constexpr auto depthUse = Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite;
    constexpr auto storageUse = Access::eShaderStorageRead | Access::eShaderStorageWrite;
    constexpr auto drawing = Stage::eVertexShader | Stage::eFragmentShader;
    const vk::MemoryBarrier2 stepped{.srcStageMask = Stage::eComputeShader,
                                     .srcAccessMask = Access::eShaderStorageWrite,
                                     .dstStageMask = Stage::eComputeShader, .dstAccessMask = storageUse};
    const uint32_t now = frame % 2;
    push.first = frame == 0;

    // The last frame drew the motes and the heights.
    sync(cmd, {barrier(heights[0], Layout::eShaderReadOnlyOptimal, Layout::eGeneral,
                       drawing | Stage::eComputeShader, {}, Stage::eComputeShader, storageUse),
               barrier(heights[1], Layout::eUndefined, Layout::eGeneral, Stage::eComputeShader, {},
                       Stage::eComputeShader, Access::eShaderStorageWrite)}, {stepped});
    for (uint32_t i = 0; i < steps; ++i) {
      push.tick = int(frame * steps + i);
      Gpu::use(cmd, Point::eCompute, wave, waving[i % 2], push);
      cmd.dispatch(cells / 16, cells / 16, 1);
      if (i + 1 < steps) sync(cmd, {}, {stepped});
    }
    mark("waves");

    sync(cmd, {barrier(heights[0], Layout::eGeneral, Layout::eShaderReadOnlyOptimal, Stage::eComputeShader,
                       Access::eShaderStorageWrite, Stage::eComputeShader | drawing, Access::eShaderSampledRead)});
    Gpu::use(cmd, Point::eCompute, move, showing[now], push);
    cmd.dispatch(motes / 256, 1, 1);
    mark("motes");

    sync(cmd, {barrier(scene, Layout::eUndefined, Layout::eColorAttachmentOptimal, Stage::eFragmentShader, {},
                       Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite | Access::eColorAttachmentRead),
               barrier(depth, Layout::eUndefined, Layout::eDepthAttachmentOptimal, tests,
                       Access::eDepthStencilAttachmentWrite, tests, depthUse)},
         {{.srcStageMask = Stage::eComputeShader, .srcAccessMask = Access::eShaderStorageWrite,
           .dstStageMask = Stage::eVertexShader, .dstAccessMask = Access::eShaderStorageRead}});
    vk::RenderingAttachmentInfo z{.imageView = *depth.view, .imageLayout = Layout::eDepthAttachmentOptimal,
                                  .loadOp = vk::AttachmentLoadOp::eClear, .storeOp = vk::AttachmentStoreOp::eDontCare,
                                  .clearValue = vk::ClearDepthStencilValue{1, 0}};
    const vk::ClearColorValue night{std::array{0.012f, 0.014f, 0.03f, 1.0f}};
    Gpu::begin(cmd, width, height, {{.imageView = *scene.view, .imageLayout = Layout::eColorAttachmentOptimal,
                                     .loadOp = vk::AttachmentLoadOp::eClear, .storeOp = vk::AttachmentStoreOp::eStore,
                                     .clearValue = night}}, &z);
    Gpu::use(cmd, Point::eGraphics, water, showing[now], push);
    cmd.bindVertexBuffers(0, *positions.handle, {0});
    cmd.bindIndexBuffer(*indices.handle, 0, vk::IndexType::eUint32);
    cmd.drawIndexed(uint32_t(order.size()), 1, 0, 0, 0);
    mark("water");
    Gpu::use(cmd, Point::eGraphics, glow, showing[now], push);
    cmd.bindVertexBuffers(0, *corners.handle, {0});
    cmd.bindIndexBuffer(*corner.handle, 0, vk::IndexType::eUint32);
    cmd.drawIndexed(6, motes, 0, 0, 0);
    cmd.endRendering();
    mark("glow");

    constexpr auto wrote = Access::eColorAttachmentWrite;
    sync(cmd, {barrier(scene, Layout::eColorAttachmentOptimal, Layout::eShaderReadOnlyOptimal,
                       Stage::eColorAttachmentOutput, wrote, Stage::eFragmentShader, Access::eShaderSampledRead),
               barrier(histories[now], Layout::eUndefined, Layout::eColorAttachmentOptimal, Stage::eFragmentShader, {},
                       Stage::eColorAttachmentOutput, wrote),
               barrier(color, Layout::eUndefined, Layout::eColorAttachmentOptimal, Stage::eColorAttachmentOutput, wrote,
                       Stage::eColorAttachmentOutput, wrote)});
    vk::RenderingAttachmentInfo whole{.imageView = *histories[now].view, .imageLayout = Layout::eColorAttachmentOptimal,
                                      .loadOp = vk::AttachmentLoadOp::eDontCare,
                                      .storeOp = vk::AttachmentStoreOp::eStore};
    auto shown = whole;
    shown.imageView = *color.view;
    Gpu::begin(cmd, width, height, {whole, shown});
    Gpu::use(cmd, Point::eGraphics, show, showing[now], push);
    cmd.draw(3, 1, 0, 0);
    cmd.endRendering();
    sync(cmd, {barrier(histories[now], Layout::eColorAttachmentOptimal, Layout::eShaderReadOnlyOptimal,
                       Stage::eColorAttachmentOutput, wrote, Stage::eFragmentShader, Access::eShaderSampledRead)});
    mark("show");
  });
  gpu.save(color, Layout::eColorAttachmentOptimal);
}

int main(int argc, char** argv) {
  return guarded(argc, argv, flow);
}
