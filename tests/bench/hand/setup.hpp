// The Vulkan plumbing shared by the hand-written programs. Nothing here knows a scene.
#pragma once
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
#include <vulkan/vulkan.hpp>
#include <png.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using Stage = vk::PipelineStageFlagBits2;
using Access = vk::AccessFlagBits2;
using Layout = vk::ImageLayout;
using Format = vk::Format;
using Usage = vk::BufferUsageFlagBits;
using ImageUsage = vk::ImageUsageFlagBits;
using Samples = vk::SampleCountFlagBits;

constexpr uint32_t width = 1280, height = 720;

struct Options {
  std::string device = "RTX", out;
  uint32_t frames = 300;
  bool passes = false, validate = false, wait = false;

  Options(int argc, char** argv) : out(std::filesystem::path(argv[0]).stem().string() + ".png") {
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--passes") passes = true;
      else if (arg == "--validate") validate = true;
      else if (arg == "--wait") wait = true;
      else if (i + 1 == argc) throw std::runtime_error("Unknown option or missing value: " + arg);
      else if (arg == "--device") device = argv[++i];
      else if (arg == "--frames") frames = std::max(1, std::stoi(argv[++i]));
      else if (arg == "--out") out = argv[++i];
      else throw std::runtime_error("Unknown option: " + arg);
    }
  }
};

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer handle;
  vk::DeviceSize size;
};

struct Image {
  vk::UniqueDeviceMemory memory;
  vk::UniqueImage handle;
  vk::UniqueImageView view;
  vk::ImageSubresourceRange range;
};

struct ImageInfo {
  uint32_t w, h;
  Format format;
  vk::ImageUsageFlags usage;
  uint32_t mips = 1, layers = 1;
  Samples samples = Samples::e1;
  vk::ImageViewType view = vk::ImageViewType::e2D;
};

// One descriptor: a buffer, a storage image or a sampled image.
struct Binding {
  vk::DescriptorType type;
  vk::DescriptorBufferInfo buffer{};
  vk::DescriptorImageInfo image{};
};

struct Bindings {
  vk::UniqueDescriptorSetLayout layout;
  vk::UniqueDescriptorPool pool;
  vk::DescriptorSet set;
};

struct Pipeline {
  vk::UniquePipelineLayout layout;
  vk::UniquePipeline handle;
};

struct GraphicsInfo {
  std::string vertex, fragment;
  std::vector<vk::VertexInputBindingDescription> streams;
  std::vector<vk::VertexInputAttributeDescription> attributes;
  std::vector<Format> colors;
  Format depth = Format::eUndefined;
  bool depthTest = true, depthWrite = true;
  vk::CullModeFlags cull = vk::CullModeFlagBits::eBack;
  Samples samples = Samples::e1;
  std::vector<vk::PipelineColorBlendAttachmentState> blend{};
};

constexpr auto allChannels = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                             vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;

inline vk::ImageMemoryBarrier2 barrier(const Image& image, Layout from, Layout to, vk::PipelineStageFlags2 before,
                                       vk::AccessFlags2 written, vk::PipelineStageFlags2 after,
                                       vk::AccessFlags2 read) {
  return {.srcStageMask = before, .srcAccessMask = written, .dstStageMask = after, .dstAccessMask = read,
          .oldLayout = from, .newLayout = to, .image = *image.handle, .subresourceRange = image.range};
}

inline void sync(vk::CommandBuffer cmd, std::initializer_list<vk::ImageMemoryBarrier2> images,
                 std::initializer_list<vk::MemoryBarrier2> memory = {}) {
  cmd.pipelineBarrier2({.memoryBarrierCount = uint32_t(memory.size()), .pMemoryBarriers = memory.begin(),
                        .imageMemoryBarrierCount = uint32_t(images.size()), .pImageMemoryBarriers = images.begin()});
}

struct Gpu {
  Options options;
  vk::UniqueInstance instance;
  vk::PhysicalDevice physical;
  vk::UniqueDevice device;
  vk::Queue queue;
  vk::UniqueCommandPool pool;
  uint32_t family = 0, errors = 0;
  std::filesystem::path shaders;

  Gpu(int argc, char** argv) : options(argc, argv), shaders(std::filesystem::absolute(argv[0]).parent_path()) {
    vk::ApplicationInfo app{.apiVersion = VK_API_VERSION_1_3};
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* extensions[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME};
    auto enabled = vk::ValidationFeatureEnableEXT::eSynchronizationValidation;
    vk::ValidationFeaturesEXT checks{.enabledValidationFeatureCount = 1, .pEnabledValidationFeatures = &enabled};
    using Severity = vk::DebugUtilsMessageSeverityFlagBitsEXT;
    using Kind = vk::DebugUtilsMessageTypeFlagBitsEXT;
    vk::DebugUtilsMessengerCreateInfoEXT messenger{
        .pNext = &checks,
        .messageSeverity = Severity::eWarning | Severity::eError,
        .messageType = Kind::eValidation | Kind::ePerformance,
        .pfnUserCallback = report,
        .pUserData = &errors};
    const uint32_t on = options.validate;
    instance = vk::createInstanceUnique({.pNext = on ? &messenger : nullptr, .pApplicationInfo = &app,
                                         .enabledLayerCount = on, .ppEnabledLayerNames = &layer,
                                         .enabledExtensionCount = 2 * on, .ppEnabledExtensionNames = extensions});
    if (on) {
      auto create = PFN_vkCreateDebugUtilsMessengerEXT(instance->getProcAddr("vkCreateDebugUtilsMessengerEXT"));
      messenger.pNext = nullptr;
      VkDebugUtilsMessengerEXT handle;
      create(*instance, &static_cast<VkDebugUtilsMessengerCreateInfoEXT&>(messenger), nullptr, &handle);
      closeMessenger = [this, handle] {
        PFN_vkDestroyDebugUtilsMessengerEXT(instance->getProcAddr("vkDestroyDebugUtilsMessengerEXT"))(
            *instance, handle, nullptr);
      };
    }
    for (auto choice : instance->enumeratePhysicalDevices())
      if (!physical && std::string(choice.getProperties().deviceName.data()).find(options.device) != std::string::npos)
        physical = choice;
    if (!physical) throw std::runtime_error("No device matches " + options.device);
    std::printf("Vulkan: %s\n", physical.getProperties().deviceName.data());
    auto families = physical.getQueueFamilyProperties();
    auto both = vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute;
    while (family < families.size() && (families[family].queueFlags & both) != both) ++family;
    if (family == families.size()) throw std::runtime_error("No queue for graphics and compute");

    float priority = 1;
    vk::DeviceQueueCreateInfo queues{.queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    vk::PhysicalDeviceVulkan13Features f13{.synchronization2 = true, .dynamicRendering = true, .maintenance4 = true};
    vk::PhysicalDeviceVulkan12Features f12{.pNext = &f13, .hostQueryReset = true};
    device = physical.createDeviceUnique({.pNext = &f12, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queues});
    queue = device->getQueue(family, 0);
    pool = device->createCommandPoolUnique({.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                            .queueFamilyIndex = family});
  }
  ~Gpu() {
    device->waitIdle();
    if (closeMessenger) closeMessenger();
  }

  // Resources

  vk::UniqueDeviceMemory allocate(vk::MemoryRequirements need, vk::MemoryPropertyFlags flags) {
    auto types = physical.getMemoryProperties();
    for (uint32_t i = 0; i < types.memoryTypeCount; ++i)
      if (need.memoryTypeBits >> i & 1 && (types.memoryTypes[i].propertyFlags & flags) == flags)
        return device->allocateMemoryUnique({.allocationSize = need.size, .memoryTypeIndex = i});
    throw std::runtime_error("No matching memory type");
  }

  Buffer buffer(size_t size, vk::BufferUsageFlags usage,
                vk::MemoryPropertyFlags flags = vk::MemoryPropertyFlagBits::eDeviceLocal) {
    auto handle = device->createBufferUnique({.size = size, .usage = usage | Usage::eTransferDst});
    auto memory = allocate(device->getBufferMemoryRequirements(*handle), flags);
    device->bindBufferMemory(*handle, *memory, 0);
    return {std::move(memory), std::move(handle), size};
  }

  template <typename T> Buffer staging(const std::vector<T>& data) {
    using Memory = vk::MemoryPropertyFlagBits;
    auto result = buffer(data.size() * sizeof(T), Usage::eTransferSrc, Memory::eHostVisible | Memory::eHostCoherent);
    std::memcpy(device->mapMemory(*result.memory, 0, VK_WHOLE_SIZE), data.data(), result.size);
    device->unmapMemory(*result.memory);
    return result;
  }

  template <typename T> Buffer upload(const std::vector<T>& data, vk::BufferUsageFlags usage) {
    auto from = staging(data);
    auto result = buffer(from.size, usage);
    once([&](vk::CommandBuffer cmd) {
      cmd.copyBuffer(*from.handle, *result.handle, vk::BufferCopy{.size = from.size});
    });
    return result;
  }

  Image image(const ImageInfo& info) {
    auto handle = device->createImageUnique(
        {.imageType = vk::ImageType::e2D, .format = info.format, .extent = {info.w, info.h, 1},
         .mipLevels = info.mips, .arrayLayers = info.layers, .samples = info.samples, .usage = info.usage});
    auto memory = allocate(device->getImageMemoryRequirements(*handle), vk::MemoryPropertyFlagBits::eDeviceLocal);
    device->bindImageMemory(*handle, *memory, 0);
    auto aspect = info.format == Format::eD32Sfloat ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor;
    vk::ImageSubresourceRange range{aspect, 0, info.mips, 0, info.layers};
    auto view = device->createImageViewUnique(
        {.image = *handle, .viewType = info.view, .format = info.format, .subresourceRange = range});
    return {std::move(memory), std::move(handle), std::move(view), range};
  }

  // Fill level 0 of every layer with 8-bit texels, then average 2x2 texels in linear space per level.
  Image texture(uint32_t size, uint32_t layers, Format format, const std::vector<uint8_t>& texels) {
    uint32_t mips = 1;
    while (size >> mips) ++mips;
    auto result = image({size, size, format, ImageUsage::eSampled | ImageUsage::eTransferSrc | ImageUsage::eTransferDst,
                         mips, layers, Samples::e1, vk::ImageViewType::e2DArray});
    auto from = staging(texels);
    once([&](vk::CommandBuffer cmd) {
      auto level = [&](uint32_t i) {
        return vk::ImageSubresourceLayers{vk::ImageAspectFlagBits::eColor, i, 0, layers};
      };
      sync(cmd, {barrier(result, Layout::eUndefined, Layout::eTransferDstOptimal, Stage::eNone, {},
                         Stage::eTransfer, Access::eTransferWrite)});
      cmd.copyBufferToImage(*from.handle, *result.handle, Layout::eTransferDstOptimal,
                            vk::BufferImageCopy{.imageSubresource = level(0), .imageExtent = {size, size, 1}});
      for (uint32_t i = 1; i <= mips; ++i) {
        auto done = barrier(result, Layout::eTransferDstOptimal, Layout::eTransferSrcOptimal, Stage::eTransfer,
                            Access::eTransferWrite, Stage::eTransfer, Access::eTransferRead);
        done.subresourceRange.baseMipLevel = i - 1;
        done.subresourceRange.levelCount = 1;
        sync(cmd, {done});
        if (i == mips) break;
        auto corners = [&](uint32_t n) {
          return std::array{vk::Offset3D{}, vk::Offset3D{int(size >> n), int(size >> n), 1}};
        };
        cmd.blitImage(*result.handle, Layout::eTransferSrcOptimal, *result.handle, Layout::eTransferDstOptimal,
                      vk::ImageBlit{.srcSubresource = level(i - 1), .srcOffsets = corners(i - 1),
                                    .dstSubresource = level(i), .dstOffsets = corners(i)},
                      vk::Filter::eLinear);
      }
      sync(cmd, {barrier(result, Layout::eTransferSrcOptimal, Layout::eShaderReadOnlyOptimal, Stage::eTransfer, {},
                         Stage::eAllCommands, Access::eShaderSampledRead)});
    });
    return result;
  }

  vk::UniqueSampler sampler(vk::Filter filter, vk::SamplerAddressMode address) {
    return device->createSamplerUnique(
        {.magFilter = filter, .minFilter = filter, .mipmapMode = vk::SamplerMipmapMode::eLinear,
         .addressModeU = address, .addressModeV = address, .addressModeW = address, .maxLod = VK_LOD_CLAMP_NONE});
  }

  // Pipelines

  static Binding storage(const Buffer& b) {
    return {.type = vk::DescriptorType::eStorageBuffer, .buffer = {*b.handle, 0, VK_WHOLE_SIZE}};
  }
  static Binding storage(vk::ImageView view) {
    return {.type = vk::DescriptorType::eStorageImage, .image = {{}, view, Layout::eGeneral}};
  }
  static Binding sampled(vk::ImageView view, vk::Sampler sampler) {
    return {.type = vk::DescriptorType::eCombinedImageSampler, .image = {sampler, view,
        Layout::eShaderReadOnlyOptimal}};
  }

  Bindings bind(const std::vector<Binding>& items) {
    std::vector<vk::DescriptorSetLayoutBinding> slots;
    std::vector<vk::DescriptorPoolSize> sizes;
    for (auto& item : items) {
      slots.push_back({uint32_t(slots.size()), item.type, 1, vk::ShaderStageFlagBits::eAll});
      sizes.push_back({item.type, 1});
    }
    Bindings result;
    result.layout = device->createDescriptorSetLayoutUnique({.bindingCount = uint32_t(slots.size()),
                                                             .pBindings = slots.data()});
    result.pool = device->createDescriptorPoolUnique({.maxSets = 1, .poolSizeCount = uint32_t(sizes.size()),
                                                      .pPoolSizes = sizes.data()});
    result.set = device->allocateDescriptorSets({.descriptorPool = *result.pool, .descriptorSetCount = 1,
                                                 .pSetLayouts = &*result.layout})[0];
    for (uint32_t i = 0; i < items.size(); ++i)
      device->updateDescriptorSets(vk::WriteDescriptorSet{.dstSet = result.set, .dstBinding = i, .descriptorCount = 1,
                                                          .descriptorType = items[i].type,
                                                              .pImageInfo = &items[i].image,
                                                          .pBufferInfo = &items[i].buffer}, {});
    return result;
  }

  vk::UniqueShaderModule shader(const std::string& name) {
    std::ifstream file(shaders / (name + ".spv"), std::ios::binary);
    std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
    if (code.empty()) throw std::runtime_error("Missing shader " + name);
    std::vector<uint32_t> words(code.size() / 4);
    std::memcpy(words.data(), code.data(), code.size());
    return device->createShaderModuleUnique({.codeSize = code.size(), .pCode = words.data()});
  }

  vk::UniquePipelineLayout pipelineLayout(const Bindings& bindings, uint32_t pushed) {
    vk::PushConstantRange range{vk::ShaderStageFlagBits::eAll, 0, pushed};
    return device->createPipelineLayoutUnique({.setLayoutCount = 1, .pSetLayouts = &*bindings.layout,
                                               .pushConstantRangeCount = pushed > 0, .pPushConstantRanges = &range});
  }

  Pipeline compute(const std::string& name, const Bindings& bindings, uint32_t pushed = 0) {
    auto code = shader(name);
    auto layout = pipelineLayout(bindings, pushed);
    auto handle = device->createComputePipelineUnique({}, {.stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                                                                     .module = *code, .pName = "main"},
                                                           .layout = *layout}).value;
    return {std::move(layout), std::move(handle)};
  }

  // Viewport and scissor are dynamic.
  Pipeline graphics(const GraphicsInfo& info, const Bindings& bindings, uint32_t pushed = 0) {
    using Bit = vk::ShaderStageFlagBits;
    auto vertex = shader(info.vertex);
    auto fragment = info.fragment.empty() ? vk::UniqueShaderModule{} : shader(info.fragment);
    vk::PipelineShaderStageCreateInfo stages[] = {{.stage = Bit::eVertex, .module = *vertex, .pName = "main"},
                                                  {.stage = Bit::eFragment, .module = *fragment, .pName = "main"}};
    vk::PipelineVertexInputStateCreateInfo inputs{
        .vertexBindingDescriptionCount = uint32_t(info.streams.size()),
            .pVertexBindingDescriptions = info.streams.data(),
        .vertexAttributeDescriptionCount = uint32_t(info.attributes.size()),
        .pVertexAttributeDescriptions = info.attributes.data()};
    vk::PipelineInputAssemblyStateCreateInfo assembly{.topology = vk::PrimitiveTopology::eTriangleList};
    vk::PipelineViewportStateCreateInfo viewport{.viewportCount = 1, .scissorCount = 1};
    vk::PipelineRasterizationStateCreateInfo raster{.cullMode = info.cull, .lineWidth = 1};
    vk::PipelineMultisampleStateCreateInfo samples{.rasterizationSamples = info.samples};
    vk::PipelineDepthStencilStateCreateInfo depth{.depthTestEnable = info.depthTest,
                                                  .depthWriteEnable = info.depthWrite,
                                                  .depthCompareOp = vk::CompareOp::eLess};
    auto states = info.blend;
    states.resize(info.colors.size(), {.colorWriteMask = allChannels});
    vk::PipelineColorBlendStateCreateInfo blend{.attachmentCount = uint32_t(states.size()),
        .pAttachments = states.data()};
    vk::DynamicState changing[] = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
    vk::PipelineDynamicStateCreateInfo dynamic{.dynamicStateCount = 2, .pDynamicStates = changing};
    vk::PipelineRenderingCreateInfo rendering{.colorAttachmentCount = uint32_t(info.colors.size()),
                                              .pColorAttachmentFormats = info.colors.data(),
                                              .depthAttachmentFormat = info.depth};
    auto layout = pipelineLayout(bindings, pushed);
    auto handle = device->createGraphicsPipelineUnique({}, {
        .pNext = &rendering, .stageCount = info.fragment.empty() ? 1u : 2u, .pStages = stages,
        .pVertexInputState = &inputs, .pInputAssemblyState = &assembly, .pViewportState = &viewport,
        .pRasterizationState = &raster, .pMultisampleState = &samples, .pDepthStencilState = &depth,
        .pColorBlendState = &blend, .pDynamicState = &dynamic, .layout = *layout}).value;
    return {std::move(layout), std::move(handle)};
  }

  // Commands

  template <typename T> static void use(vk::CommandBuffer cmd, vk::PipelineBindPoint point, const Pipeline& pipeline,
                                        const Bindings& bindings, const T& pushed) {
    cmd.bindPipeline(point, *pipeline.handle);
    cmd.bindDescriptorSets(point, *pipeline.layout, 0, bindings.set, {});
    cmd.pushConstants<T>(*pipeline.layout, vk::ShaderStageFlagBits::eAll, 0, pushed);
  }

  static void begin(vk::CommandBuffer cmd, uint32_t w, uint32_t h, std::vector<vk::RenderingAttachmentInfo> colors,
                    const vk::RenderingAttachmentInfo* depth = nullptr) {
    vk::Rect2D area{{}, {w, h}};
    cmd.beginRendering({.renderArea = area, .layerCount = 1, .colorAttachmentCount = uint32_t(colors.size()),
                        .pColorAttachments = colors.data(), .pDepthAttachment = depth});
    cmd.setViewport(0, vk::Viewport{0, 0, float(w), float(h), 0, 1});
    cmd.setScissor(0, area);
  }

  vk::CommandBuffer commands() {
    return device->allocateCommandBuffers({.commandPool = *pool, .commandBufferCount = 1})[0];
  }

  void once(const std::function<void(vk::CommandBuffer)>& record) {
    auto cmd = commands();
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    record(cmd);
    cmd.end();
    queue.submit(vk::SubmitInfo{.commandBufferCount = 1, .pCommandBuffers = &cmd});
    queue.waitIdle();
    device->freeCommandBuffers(*pool, cmd);
  }

  // Record a frame, calling mark(name) after each pass. It ends with the output, 8-bit RGBA and last written as a
  // color attachment, which is copied to the host and saved after the last frame.
  using Mark = std::function<void(const char*)>;
  void run(const Image& output, const std::function<void(vk::CommandBuffer, uint32_t, const Mark&)>& record) {
    constexpr uint32_t most = 2, slots = 32;
    const uint32_t flight = options.wait ? 1 : most;
    using Memory = vk::MemoryPropertyFlagBits;
    auto pixels = buffer(width * height * 4, {}, Memory::eHostVisible | Memory::eHostCoherent);
    auto queries = device->createQueryPoolUnique({.queryType = vk::QueryType::eTimestamp,
        .queryCount = flight * slots});
    vk::CommandBuffer cmds[most];
    vk::UniqueFence fences[most];
    for (uint32_t i = 0; i < flight; ++i) {
      cmds[i] = commands();
      fences[i] = device->createFenceUnique({.flags = vk::FenceCreateFlagBits::eSignaled});
    }
    const double unit = physical.getProperties().limits.timestampPeriod * 1e-6;
    std::vector<const char*> names;
    std::vector<std::vector<double>> times;
    uint64_t last = 0;
    auto collect = [&](uint32_t frame) {
      const uint32_t slot = frame % flight;
      check(device->waitForFences(*fences[slot], true, UINT64_MAX));
      if (frame < flight) return;
      const uint32_t count = options.passes ? uint32_t(names.size()) + 1 : 2;
      std::vector<uint64_t> stamps(count);
      check(device->getQueryPoolResults(*queries, slot * slots, count, count * 8, stamps.data(), 8,
                                        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait));
      if (!last) last = stamps[0];
      times.resize(count > 2 ? count + 1 : 2);
      times[0].push_back(double(stamps.back() - std::max(stamps[0], last)) * unit);
      times[1].push_back(double(stamps.back() - last) * unit);
      for (uint32_t i = 2; i < times.size(); ++i) times[i].push_back(double(stamps[i - 1] - stamps[i - 2]) * unit);
      last = stamps.back();
    };
    for (uint32_t frame = 0; frame < options.frames; ++frame) {
      const uint32_t slot = frame % flight;
      collect(frame);
      device->resetFences(*fences[slot]);
      device->resetQueryPool(*queries, slot * slots, slots);
      auto cmd = cmds[slot];
      uint32_t next = slot * slots;
      auto stamp = [&] { cmd.writeTimestamp2(Stage::eAllCommands, *queries, next++); };
      auto mark = [&](const char* name) {
        names.push_back(name);
        if (options.passes) stamp();
      };
      names.clear();
      cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
      stamp();
      record(cmd, frame, mark);
      sync(cmd, {barrier(output, Layout::eColorAttachmentOptimal, Layout::eTransferSrcOptimal,
                         Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite, Stage::eTransfer,
                         Access::eTransferRead)});
      cmd.copyImageToBuffer(*output.handle, Layout::eTransferSrcOptimal, *pixels.handle,
                            vk::BufferImageCopy{.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                                .imageExtent = {width, height, 1}});
      // The next frame writes the image and the buffer again.
      sync(cmd, {}, {{.srcStageMask = Stage::eTransfer, .srcAccessMask = Access::eTransferWrite,
                      .dstStageMask = Stage::eAllCommands | Stage::eHost,
                      .dstAccessMask = Access::eTransferWrite | Access::eHostRead}});
      mark("copy");
      if (!options.passes) stamp();
      cmd.end();
      queue.submit(vk::SubmitInfo{.commandBufferCount = 1, .pCommandBuffers = &cmd}, *fences[slot]);
    }
    for (uint32_t frame = options.frames; frame < options.frames + flight; ++frame) collect(frame);
    for (uint32_t i = 0; i < times.size(); ++i) {
      auto& t = times[i];
      t.erase(t.begin(), t.begin() + ptrdiff_t(t.size() / 4));
      std::sort(t.begin(), t.end());
      auto at = [&](size_t percent) { return t[(t.size() - 1) * percent / 100]; };
      std::printf("%-10s %.3f ms, p95 %.3f\n", i > 1 ? names[i - 2] : i ? "frame" : "gpu", at(50), at(95));
    }
    save(device->mapMemory(*pixels.memory, 0, VK_WHOLE_SIZE));
  }

  void save(const void* pixels) {
    if (options.out.ends_with(".rgba")) {
      std::ofstream(options.out, std::ios::binary).write(static_cast<const char*>(pixels), width * height * 4);
      return;
    }
    png_image info{};
    info.version = PNG_IMAGE_VERSION;
    info.width = width;
    info.height = height;
    info.format = PNG_FORMAT_RGBA;
    if (!png_image_write_to_file(&info, options.out.c_str(), 0, pixels, 0,
        nullptr)) throw std::runtime_error(info.message);
  }

private:
  std::function<void()> closeMessenger;

  static void check(vk::Result result) {
    if (result != vk::Result::eSuccess) throw std::runtime_error(vk::to_string(result));
  }
  static VKAPI_ATTR vk::Bool32 VKAPI_CALL report(vk::DebugUtilsMessageSeverityFlagBitsEXT,
                                                 vk::DebugUtilsMessageTypeFlagsEXT,
                                                 const vk::DebugUtilsMessengerCallbackDataEXT* data, void* errors) {
    std::fprintf(stderr, "%s\n", data->pMessage);
    ++*static_cast<uint32_t*>(errors);
    return false;
  }
};

inline int guarded(int argc, char** argv, const std::function<void(Gpu&)>& program) {
  try {
    Gpu gpu(argc, argv);
    program(gpu);
    return gpu.errors > 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
