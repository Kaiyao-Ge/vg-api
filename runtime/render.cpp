// Execute the source-ordered plan produced by demo.py.
#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "arrays.hpp"
#include "backend.hpp"
#include "window.hpp"

constexpr uint32_t width = 1440, height = 1080, shadowSize = 2048;
constexpr auto depthFormat = vk::Format::eD32Sfloat;
constexpr auto colorFormat = vk::Format::eR8G8B8A8Srgb;
using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;
using Layout = vk::ImageLayout;
using Aspect = vk::ImageAspectFlagBits;
using Shader = vk::ShaderStageFlagBits;
using Samples = vk::SampleCountFlagBits;

// Triangles from meshes.bin.
struct Mesh {
  std::string name;
  uint32_t count;
  size_t bytes;
};

constexpr vk::Extent2D screen{width, height};

// One, two or four components of each storage format. sRGB encodes colors, so it always has four.
vk::Format pixelFormat(Surface kind, int channels) {
  using F = vk::Format;
  constexpr F formats[][3] = {{F::eR16Sfloat, F::eR16G16Sfloat, F::eR16G16B16A16Sfloat},
                              {F::eR32Sfloat, F::eR32G32Sfloat, F::eR32G32B32A32Sfloat},
                              {F::eR8Unorm, F::eR8G8Unorm, F::eR8G8B8A8Unorm}};
  if (kind == Surface::Srgb8)
    return colorFormat;
  return formats[int(kind) - int(Surface::Half)][channels / 2];
}

struct Image {
  vk::UniqueDeviceMemory memory;
  vk::UniqueImage image;
  vk::UniqueImageView view;
  vk::ImageSubresourceRange range;
  vk::Extent2D extent;
  vk::Format format;
  size_t bytes;
  Layout layout = Layout::eUndefined;
  vk::PipelineStageFlags stage = Stage::eTopOfPipe;
  vk::AccessFlags access{};
};

struct Target {
  Ref ref;
  Surface kind;
  Image resolved, samples;
  std::optional<Color> initial{};
  bool readable = false;
};

struct Loop {
  std::string kind, source, color, depth;
  std::vector<std::string> reads;
  std::optional<size_t> instances;
  vk::CullModeFlags cull = vk::CullModeFlagBits::eNone;
  std::array<Buffer, GpuQueue::capacity> draws{};
  vk::UniquePipeline pipeline;
  std::array<vk::DescriptorSet, GpuQueue::capacity> sets{};
};

// Mesh rows describe consecutive slices of meshes.bin. Only loop rows select shaders.
std::vector<Loop> read_plan(std::ifstream file, Schedule& schedule, uint32_t& arraySlots,
                            uint32_t& fetchedImages, uint32_t& storageImages, uint32_t& workgroupSize,
                            auto&& loadMesh) {
  if (!file)
    throw std::runtime_error("Cannot read VG plan.txt");
  std::string header;
  if (!(file >> header >> workgroupSize) || header != "workgroup" || !std::has_single_bit(workgroupSize))
    throw std::runtime_error("Missing or invalid workgroup size in plan.txt. Rebuild the VG module.");
  std::vector<Loop> loops;
  for (std::string line; std::getline(file, line);) {
    std::istringstream fields(line);
    Loop op;
    if (!(fields >> op.kind))
      continue;
    if (op.kind == "batch") {
      schedule.readBatch(fields, loops.size());
      continue;
    }
    if (op.kind == "arrays") {
      if (!(fields >> arraySlots) || !arraySlots)
        throw std::runtime_error("Invalid array binding count: " + line);
      continue;
    }
    if (op.kind == "images") {
      if (!(fields >> fetchedImages >> storageImages))
        throw std::runtime_error("Invalid image binding count: " + line);
      continue;
    }
    fields >> op.source;
    if (op.kind == "mesh") {
      uint32_t count;
      size_t bytes;
      if (!(fields >> count >> bytes) || !count || count % 3 || !bytes || bytes % count)
        throw std::runtime_error("Invalid mesh: " + line);
      loadMesh(op.source, count, bytes);
      continue;
    }
    if (op.kind == "color")
      fields >> op.color;
    if (op.kind == "color" || op.kind == "depth")
      fields >> op.depth;
    else if (op.kind != "compute" && op.kind != "kernel")
      throw std::runtime_error("Unknown loop: " + line);
    if (!fields)
      throw std::runtime_error("Missing loop source or target: " + line);
    for (std::string name; fields >> name;) {
      if (name.starts_with('@') && !op.depth.empty()) {
        op.instances = std::stoul(name.substr(1));
        continue;
      }
      if (name.starts_with('!')) {
        op.cull = name == "!front" ? vk::CullModeFlagBits::eBack : vk::CullModeFlagBits::eFront;
        continue;
      }
      if (op.kind != "color")
        throw std::runtime_error("Unexpected image: " + line);
      op.reads.push_back(name);
    }
    loops.push_back(std::move(op));
  }
  if (!loops.empty() && (schedule.batches.empty() || schedule.batches.back().end != loops.size()))
    throw std::runtime_error("Missing batch schedule");
  return loops;
}

std::vector<uint32_t> readWords(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  auto size = std::streamoff(file.tellg());
  if (size < 0 || size % 4)
    throw std::runtime_error(path.string());
  std::vector<uint32_t> words(size / 4);
  if (size && !file.seekg(0).read(reinterpret_cast<char*>(words.data()), size))
    throw std::runtime_error(path.string());
  return words;
}

vk::UniqueShaderModule shader(vk::Device dev, const std::filesystem::path& path) {
  const auto code = readWords(path);
  if (code.size() < 5)
    throw std::runtime_error(path.string());
  return dev.createShaderModuleUnique({.codeSize = code.size() * 4, .pCode = code.data()});
}

vk::UniquePipeline graphics(vk::Device dev, vk::PipelineLayout layout, const std::filesystem::path& module,
                            const std::string& id, bool shaded, Samples samples,
                            vk::CullModeFlags cull) {
  auto vs = shader(dev, module / (id + ".vert.spv"));
  vk::UniqueShaderModule fs;
  if (shaded)
    fs = shader(dev, module / (id + ".frag.spv"));
  vk::PipelineShaderStageCreateInfo stages[] = {
      {.stage = Shader::eVertex, .module = *vs, .pName = "main"},
      {.stage = Shader::eFragment, .module = fs.get(), .pName = "main"}};
  // The vertex shader indexes the same storage array as the compute shader.
  vk::PipelineVertexInputStateCreateInfo inputs{};
  vk::PipelineInputAssemblyStateCreateInfo assembly{.topology =
                                                        vk::PrimitiveTopology::eTriangleList};
  vk::PipelineViewportStateCreateInfo viewport{.viewportCount = 1, .scissorCount = 1};
  vk::PipelineRasterizationStateCreateInfo raster{
      .cullMode = cull, .frontFace = vk::FrontFace::eCounterClockwise, .lineWidth = 1.0f};
  vk::PipelineMultisampleStateCreateInfo msaa{.rasterizationSamples = samples};
  vk::PipelineDepthStencilStateCreateInfo depth{
      .depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = vk::CompareOp::eLess};
  vk::PipelineColorBlendAttachmentState output{.colorWriteMask = vk::ColorComponentFlags(15)};
  uint32_t colors = shaded ? 1 : 0;
  vk::PipelineColorBlendStateCreateInfo blend{.attachmentCount = colors, .pAttachments = &output};
  vk::DynamicState states[] = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamic{.dynamicStateCount = 2, .pDynamicStates = states};
  vk::PipelineRenderingCreateInfo rendering{.colorAttachmentCount = colors,
                                            .pColorAttachmentFormats = &colorFormat,
                                            .depthAttachmentFormat = depthFormat};
  vk::GraphicsPipelineCreateInfo info{.pNext = &rendering,
                                      .stageCount = 1 + colors,
                                      .pStages = stages,
                                      .pVertexInputState = &inputs,
                                      .pInputAssemblyState = &assembly,
                                      .pViewportState = &viewport,
                                      .pRasterizationState = &raster,
                                      .pMultisampleState = &msaa,
                                      .pDepthStencilState = &depth,
                                      .pColorBlendState = &blend,
                                      .pDynamicState = &dynamic,
                                      .layout = layout};
  return dev.createGraphicsPipelineUnique({}, info).value;
}

void vg::execute(const std::filesystem::path& module, const Options& options,
                 const std::function<void(Frames&)>& program) {
  const bool live = options.mode == Mode::Window;
  const bool computeOnly = options.mode == Mode::Compute;
  const auto limit = options.frames;
  vk::ApplicationInfo app{.pApplicationName = "VG", .apiVersion = VK_API_VERSION_1_3};
  const char* surfaceExtensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, AppWindow::extension};
  auto instance = vk::createInstanceUnique({.pApplicationInfo = &app,
                                            .enabledExtensionCount = live ? 2u : 0u,
                                            .ppEnabledExtensionNames = surfaceExtensions});
  AppWindow window;
  auto surface = live ? window.open(*instance, options.width, options.height) : vk::UniqueSurfaceKHR{};
  vk::PhysicalDevice gpu;
  for (auto choice : instance->enumeratePhysicalDevices()) {
    auto info = choice.getProperties();
    if (std::string(info.deviceName.data()).find(options.device) != std::string::npos) {
      gpu = choice;
      if (options.report)
        std::cout << "Vulkan: " << info.deviceName.data() << '\n';
      break;
    }
  }
  if (!gpu)
    throw std::runtime_error("No matching GPU. Set --device to a Vulkan adapter name.");
  auto queues = gpu.getQueueFamilyProperties();
  vk::QueueFlags needed = vk::QueueFlagBits::eCompute;
  if (!computeOnly)
    needed |= vk::QueueFlagBits::eGraphics;
  uint32_t family = 0;
  while (family < queues.size() && ((queues[family].queueFlags & needed) != needed ||
                                    (live && !gpu.getSurfaceSupportKHR(family, *surface))))
    ++family;
  if (family == queues.size() || gpu.getProperties().apiVersion < VK_API_VERSION_1_3)
    throw std::runtime_error("Need Vulkan 1.3 and a compatible queue");
  auto formats =
      vk::FormatFeatureFlagBits::eDepthStencilAttachment | vk::FormatFeatureFlagBits::eSampledImage;
  if (!computeOnly &&
      (gpu.getFormatProperties(depthFormat).optimalTilingFeatures & formats) != formats)
    throw std::runtime_error("D32 sampling and attachment support required");
  const float priority = 1;
  vk::DeviceQueueCreateInfo qi{
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
  vk::PhysicalDeviceTimelineSemaphoreFeatures timeline{};
  vk::PhysicalDeviceFeatures2 available{.pNext = &timeline};
  gpu.getFeatures2(&available);
  vk::PhysicalDeviceVulkan13Features features{
      .pNext = &timeline, .dynamicRendering = !computeOnly, .maintenance4 = true};
  vk::PhysicalDeviceFeatures core{
      .robustBufferAccess = available.features.robustBufferAccess,
      .vertexPipelineStoresAndAtomics = available.features.vertexPipelineStoresAndAtomics,
      .fragmentStoresAndAtomics = available.features.fragmentStoresAndAtomics,
      .shaderStorageImageReadWithoutFormat = available.features.shaderStorageImageReadWithoutFormat,
      .shaderStorageImageWriteWithoutFormat = available.features.shaderStorageImageWriteWithoutFormat};
  const char* swapExtension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
  auto device = gpu.createDeviceUnique({.pNext = &features,
                                        .queueCreateInfoCount = 1,
                                        .pQueueCreateInfos = &qi,
                                        .enabledExtensionCount = live ? 1u : 0u,
                                        .ppEnabledExtensionNames = &swapExtension,
                                        .pEnabledFeatures = &core});
  auto dev = *device;
  std::optional<Swapchain> swapchain;
  if (live)
    swapchain.emplace(gpu, dev, *surface, colorFormat);
  auto memory = gpu.getMemoryProperties();
  using Mem = vk::MemoryPropertyFlagBits;
  uint32_t deviceOnlyTypes = 0;
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    auto flags = memory.memoryTypes[i].propertyFlags;
    if ((flags & Mem::eDeviceLocal) && !(flags & Mem::eHostVisible))
      deviceOnlyTypes |= 1u << i;
  }
  auto queue = dev.getQueue(family, 0);
  const bool profile = std::getenv("VG_PROFILE") && queues[family].timestampValidBits;
  GpuQueue jobs(dev, queue, family, profile);
  uint64_t allocated = 0, imageBytes = 0;
  auto allocate = [&](vk::MemoryRequirements req, vk::MemoryPropertyFlags flags, bool local = false) {
    if (local) req.memoryTypeBits &= deviceOnlyTypes;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
      if ((req.memoryTypeBits & (1u << i)) &&
          (memory.memoryTypes[i].propertyFlags & flags) == flags) {
        allocated += req.size;
        return dev.allocateMemoryUnique({.allocationSize = req.size, .memoryTypeIndex = i});
      }
    if (local)
      return vk::UniqueDeviceMemory{};  // ArrayStore can retry mapped storage in auto mode.
    throw std::runtime_error("No compatible Vulkan memory type");
  };
  auto buffer = [&](size_t size, vk::BufferUsageFlags usage, bool local = false) {
    auto b = dev.createBufferUnique({.size = size, .usage = usage});
    auto flags = local ? Mem::eDeviceLocal : Mem::eHostVisible | Mem::eHostCoherent;
    auto req = dev.getBufferMemoryRequirements(*b);
    auto mem = allocate(req, flags, local);
    if (!mem)
      return Buffer{};
    dev.bindBufferMemory(*b, *mem, 0);
    return Buffer{std::move(mem), std::move(b), size, size_t(req.size)};
  };
  auto image = [&](uint32_t w, uint32_t h, vk::Format fmt, vk::ImageUsageFlags usage,
                   Samples samples = Samples::e1) {
    auto img = dev.createImageUnique({.imageType = vk::ImageType::e2D,
                                      .format = fmt,
                                      .extent = {w, h, 1},
                                      .mipLevels = 1,
                                      .arrayLayers = 1,
                                      .samples = samples,
                                      .usage = usage});
    auto req = dev.getImageMemoryRequirements(*img);
    auto mem = allocate(req, vk::MemoryPropertyFlagBits::eDeviceLocal);
    imageBytes += req.size;
    dev.bindImageMemory(*img, *mem, 0);
    vk::ImageSubresourceRange range{fmt == depthFormat ? Aspect::eDepth : Aspect::eColor, 0, 1, 0,
                                    1};
    auto view = dev.createImageViewUnique({.image = *img,
                                           .viewType = vk::ImageViewType::e2D,
                                           .format = fmt,
                                           .subresourceRange = range});
    return Image{std::move(mem), std::move(img), std::move(view), range, {w, h}, fmt, size_t(req.size)};
  };

  const auto limits = gpu.getProperties().limits;
  auto globals = readWords(module / "globals.bin");
  if (globals.size() > limits.maxPushConstantsSize / 4)
    throw std::runtime_error("Global variables need " + std::to_string(globals.size() * 4) +
                             " bytes, device supports " +
                             std::to_string(limits.maxPushConstantsSize));
  std::vector<Mesh> meshes;
  std::ifstream blob(module / "meshes.bin", std::ios::binary);
  size_t uploaded = 0;
  uint32_t arraySlots = 0, maxReads = 0, storageImages = 0, workgroupSize = 0;
  Schedule schedule;
  auto loops =
      read_plan(std::ifstream(module / "plan.txt"), schedule, arraySlots, maxReads, storageImages, workgroupSize,
                [&](const std::string& name, uint32_t count, size_t bytes) {
        meshes.push_back({name, count, bytes});
      });
  if (workgroupSize > limits.maxComputeWorkGroupSize[0] ||
      workgroupSize > limits.maxComputeWorkGroupInvocations)
    throw std::runtime_error("VG workgroup size exceeds device limits");
  if (storageImages && !(core.shaderStorageImageReadWithoutFormat && core.shaderStorageImageWriteWithoutFormat))
    throw std::runtime_error("Writing images requires storage images without a format");
  Buffer readback;
  using Usage = vk::ImageUsageFlagBits;
  // Only color targets use MSAA. Sampled depth images remain single-sampled.
  auto supported = [&](vk::Format fmt, Usage usage) {
    return gpu
        .getImageFormatProperties(fmt, vk::ImageType::e2D, vk::ImageTiling::eOptimal, usage, {})
        .sampleCounts;
  };
  auto samples = Samples::e1;
  if (!computeOnly && (supported(colorFormat, Usage::eColorAttachment) &
                       supported(depthFormat, Usage::eDepthStencilAttachment) & Samples::e4))
    samples = Samples::e4;
  std::vector<Target> targets;
  // Free idle images that no job issued after this serial has used.
  auto dropImages = [&](uint64_t serial) {
    for (auto& t : targets)
      if (t.kind > Surface::Shadow && t.ref.use_count() == 1 && t.ref->access.lastUse <= serial &&
          jobs.ready(t.ref->access.lastUse)) {
        imageBytes -= t.resolved.bytes;
        Target retired{};
        std::swap(retired, t);
      }
  };
  auto acquire = [&](const std::string& name, Surface kind, vk::Extent2D extent = {},
                     vk::Format format = {}) {
    const bool sized = kind > Surface::Shadow;
    // The next GPU use is ordered after this slot's previous users by Schedule.
    for (auto& target : targets) {
      if (target.ref.use_count() == 1 && target.kind == kind &&
          (!sized || (target.resolved.extent == extent && target.resolved.format == format))) {
        target.ref->name = name;
        return target.ref;
      }
    }
    dropImages(jobs.issued);
    size_t slot = 0;
    while (slot < targets.size() && targets[slot].ref)
      ++slot;
    if (slot == targets.size())
      targets.emplace_back();
    auto ref = std::make_shared<Storage>(slot, name);
    auto& t = targets[slot];
    t.kind = kind;
    if (sized) {
      if (std::max(extent.width, extent.height) > limits.maxImageDimension2D)
        throw std::runtime_error("VG E0202  Image exceeds the device limit of " +
                                 std::to_string(limits.maxImageDimension2D) + " pixels per axis");
      auto usage = Usage::eSampled | Usage::eTransferSrc | Usage::eTransferDst;
      if (kind != Surface::Srgb8)
        usage |= Usage::eStorage;
      t.resolved = image(extent.width, extent.height, format, usage);
    } else if (kind == Surface::Shadow)
      t.resolved = image(shadowSize, shadowSize, depthFormat,
                         Usage::eDepthStencilAttachment | Usage::eSampled | Usage::eTransferDst);
    else if (kind == Surface::Color) {
      t.resolved = image(width, height, colorFormat,
                         Usage::eColorAttachment | Usage::eTransferSrc | Usage::eSampled |
                             Usage::eTransferDst);
      if (samples != Samples::e1)
        t.samples = image(width, height, colorFormat, Usage::eColorAttachment, samples);
    } else {
      t.resolved = image(width, height, depthFormat, Usage::eDepthStencilAttachment, samples);
    }
    t.ref = ref;
    return ref;
  };

  using Type = vk::DescriptorType;
  if (!timeline.timelineSemaphore)
    throw std::runtime_error("VG requires timeline semaphores");
  const auto setCount = GpuQueue::capacity * std::max(1u, uint32_t(loops.size()));
  const uint32_t arrayBase =
      std::any_of(loops.begin(), loops.end(), [](const Loop& l) { return l.kind != "kernel"; });
  const auto storageSlots = std::max(arrayBase + arraySlots, 1u);
  for (const auto& loop : loops)
    maxReads = std::max(maxReads, uint32_t(loop.reads.size()));
  if (maxReads >
      std::min(limits.maxPerStageDescriptorSampledImages, limits.maxPerStageDescriptorSamplers))
    throw std::runtime_error("Too many images sampled in one loop");
  if (storageImages > limits.maxPerStageDescriptorStorageImages)
    throw std::runtime_error("Too many images written in one loop");
  std::vector<vk::DescriptorSetLayoutBinding> bindings{
      {0, Type::eStorageBuffer, 1, Shader::eCompute | Shader::eVertex}};
  if (storageSlots >
      std::min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers))
    throw std::runtime_error("Too many Array arguments for one GPU function");
  for (uint32_t i = 1; i < storageSlots; ++i)
    bindings.push_back(
        {i, Type::eStorageBuffer, 1, Shader::eCompute | Shader::eVertex | Shader::eFragment});
  for (uint32_t i = 0; i < maxReads; ++i)
    bindings.push_back({storageSlots + i, Type::eCombinedImageSampler, 1,
                        Shader::eCompute | Shader::eVertex | Shader::eFragment});
  for (uint32_t i = 0; i < storageImages; ++i)
    bindings.push_back({storageSlots + maxReads + i, Type::eStorageImage, 1, Shader::eCompute});
  auto descriptors = dev.createDescriptorSetLayoutUnique(
      {.bindingCount = uint32_t(bindings.size()), .pBindings = bindings.data()});
  std::vector<vk::DescriptorPoolSize> sizes{{Type::eStorageBuffer, setCount * storageSlots}};
  if (maxReads)
    sizes.push_back({Type::eCombinedImageSampler, setCount * maxReads});
  if (storageImages)
    sizes.push_back({Type::eStorageImage, setCount * storageImages});
  auto pool = dev.createDescriptorPoolUnique(
      {.maxSets = setCount, .poolSizeCount = uint32_t(sizes.size()), .pPoolSizes = sizes.data()});
  auto newSet = [&] {
    return dev.allocateDescriptorSets(
        {.descriptorPool = *pool, .descriptorSetCount = 1, .pSetLayouts = &*descriptors})[0];
  };
  auto sampler = dev.createSamplerUnique({.addressModeU = vk::SamplerAddressMode::eClampToEdge,
                                          .addressModeV = vk::SamplerAddressMode::eClampToEdge});
  vk::PushConstantRange range{Shader::eVertex | Shader::eFragment | Shader::eCompute, 0,
                              uint32_t(globals.size() * 4)};
  auto layout = dev.createPipelineLayoutUnique({.setLayoutCount = 1,
                                                .pSetLayouts = &*descriptors,
                                                .pushConstantRangeCount = globals.empty() ? 0u : 1u,
                                                .pPushConstantRanges = &range});
  auto commands = dev.createCommandPoolUnique({.queueFamilyIndex = family});
  auto presentCmd =
      dev.allocateCommandBuffers({.commandPool = *commands, .commandBufferCount = 1})[0];
  // Track the last use of each physical image. Only consecutive reads need no barrier.
  auto use = [&](vk::CommandBuffer cmd, Image& img, Layout after, vk::PipelineStageFlags to,
                 vk::AccessFlags dst) {
    if (img.layout == after && after == Layout::eShaderReadOnlyOptimal)
      return;
    vk::ImageMemoryBarrier barrier{.srcAccessMask = img.access,
                                   .dstAccessMask = dst,
                                   .oldLayout = img.layout,
                                   .newLayout = after,
                                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .image = *img.image,
                                   .subresourceRange = img.range};
    cmd.pipelineBarrier(img.stage, to, {}, {}, {}, barrier);
    img.layout = after;
    img.stage = to;
    img.access = dst;
  };
  auto bindStorage = [&](vk::DescriptorSet set, uint32_t slot, const Buffer& buffer,
                         vk::DeviceSize bytes = VK_WHOLE_SIZE) {
    vk::DescriptorBufferInfo storage{*buffer.buffer, 0, bytes};
    vk::WriteDescriptorSet write{.dstSet = set,
                                 .dstBinding = slot,
                                 .descriptorCount = 1,
                                 .descriptorType = Type::eStorageBuffer,
                                 .pBufferInfo = &storage};
    dev.updateDescriptorSets(write, {});
  };
  // Reads may follow in any shader stage without another barrier.
  const vk::PipelineStageFlags shaders =
      computeOnly ? Stage::eComputeShader : Stage::eVertexShader | Stage::eFragmentShader | Stage::eComputeShader;
  // A clear can be folded into the next loadOp. A sample or presentation may
  // be the first observer instead. Preserve the initial value for MSAA loads.
  auto readable = [&](vk::CommandBuffer cmd, Target& t) -> Image& {
    if (t.kind == Surface::Depth)
      throw std::runtime_error("Cannot sample camera depth " + t.ref->name);
    auto& img = t.resolved;
    if (!t.readable) {
      use(cmd, img, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
      if (t.kind != Surface::Shadow)
        cmd.clearColorImage(*img.image, img.layout, vk::ClearColorValue{t.initial.value()},
                            img.range);
      else
        cmd.clearDepthStencilImage(*img.image, img.layout, {t.initial.value()[0], 0}, img.range);
      t.readable = true;
    }
    return img;
  };
  ArrayStore arrays(dev, jobs, schedule, buffer, limits.maxStorageBufferRange, options.storage, deviceOnlyTypes != 0);
  for (size_t i = 0; i < loops.size(); ++i) {
    auto& loop = loops[i];
    auto id = std::to_string(i);
    if (options.report)
      std::cout << i << " " << loop.kind << " " << loop.source << '\n';
    if (loop.depth.empty()) {
      auto kernel = shader(dev, module / (id + ".comp.spv"));
      vk::ComputePipelineCreateInfo cs{
          .stage = {.stage = Shader::eCompute, .module = *kernel, .pName = "main"},
          .layout = *layout};
      loop.pipeline = std::move(dev.createComputePipelineUnique({}, cs).value);
    } else {
      const bool shaded = !loop.color.empty();
      loop.pipeline = graphics(dev, *layout, module, id, shaded, shaded ? samples : Samples::e1, loop.cull);
    }
  }

  // A recording slot is safe to update after its previous submission completes.
  // Resolve even mesh and sampler descriptors again: the actuals may have changed.
  auto bindingsFor = [&](Loop& loop, size_t slot, Arrays args, auto&& resolved, auto&& mesh) {
    auto& set = loop.sets[slot];
    if (!set)
      set = newSet();
    if (loop.kind != "kernel") {
      const auto& vertices = mesh(loop);
      bindStorage(set, 0, arrays.buffer(vertices.storage->slot), vertices.count * vertices.stride);
    }
    // The compiler numbers the bindings of each kind in this order.
    uint32_t index = arrayBase, fetched = storageSlots, stored = storageSlots + maxReads;
    auto bindImage = [&](const Ref& ref, bool read) {
      vk::DescriptorImageInfo info{*sampler, *targets.at(ref->slot).resolved.view,
                                   read ? Layout::eShaderReadOnlyOptimal : Layout::eGeneral};
      vk::WriteDescriptorSet write{.dstSet = set,
                                   .dstBinding = read ? fetched++ : stored++,
                                   .descriptorCount = 1,
                                   .descriptorType = read ? Type::eCombinedImageSampler : Type::eStorageImage,
                                   .pImageInfo = &info};
      dev.updateDescriptorSets(write, {});
    };
    for (const auto& arg : args) {
      if (arg.view.image())
        bindImage(arg.view.storage, arg.access == AccessMode::Read);
      else
        bindStorage(set, index++, arrays.buffer(arg.view.storage->slot), arg.view.count * arg.view.stride);
    }
    for (const auto& name : loop.reads)
      bindImage(resolved(name), true);
    return set;
  };

  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  size_t frame = 0, dispatches = 0, triangles = 0, passes = 0, draws = 0;
  size_t indirectDispatches = 0, indirectDraws = 0, imageCopies = 0, imageCopyBytes = 0;
  uint64_t frameStart = 0;
  auto shown = screen;
  bool active = false, presented = false;
  Ref implicit;
  std::string output;
  Frames frames{.values = std::as_writable_bytes(std::span(globals)),
                .batchCount = schedule.batches.size()};
  frames.lengthWords = sizeof(vk::DispatchIndirectCommand) / sizeof(int) + 1;
  frames.workgroupSize = int(workgroupSize);
  frames.maxItems = int(std::min<uint64_t>(INT32_MAX, uint64_t(limits.maxComputeWorkGroupCount[0]) * workgroupSize));
  arrays.bind(frames);
  std::map<std::string, ArrayView> models;
  for (const auto& [name, count, bytes] : meshes) {
    std::vector<std::byte> vertices(bytes);
    if (!blob.read(reinterpret_cast<char*>(vertices.data()), bytes))
      throw std::runtime_error("Missing data in meshes.bin for " + name);
    models[name] = frames.allocate(count, bytes / count, ArrayRole::Data, ArrayUse::Host);
    frames.writeBytes(models[name], 0, vertices);
    uploaded += bytes;
  }
  frames.lookup = [&](const std::string& name) { return models.at(name); };
  frames.surface = [&](const std::string& name, Surface kind, Index shape, int channels) {
    if (kind <= Surface::Shadow)
      return ArrayView{acquire(name, kind), int(width * height), 4, ArrayRole::Target, {}, {}, {height, width}};
    vk::Extent2D extent{uint32_t(shape.at[1]), uint32_t(shape.at[0])};
    auto ref = acquire(name, kind, extent, pixelFormat(kind, channels));
    auto& t = targets.at(ref->slot);
    t.initial = Color{};
    t.readable = false;
    const size_t texel = channels * (kind == Surface::Float ? 4 : kind == Surface::Half ? 2 : 1);
    return ArrayView{ref, shape.at[0] * shape.at[1], texel, ArrayRole::Image, {}, {}, shape};
  };
  frames.nextImage = [&](const ArrayView& src, bool preserve) {
    auto& from = targets.at(src.storage->slot);
    ArrayView dst{acquire(src.storage->name, from.kind, from.resolved.extent, from.resolved.format),
                  src.count, src.stride, src.role, {}, {}, src.shape};
    targets.at(dst.storage->slot).readable = true;  // A copy or the next loop defines every pixel.
    if (!preserve)
      return dst;
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {}, [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        auto& a = readable(cmd, targets.at(src.storage->slot));
        auto& b = targets.at(dst.storage->slot).resolved;
        use(cmd, a, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
        use(cmd, b, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
        vk::ImageCopy copy{.srcSubresource = {Aspect::eColor, 0, 0, 1},
                           .dstSubresource = {Aspect::eColor, 0, 0, 1},
                           .extent = {a.extent.width, a.extent.height, 1}};
        cmd.copyImage(*a.image, a.layout, *b.image, b.layout, copy);
        arrays.imageCopy(size_t(src.count) * src.stride);
      });
    });
    return dst;
  };
  frames.reset = [&](const Ref& ref, Color initial) {
    auto& t = targets.at(ref->slot);
    if (t.kind > Surface::Shadow)
      throw std::runtime_error("VG E0102  clear expects an image created with a color, not " + ref->name);
    if (t.kind != Surface::Color && !(initial[0] >= 0 && initial[0] <= 1))
      throw std::runtime_error("Initial depth must be in [0,1]");
    t.initial = initial;
    t.readable = false;
  };
  auto observe = [&](const Ref& source) {
    frames.check();
    auto& target = targets.at(source->slot);
    output = source->name;
    shown = target.resolved.extent;
    if (live) {
      jobs.flush();  // The swapchain submits directly to the same queue.
      if (!swapchain->acquire())
        return;
      dev.resetCommandPool(*commands);
      presentCmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
      auto& color = readable(presentCmd, target);
      use(presentCmd, color, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
      swapchain->present(queue, presentCmd, *color.image, shown);
      queue.waitIdle();
      return;
    }
    const size_t bytes = size_t(shown.width) * shown.height * 4;
    if (readback.capacity < bytes) {
      if (readback.buffer)
        jobs.wait(jobs.issued);
      auto next = buffer(bytes, vk::BufferUsageFlagBits::eTransferDst);
      std::swap(readback, next);
    }
    // A blit encodes linear pixels as sRGB.
    const bool encode = target.kind != Surface::Color;
    const auto ref = encode ? acquire("shown", Surface::Srgb8, shown, colorFormat) : source;
    auto serial = jobs.submit(jobs.issued, [&](vk::CommandBuffer cmd, size_t) {
      auto& result = targets.at(ref->slot);
      if (encode) {
        auto& linear = readable(cmd, targets.at(source->slot));
        use(cmd, linear, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
        use(cmd, result.resolved, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
        const vk::Offset3D end{int(shown.width), int(shown.height), 1};
        vk::ImageBlit blit{.srcSubresource = {Aspect::eColor, 0, 0, 1},
                           .srcOffsets = {{vk::Offset3D{}, end}},
                           .dstSubresource = {Aspect::eColor, 0, 0, 1},
                           .dstOffsets = {{vk::Offset3D{}, end}}};
        cmd.blitImage(*linear.image, linear.layout, *result.resolved.image, result.resolved.layout, blit,
                      vk::Filter::eNearest);
        result.readable = true;
      }
      auto& color = readable(cmd, result);
      use(cmd, color, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
      vk::BufferImageCopy copy{.imageSubresource = {Aspect::eColor, 0, 0, 1},
                               .imageExtent = {shown.width, shown.height, 1}};
      cmd.copyImageToBuffer(*color.image, Layout::eTransferSrcOptimal, *readback.buffer, copy);
      ++imageCopies;
      imageCopyBytes += bytes;
    });
    source->access.record(AccessMode::Read, serial);
    if (encode)
      ref->access.record(AccessMode::Write, serial);
  };
  frames.present = [&](const Ref& ref) {
    if (!active || presented)
      throw std::runtime_error("Expected one present per active frame");
    observe(ref);
    presented = true;
    implicit.reset();
  };
  auto finishFrame = [&] {
    if (!active)
      return;
    arrays.trim();
    dropImages(frameStart);
    frameStart = jobs.issued;
    active = false;
    ++frame;
    if (!computeOnly && !presented) {
      if (!implicit)
        throw std::runtime_error("CPU finished a frame without a color target or present");
      if (live)
        observe(implicit);
    }
  };
  frames.next = [&] {
    finishFrame();
    if ((limit && frame >= limit) || (live && !window.poll()))
      return false;
    if (live) {
      swapchain->resize();
      if (options.input) {
        auto& input = *options.input;
        const auto [w, h] = swapchain->extent;
        window.snapshot(input);
        input.width = int(w);
        input.height = int(h);
        if (!frame) shown = swapchain->extent;
        const auto [corner, area] = fit(shown, swapchain->extent);
        const int x = input.x - corner.x, y = input.y - corner.y;
        const bool inside = x >= 0 && y >= 0 && x < int(area.width) && y < int(area.height);
        input.x = inside ? int(int64_t(x) * shown.width / area.width) : -1;
        input.y = inside ? int(int64_t(y) * shown.height / area.height) : -1;
      }
    }
    jobs.nextFrame();
    if (!frame)
      start = Clock::now();
    const auto elapsed =
        live ? std::chrono::duration<float>(Clock::now() - start).count() : float(frame) / 60.0f;
    frames.delta = frame ? elapsed - frames.elapsed : 0.0f;
    frames.elapsed = frame ? elapsed : 0.0f;
    implicit.reset();
    presented = false;
    active = true;
    return true;
  };
  frames.launch = [&](size_t index, DispatchSize work, Arrays args, Bindings bindings,
                      std::string_view function) {
    const auto& batch = schedule.batches.at(index);
    auto& loop = loops.at(batch.begin);
    const auto* count = std::get_if<int>(&work);
    if (args.size() > arraySlots + maxReads + storageImages)
      throw std::runtime_error("Invalid binding count");
    if (loop.kind == "kernel" && count && !*count)
      return;
    if (loop.kind == "kernel" && count && *count > frames.maxItems)
      frames.fail("VG E0202  Too many iterations for one dispatch (count " + std::to_string(*count) + ", limit " +
                  std::to_string(frames.maxItems) + ")", nullptr);
    for (const auto& arg : args)
      if (arg.view.image() && arg.access != AccessMode::Read &&
          targets.at(arg.view.storage->slot).resolved.format == colorFormat)
        frames.fail("VG E0102  A loop cannot write " + arg.view.storage->name + ", which is stored as srgb8", nullptr);
    // Only the legacy implicit targets carry initialization on the first write.
    for (const auto& [name, mode] : batch.effects) {
      if (mode != AccessMode::Write)
        continue;
      auto& ref = schedule.globals[name];
      const bool color = name == batch.output;
      if (!ref)
        ref = acquire(name, color                  ? Surface::Color
                            : batch.output.empty() ? Surface::Shadow
                                                   : Surface::Depth);
      frames.reset(ref, {color ? 0.f : 1.f});
    }
    arrays.prepare(args, count);
    for (const auto& binding : bindings)
      if (binding.mesh.storage)
        arrays.prepare(binding.mesh);
    schedule.submit(batch, args, bindings, [&](uint64_t dependency, auto&& resolved) {
      auto mesh = [&](const Loop& op) -> const ArrayView& {
        return std::ranges::find(bindings, op.source + ".vertices", &Binding::name)->mesh;
      };
      auto corners = [&](const Loop& op) {
        const auto& m = mesh(op);
        return uint32_t(m.indices ? m.indices->count : m.count);
      };
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t slot) {
        if (!globals.empty())
          cmd.pushConstants(*layout, range.stageFlags, 0, range.size, globals.data());
        for (const auto& arg : args) {
          if (!arg.view.image())
            continue;
          auto& t = targets.at(arg.view.storage->slot);
          if (arg.writesEach && arg.access == AccessMode::Write && count && *count == arg.view.count)
            t.readable = true;  // Every pixel gets a new value.
          auto& img = readable(cmd, t);
          if (arg.access == AccessMode::Read)
            use(cmd, img, Layout::eShaderReadOnlyOptimal, shaders, Access::eShaderRead);
          else
            use(cmd, img, Layout::eGeneral, shaders, Access::eShaderRead | Access::eShaderWrite);
        }
        if (loop.depth.empty()) {
          cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0,
                                 bindingsFor(loop, slot, args, resolved, mesh), {});
          cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *loop.pipeline);
          if (count) {
            const uint32_t items = loop.kind == "kernel" ? uint32_t(*count) : uint32_t(mesh(loop).count);
            const uint32_t groups = 1 + (items - 1) / workgroupSize;
            if (groups > limits.maxComputeWorkGroupCount[0])
              throw std::runtime_error("Too many elements for one dispatch: " + loop.source);
            cmd.dispatch(groups, 1, 1);
          } else {
            const auto [src, dst] = std::get<DeviceRange>(work);
            const auto command = *arrays.buffer(src).buffer;
            cmd.dispatchIndirect(command, 0);
            ++indirectDispatches;
            // Preserve the result length even when zero groups run or src is later reused.
            if (src != dst) {
              // A helper can read the previous destination length during this map.
              for (const auto& arg : args)
                if (arg.view.storage->slot == dst && arg.access == AccessMode::ReadWrite)
                  cmd.pipelineBarrier(Stage::eComputeShader, Stage::eTransfer, {}, {}, {}, {});
              constexpr auto bytes = sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t);
              arrays.controlCopy(bytes);
              cmd.copyBuffer(command, *arrays.buffer(dst).buffer, vk::BufferCopy{.size = bytes});
            }
          }
          ++dispatches;
          return;
        }
        if (!active)
          throw std::runtime_error("Call raster functions inside nextFrame()");
        ++passes;
        const bool shaded = !batch.output.empty();
        auto& depth = targets.at(resolved(loop.depth)->slot);
        if (depth.kind != (shaded ? Surface::Depth : Surface::Shadow))
          throw std::runtime_error("Wrong depth extent for " + depth.ref->name +
                                   (shaded ? ": expected size" : ": expected shadowSize"));
        // Reuse the count produced by any variable-length array. Vertex count is
        // known at binding time. Only the device reads the live instance count.
        auto items = [&](const Loop& op) -> const ArrayView& {
          if (*op.instances >= args.size())
            throw std::runtime_error("Missing instance domain");
          return args.begin()[*op.instances].view;
        };
        for (size_t i = batch.begin; i < batch.end; ++i) {
          auto& draw = loops[i];
          if (draw.instances && items(draw).length) {
            auto& packet = draw.draws[slot];
            if (!packet.buffer)
              packet = buffer(sizeof(vk::DrawIndexedIndirectCommand),
                              vk::BufferUsageFlagBits::eTransferDst |
                                  vk::BufferUsageFlagBits::eIndirectBuffer);
            const auto dst = *packet.buffer;
            const auto src = *arrays.buffer(items(draw).length->storage->slot).buffer;
            const auto n = corners(draw);
            // Both commands start with the corners and the instances. The rest is zero.
            cmd.updateBuffer(dst, 0, sizeof(n), &n);
            arrays.controlUpload(sizeof(n));
            arrays.controlCopy(sizeof(uint32_t));
            cmd.copyBuffer(
                src, dst,
                vk::BufferCopy{.srcOffset = sizeof(vk::DispatchIndirectCommand),
                               .dstOffset = offsetof(vk::DrawIndirectCommand, instanceCount),
                               .size = sizeof(uint32_t)});
            cmd.fillBuffer(dst, offsetof(vk::DrawIndirectCommand, firstVertex),
                           3 * sizeof(uint32_t), 0);
            vk::MemoryBarrier ready{.srcAccessMask = Access::eTransferWrite,
                                    .dstAccessMask = Access::eIndirectCommandRead};
            cmd.pipelineBarrier(Stage::eTransfer, Stage::eDrawIndirect, {}, ready, {}, {});
          }
          for (const auto& name : draw.reads) {
            const auto& ref = resolved(name);
            if (ref == depth.ref || (shaded && ref == resolved(batch.output)))
              throw std::runtime_error(std::string(function) + ": image feedback on " + ref->name);
            auto& input = readable(cmd, targets.at(ref->slot));
            use(cmd, input, Layout::eShaderReadOnlyOptimal, shaders, Access::eShaderRead);
          }
        }
        if (shaded && targets.at(resolved(batch.output)->slot).kind != Surface::Color)
          throw std::runtime_error("VG E0102  Cannot draw into " + resolved(batch.output)->name +
                                   ", an image created with lengths");
        for (const auto& arg : args)
          if (shaded && arg.view.storage == resolved(batch.output))
            throw std::runtime_error(std::string(function) + ": image feedback on " + arg.view.storage->name);
        auto attachment = [](Target& t, Image& img) {
          vk::RenderingAttachmentInfo result{.imageView = *img.view,
                                             .imageLayout = img.layout,
                                             .loadOp = t.initial ? vk::AttachmentLoadOp::eClear
                                                                 : vk::AttachmentLoadOp::eLoad,
                                             .storeOp = vk::AttachmentStoreOp::eStore};
          if (t.initial) {
            if (t.kind == Surface::Color)
              result.clearValue.color = vk::ClearColorValue{*t.initial};
            else
              result.clearValue.depthStencil = vk::ClearDepthStencilValue{(*t.initial)[0], 0};
            t.initial.reset();
          }
          t.readable = true;
          return result;
        };
        auto& z = depth.resolved;
        use(cmd, z, Layout::eDepthStencilAttachmentOptimal,
            Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
            Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite);
        auto zOut = attachment(depth, z);
        vk::RenderingAttachmentInfo rgba{};
        if (shaded) {
          const auto& ref = resolved(batch.output);
          if (!presented && (function.empty() || schedule.globals.contains(batch.output)))
            implicit = ref;
          auto& t = targets.at(ref->slot);
          auto& color = t.resolved;
          auto& dst = t.samples.image ? t.samples : color;
          use(cmd, dst, Layout::eColorAttachmentOptimal, Stage::eColorAttachmentOutput,
              Access::eColorAttachmentRead | Access::eColorAttachmentWrite);
          rgba = attachment(t, dst);
          if (t.samples.image) {
            use(cmd, color, Layout::eColorAttachmentOptimal, Stage::eColorAttachmentOutput,
                Access::eColorAttachmentWrite);
            rgba.resolveMode = vk::ResolveModeFlagBits::eAverage;
            rgba.resolveImageView = *color.view;
            rgba.resolveImageLayout = color.layout;
          }
        }
        vk::Rect2D rect{{}, z.extent};
        cmd.beginRendering({.renderArea = rect,
                            .layerCount = 1,
                            .colorAttachmentCount = shaded ? 1u : 0u,
                            .pColorAttachments = &rgba,
                            .pDepthAttachment = &zOut});
        cmd.setViewport(0, vk::Viewport{0, 0, float(z.extent.width), float(z.extent.height), 0, 1});
        cmd.setScissor(0, rect);
        for (auto j = batch.begin; j < batch.end; ++j) {
          auto& draw = loops[j];
          cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *draw.pipeline);
          cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *layout, 0,
                                 bindingsFor(draw, slot, args, resolved, mesh), {});
          const auto& indices = mesh(draw).indices;
          if (indices)
            cmd.bindIndexBuffer(*arrays.buffer(indices->storage->slot).buffer, 0, vk::IndexType::eUint32);
          if (draw.instances && items(draw).length) {
            const auto packet = *draw.draws[slot].buffer;
            if (indices)
              cmd.drawIndexedIndirect(packet, 0, 1, sizeof(vk::DrawIndexedIndirectCommand));
            else
              cmd.drawIndirect(packet, 0, 1, sizeof(vk::DrawIndirectCommand));
            ++indirectDraws;
          } else {
            const auto instances = draw.instances ? uint32_t(items(draw).count) : 1u;
            const auto n = corners(draw);
            if (indices)
              cmd.drawIndexed(n, instances, 0, 0, 0);
            else
              cmd.draw(n, instances, 0, 0);
            triangles += size_t(n / 3) * instances;
          }
          ++draws;
        }
        cmd.endRendering();
      });
    });
  };

  auto began = Clock::now();
  try {
    program(frames);
    finishFrame();
    if (!live && !computeOnly) {
      if (!frame)
        throw std::runtime_error("CPU main finished without drawing a frame");
      if (!presented)
        observe(implicit);
    }
    jobs.wait(jobs.issued);
    frames.check();
  } catch (...) {
    queue.waitIdle();
    throw;
  }
  arrays.trim();
  if (options.report) {
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-began).count();
    std::cout << "program_us=" << us << " queue_submits=" << jobs.submits
              << " image_bytes=" << imageBytes << " readback_bytes=" << readback.bytes;
    if (const auto ticks = jobs.frameTicks(); !ticks.empty()) {
      auto time = [&](size_t percent) {
        return std::llround(double(ticks[(ticks.size() - 1) * percent / 100]) * limits.timestampPeriod / 1000);
      };
      std::cout << " gpu_us=" << time(50) << " gpu_p95_us=" << time(95);
    }
    std::cout << '\n';
    arrays.report();
    std::cout << "targets=" << targets.size() << " | allocated_bytes=" << allocated << " | ";
  }
  if (computeOnly) {
    if (!options.report)
      return;
    std::cout << "arrays=" << arrays.size() << " | dispatches=" << dispatches
              << " | host_waits=" << jobs.waits << " | indirect=" << indirectDispatches
              << " | host_reads=" << arrays.hostReads << '\n';
    return;
  }
  if (!live && options.onImage) {
    auto pixels = static_cast<const unsigned char*>(dev.mapMemory(*readback.memory, 0, VK_WHOLE_SIZE));
    try {
      options.onImage(shown.width, shown.height, {pixels, size_t(shown.width) * shown.height * 4});
    } catch (...) {
      dev.unmapMemory(*readback.memory);
      throw;
    }
    dev.unmapMemory(*readback.memory);
  }
  if (!options.report)
    return;
  std::cout << "arrays=" << arrays.size() << " | indirect_draws=" << indirectDraws
            << " | indirect=" << indirectDispatches << " | host_reads=" << arrays.hostReads << " | MSAA "
            << unsigned(samples) << "x | globals=" << range.size << " B | meshes=" << meshes.size()
            << ", upload " << uploaded << " B | dispatches=" << dispatches << ", draws=" << draws
            << ", passes=" << passes << (indirectDraws ? ", direct_triangles=" : ", triangles=")
            << triangles << " | output " << output << " | frames=" << frame
            << ", presented=" << (live ? frame : 0) << ", host_waits=" << jobs.waits
            << ", image_copies=" << imageCopies << ", image_copy_bytes=" << imageCopyBytes
            << ", readback=" << (live ? 0 : shown.width * shown.height * 4) << " B\n";
}
