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
  if (kind == Surface::Depth32)
    return depthFormat;
  return formats[int(kind) - int(Surface::Half)][channels / 2];
}

struct Image {
  vk::UniqueDeviceMemory memory;
  vk::UniqueImage image;
  vk::UniqueImageView view, first;  // All levels, and level 0 alone.
  std::array<vk::UniqueImageView, 2> cubes{};  // The same, as the faces of a cube. Made at the first use.
  vk::ImageSubresourceRange range;
  vk::Extent2D extent;
  vk::Format format;
  size_t bytes;
  uint32_t layers;  // Zero without a layer axis.
  bool filtered = false;  // The other levels match level 0.
  Layout layout = Layout::eUndefined;
  vk::PipelineStageFlags stage = Stage::eTopOfPipe;
  vk::AccessFlags access{};
};

// A depth image can be tested and read in one draw.
Layout sampledLayout(const Image& img) {
  return img.format == depthFormat ? Layout::eDepthStencilReadOnlyOptimal : Layout::eShaderReadOnlyOptimal;
}

struct Target {
  Ref ref;
  Surface kind;
  Image resolved, samples;
  std::optional<Color> initial{};
  bool readable = false;

  // Its pixels are defined. Samples are not, so they still need the initial value.
  void define() {
    readable = true;
    if (!samples.image) initial.reset();
  }
};

struct Loop {
  std::string kind, source, depth;
  std::vector<std::string> colors, reads;
  vk::Extent2D tile;  // The pixels of one group, if it is not a row.
  std::vector<size_t> cubes;
  bool tested = false;  // The depth is only compared, not written.
  bool smooth = false;
  std::optional<size_t> instances;
  vk::CullModeFlags cull = vk::CullModeFlagBits::eNone;
  std::array<Buffer, GpuQueue::capacity> draws{};
  // An image parameter does not name its format, so a draw needs one pipeline for each set of formats.
  std::map<std::pair<std::vector<vk::Format>, Samples>, vk::UniquePipeline> pipelines;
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
    const bool shaded = op.kind == "color" || op.kind == "over" || op.kind == "add";
    if (shaded) {
      std::string names;
      fields >> names;
      std::istringstream list(names);
      for (std::string name; std::getline(list, name, ',');)
        op.colors.push_back(name.substr(name.find(':') + 1));
      op.smooth = names.starts_with("smooth:");
    }
    if (shaded || op.kind == "depth") {
      fields >> op.depth;
      op.tested = op.depth.starts_with("in:");
      op.depth = op.depth == "-" ? "" : op.depth.substr(op.tested ? 3 : 0);
    } else if (op.kind != "compute" && op.kind != "kernel")
      throw std::runtime_error("Unknown loop: " + line);
    if (!fields)
      throw std::runtime_error("Missing loop source or target: " + line);
    for (std::string name; fields >> name;) {
      if (name.starts_with('@') && (shaded || op.kind == "depth")) {
        op.instances = std::stoul(name.substr(1));
        continue;
      }
      if (name.starts_with('!')) {
        op.cull = name == "!front" ? vk::CullModeFlagBits::eBack : vk::CullModeFlagBits::eFront;
        continue;
      }
      if (name.starts_with('/')) {
        std::istringstream size(name.substr(1));
        char x;
        size >> op.tile.width >> x >> op.tile.height;
        continue;
      }
      if (name.starts_with('#')) {
        op.cubes.push_back(std::stoul(name.substr(1)));
        continue;
      }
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
    throw std::runtime_error("Cannot read " + path.string());
  std::vector<uint32_t> words(size / 4);
  if (size && !file.seekg(0).read(reinterpret_cast<char*>(words.data()), size))
    throw std::runtime_error("Cannot read " + path.string());
  return words;
}

vk::UniqueShaderModule shader(vk::Device dev, const std::filesystem::path& path) {
  const auto code = readWords(path);
  if (code.size() < 5)
    throw std::runtime_error("Cannot read " + path.string());
  return dev.createShaderModuleUnique({.codeSize = code.size() * 4, .pCode = code.data()});
}

vk::UniquePipeline graphics(vk::Device dev, vk::PipelineLayout layout, const std::filesystem::path& module,
                            const std::string& id, const Loop& loop, const std::vector<vk::Format>& formats,
                            Samples samples) {
  auto vs = shader(dev, module / (id + ".vert.spv"));
  vk::UniqueShaderModule fs;
  if (!formats.empty())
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
      .cullMode = loop.cull, .frontFace = vk::FrontFace::eCounterClockwise, .lineWidth = 1.0f};
  vk::PipelineMultisampleStateCreateInfo msaa{.rasterizationSamples = samples};
  vk::PipelineDepthStencilStateCreateInfo depth{
      .depthTestEnable = !loop.depth.empty(),
      .depthWriteEnable = !loop.depth.empty() && !loop.tested,
      .depthCompareOp = loop.kind == "load" ? vk::CompareOp::eAlways : vk::CompareOp::eLess};
  // Colors are premultiplied. Adding light keeps the alpha of the target.
  using Factor = vk::BlendFactor;
  const bool over = loop.kind == "over";
  vk::PipelineColorBlendAttachmentState output{
      .blendEnable = over || loop.kind == "add",
      .srcColorBlendFactor = Factor::eOne,
      .dstColorBlendFactor = over ? Factor::eOneMinusSrcAlpha : Factor::eOne,
      .srcAlphaBlendFactor = over ? Factor::eOne : Factor::eZero,
      .dstAlphaBlendFactor = over ? Factor::eOneMinusSrcAlpha : Factor::eOne,
      .colorWriteMask = vk::ColorComponentFlags(15)};
  std::vector outputs(formats.size(), output);
  vk::PipelineColorBlendStateCreateInfo blend{.attachmentCount = uint32_t(formats.size()),
                                              .pAttachments = outputs.data()};
  vk::DynamicState states[] = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamic{.dynamicStateCount = 2, .pDynamicStates = states};
  vk::PipelineRenderingCreateInfo rendering{
      .colorAttachmentCount = uint32_t(formats.size()),
      .pColorAttachmentFormats = formats.data(),
      .depthAttachmentFormat = loop.depth.empty() ? vk::Format::eUndefined : depthFormat};
  vk::GraphicsPipelineCreateInfo info{.pNext = &rendering,
                                      .stageCount = fs ? 2u : 1u,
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
                   Samples samples = Samples::e1, uint32_t layers = 0, uint32_t levels = 1) {
    const bool cube = layers == 6 && w == h;
    auto img = dev.createImageUnique({.flags = cube ? vk::ImageCreateFlagBits::eCubeCompatible : vk::ImageCreateFlags{},
                                      .imageType = vk::ImageType::e2D,
                                      .format = fmt,
                                      .extent = {w, h, 1},
                                      .mipLevels = levels,
                                      .arrayLayers = std::max(layers, 1u),
                                      .samples = samples,
                                      .usage = usage});
    auto req = dev.getImageMemoryRequirements(*img);
    auto mem = allocate(req, vk::MemoryPropertyFlagBits::eDeviceLocal);
    imageBytes += req.size;
    dev.bindImageMemory(*img, *mem, 0);
    vk::ImageSubresourceRange range{fmt == depthFormat ? Aspect::eDepth : Aspect::eColor, 0, 1, 0,
                                    std::max(layers, 1u)};
    auto view = [&] {
      return dev.createImageViewUnique({.image = *img,
                                        .viewType = layers ? vk::ImageViewType::e2DArray : vk::ImageViewType::e2D,
                                        .format = fmt,
                                        .subresourceRange = range});
    };
    auto first = view();
    range.levelCount = levels;
    auto all = view();
    return Image{std::move(mem), std::move(img), std::move(all), std::move(first), {}, range, {w, h}, fmt,
                 size_t(req.size), layers};
  };

  const auto limits = gpu.getProperties().limits;
  auto globals = readWords(module / "globals.bin");
  // The compiler reads a larger block from a buffer. See PUSH_BYTES in compiler/layout.py.
  const auto globalBytes = uint32_t(globals.size() * 4);
  const bool buffered = globalBytes > 128;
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
  std::map<size_t, Loop> loads;  // For each smooth batch, the draw that fills its samples.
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
                     vk::Format format = {}, uint32_t layers = 0, uint32_t levels = 1) {
    const bool sized = kind > Surface::Shadow;
    // The next GPU use is ordered after this slot's previous users by Schedule.
    for (auto& target : targets) {
      if (target.ref.use_count() == 1 && target.kind == kind &&
          (!sized || (target.resolved.extent == extent && target.resolved.format == format &&
                      target.resolved.layers == layers && target.resolved.range.levelCount == levels))) {
        target.ref->name = name;
        return target.ref;
      }
    }
    dropImages(jobs.issued);
    size_t waiting = 0;
    for (const auto& t : targets)
      if (t.kind > Surface::Shadow && t.ref.use_count() == 1)
        waiting += t.resolved.bytes;
    if (waiting > waitingBytes) {
      jobs.wait(jobs.issued);
      dropImages(jobs.issued);
    }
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
      if (layers > limits.maxImageArrayLayers)
        throw std::runtime_error("VG E0202  Images exceeds the device limit of " +
                                 std::to_string(limits.maxImageArrayLayers) + " layers");
      vk::ImageUsageFlags usage{};
      if (format == depthFormat)
        usage |= Usage::eDepthStencilAttachment;
      else if (!computeOnly)
        usage |= Usage::eColorAttachment;
      if (kind != Surface::Samples)
        usage |= Usage::eSampled | Usage::eTransferSrc | Usage::eTransferDst;
      if (kind != Surface::Samples && kind != Surface::Srgb8 && kind != Surface::Depth32)
        usage |= Usage::eStorage;
      t.resolved = image(extent.width, extent.height, format, usage,
                         kind == Surface::Samples ? Samples::e4 : Samples::e1, layers, levels);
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
  if (maxReads > limits.maxPerStageDescriptorSampledImages)
    throw std::runtime_error("Too many images sampled in one loop");
  if (storageImages > limits.maxPerStageDescriptorStorageImages)
    throw std::runtime_error("Too many images written in one loop");
  const auto everywhere = Shader::eCompute | Shader::eVertex | Shader::eFragment;
  std::vector<vk::DescriptorSetLayoutBinding> bindings{
      {0, Type::eStorageBuffer, 1, Shader::eCompute | Shader::eVertex}};
  if (storageSlots + buffered >
      std::min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers))
    throw std::runtime_error("Too many Array arguments for one GPU function");
  for (uint32_t i = 1; i < storageSlots; ++i)
    bindings.push_back({i, Type::eStorageBuffer, 1, everywhere});
  for (uint32_t i = 0; i < maxReads; ++i)
    bindings.push_back({storageSlots + i, Type::eSampledImage, 1, everywhere});
  for (uint32_t i = 0; i < storageImages; ++i)
    bindings.push_back({storageSlots + maxReads + i, Type::eStorageImage, 1, Shader::eCompute});
  auto descriptors = dev.createDescriptorSetLayoutUnique(
      {.bindingCount = uint32_t(bindings.size()), .pBindings = bindings.data()});
  // Set 1 holds one fixed sampler for each of sample, tile and depth images, then a large block of globals.
  // See SAMPLERS in compiler/spirv.py.
  auto newSampler = [&](vk::Filter filter, vk::SamplerAddressMode edge) {
    return dev.createSamplerUnique({.magFilter = filter,
                                    .minFilter = filter,
                                    .mipmapMode = vk::SamplerMipmapMode::eLinear,
                                    .addressModeU = edge,
                                    .addressModeV = edge,
                                    .maxLod = VK_LOD_CLAMP_NONE});
  };
  const auto clamp = vk::SamplerAddressMode::eClampToEdge;
  const vk::UniqueSampler samplers[] = {newSampler(vk::Filter::eLinear, clamp),
                                        newSampler(vk::Filter::eLinear, vk::SamplerAddressMode::eRepeat),
                                        newSampler(vk::Filter::eNearest, clamp)};
  std::vector<vk::DescriptorSetLayoutBinding> fixed;
  for (const auto& s : samplers)
    fixed.push_back({uint32_t(fixed.size()), Type::eSampler, 1, everywhere, &*s});
  if (buffered)
    fixed.push_back({uint32_t(fixed.size()), Type::eStorageBufferDynamic, 1, everywhere});
  auto samplerLayout = dev.createDescriptorSetLayoutUnique(
      {.bindingCount = uint32_t(fixed.size()), .pBindings = fixed.data()});
  const vk::DescriptorSetLayout setLayouts[] = {*descriptors, *samplerLayout};
  std::vector<vk::DescriptorPoolSize> sizes{{Type::eStorageBuffer, setCount * storageSlots},
                                            {Type::eSampler, uint32_t(std::size(samplers))}};
  if (buffered)
    sizes.push_back({Type::eStorageBufferDynamic, 1});
  if (maxReads)
    sizes.push_back({Type::eSampledImage, setCount * maxReads});
  if (storageImages)
    sizes.push_back({Type::eStorageImage, setCount * storageImages});
  auto pool = dev.createDescriptorPoolUnique(
      {.maxSets = setCount + 1, .poolSizeCount = uint32_t(sizes.size()), .pPoolSizes = sizes.data()});
  auto newSet = [&](vk::DescriptorSetLayout kind) {
    return dev.allocateDescriptorSets({.descriptorPool = *pool, .descriptorSetCount = 1, .pSetLayouts = &kind})[0];
  };
  const auto samplerSet = newSet(*samplerLayout);
  vk::PushConstantRange range{everywhere, 0, globalBytes};
  auto layout = dev.createPipelineLayoutUnique({.setLayoutCount = 2,
                                                .pSetLayouts = setLayouts,
                                                .pushConstantRangeCount = globals.empty() || buffered ? 0u : 1u,
                                                .pPushConstantRanges = &range});
  auto commands = dev.createCommandPoolUnique({.queueFamilyIndex = family});
  auto presentCmd =
      dev.allocateCommandBuffers({.commandPool = *commands, .commandBufferCount = 1})[0];
  // Track the last use of each physical image. Only consecutive reads need no barrier.
  auto use = [&](vk::CommandBuffer cmd, Image& img, Layout after, vk::PipelineStageFlags to,
                 vk::AccessFlags dst) {
    if (img.layout == after && after == sampledLayout(img))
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
                         vk::DeviceSize bytes = VK_WHOLE_SIZE, Type type = Type::eStorageBuffer) {
    vk::DescriptorBufferInfo storage{*buffer.buffer, 0, bytes};
    vk::WriteDescriptorSet write{.dstSet = set,
                                 .dstBinding = slot,
                                 .descriptorCount = 1,
                                 .descriptorType = type,
                                 .pBufferInfo = &storage};
    dev.updateDescriptorSets(write, {});
  };
  // Every job slot has its own copy of the block. The slot is free again when its job is complete.
  const auto align = uint32_t(limits.minStorageBufferOffsetAlignment);
  const uint32_t blockBytes = (globalBytes + align - 1) / align * align;
  Buffer blocks;
  std::byte* blockData = nullptr;
  if (buffered) {
    blocks = buffer(size_t(blockBytes) * GpuQueue::capacity, vk::BufferUsageFlagBits::eStorageBuffer);
    blockData = static_cast<std::byte*>(dev.mapMemory(*blocks.memory, 0, VK_WHOLE_SIZE));
    bindStorage(samplerSet, uint32_t(std::size(samplers)), blocks, blockBytes, Type::eStorageBufferDynamic);
  }
  // Reads may follow in any shader stage without another barrier.
  const vk::PipelineStageFlags shaders =
      computeOnly ? Stage::eComputeShader : Stage::eVertexShader | Stage::eFragmentShader | Stage::eComputeShader;
  const vk::PipelineStageFlags tests = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
  auto read = [&](vk::CommandBuffer cmd, Image& img) {
    if (img.format == depthFormat && !computeOnly)
      use(cmd, img, sampledLayout(img), shaders | tests, Access::eShaderRead | Access::eDepthStencilAttachmentRead);
    else
      use(cmd, img, sampledLayout(img), shaders, Access::eShaderRead);
  };
  // A clear can be folded into the next loadOp. A sample or presentation may
  // be the first observer instead. Preserve the initial value for MSAA loads.
  auto readable = [&](vk::CommandBuffer cmd, Target& t) -> Image& {
    if (t.kind == Surface::Depth)
      throw std::runtime_error("Cannot sample camera depth " + t.ref->name);
    auto& img = t.resolved;
    if (!t.readable) {
      use(cmd, img, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
      if (img.format != depthFormat)
        cmd.clearColorImage(*img.image, img.layout, vk::ClearColorValue{t.initial.value()},
                            img.range);
      else
        cmd.clearDepthStencilImage(*img.image, img.layout, {t.initial.value()[0], 0}, img.range);
      t.define();
    }
    return img;
  };
  ArrayStore arrays(dev, jobs, schedule, buffer, limits.maxStorageBufferRange, options.storage, deviceOnlyTypes != 0);
  for (size_t i = 0; i < loops.size(); ++i) {
    auto& loop = loops[i];
    auto id = std::to_string(i);
    if (options.report)
      std::cout << i << " " << loop.kind << " " << loop.source << '\n';
    if (loop.kind == "compute" || loop.kind == "kernel") {
      auto kernel = shader(dev, module / (id + ".comp.spv"));
      vk::ComputePipelineCreateInfo cs{
          .stage = {.stage = Shader::eCompute, .module = *kernel, .pName = "main"},
          .layout = *layout};
      loop.pipelines[{}] = std::move(dev.createComputePipelineUnique({}, cs).value);
    }
  }

  // A recording slot is safe to update after its previous submission completes.
  // Resolve even mesh and sampler descriptors again: the actuals may have changed.
  auto bindingsFor = [&](Loop& loop, size_t slot, Arrays args, auto&& resolved, auto&& mesh) {
    auto& set = loop.sets[slot];
    if (!set)
      set = newSet(*descriptors);
    if (loop.kind != "kernel") {
      const auto& vertices = mesh(loop);
      bindStorage(set, 0, arrays.buffer(vertices.storage->slot), vertices.count * vertices.stride);
    }
    // The compiler numbers the bindings of each kind in this order.
    uint32_t index = arrayBase, fetched = storageSlots, stored = storageSlots + maxReads;
    auto bindImage = [&](const Ref& ref, bool read, bool cube = false) {
      auto& img = targets.at(ref->slot).resolved;
      auto& faces = img.cubes[img.filtered];
      if (cube && !faces) {
        auto range = img.range;
        if (!img.filtered) range.levelCount = 1;
        faces = dev.createImageViewUnique({.image = *img.image,
                                           .viewType = vk::ImageViewType::eCube,
                                           .format = img.format,
                                           .subresourceRange = range});
      }
      vk::DescriptorImageInfo info{{}, cube ? *faces : img.filtered ? *img.view : *img.first,
                                   read ? sampledLayout(img) : Layout::eGeneral};
      vk::WriteDescriptorSet write{.dstSet = set,
                                   .dstBinding = read ? fetched++ : stored++,
                                   .descriptorCount = 1,
                                   .descriptorType = read ? Type::eSampledImage : Type::eStorageImage,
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
    for (auto i : loop.cubes)
      bindImage(args.begin()[i].view.storage, true, true);
    if (loop.smooth) {
      for (const auto& name : loop.colors)
        bindImage(resolved(name), true);
      if (!loop.depth.empty())
        bindImage(resolved(loop.depth), true);
    }
    return std::array{set, samplerSet};
  };

  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  size_t frame = 0, dispatches = 0, triangles = 0, passes = 0, draws = 0;
  size_t indirectDispatches = 0, indirectDraws = 0, imageCopies = 0, imageCopyBytes = 0;
  uint64_t frameStart = 0;
  auto shown = screen;
  bool active = false, presented = false, finished = false;
  Ref implicit;
  std::string output;
  Frames frames{.values = std::as_writable_bytes(std::span(globals)),
                .batchCount = schedule.batches.size()};
  frames.lengthWords = sizeof(vk::DispatchIndirectCommand) / sizeof(int) + 1;
  frames.workgroupSize = int(workgroupSize);
  auto mostItems = [&](int axis, uint32_t group) {
    return int(std::min<uint64_t>(INT32_MAX, uint64_t(limits.maxComputeWorkGroupCount[axis]) * group));
  };
  frames.maxItems = mostItems(0, workgroupSize);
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
    const auto [layers, h, w] = shape.rank > 2 ? shape.at : std::array{0, shape.at[0], shape.at[1]};
    auto ref = acquire(name, kind, {uint32_t(w), uint32_t(h)}, pixelFormat(kind, channels), uint32_t(layers));
    auto& t = targets.at(ref->slot);
    t.initial = Color{kind == Surface::Depth32 ? 1.0f : 0.0f};
    t.readable = false;
    const bool full = kind == Surface::Float || kind == Surface::Depth32;
    const size_t texel = channels * (full ? 4 : kind == Surface::Half ? 2 : 1);
    return ArrayView{ref, std::max(layers, 1) * h * w, texel, ArrayRole::Image, {}, {}, shape};
  };
  frames.nextImage = [&](const ArrayView& src, bool preserve) {
    const auto& from = targets.at(src.storage->slot);
    const auto initial = from.readable ? std::nullopt : from.initial;
    ArrayView dst{acquire(src.storage->name, from.kind, from.resolved.extent, from.resolved.format, from.resolved.layers),
                  src.count, src.stride, src.role, {}, {}, src.shape};
    auto& to = targets.at(dst.storage->slot);
    to.initial = initial;
    to.readable = !initial;
    if (!preserve || initial)
      return dst;
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {}, [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        auto& a = readable(cmd, targets.at(src.storage->slot));
        auto& b = targets.at(dst.storage->slot).resolved;
        use(cmd, a, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
        use(cmd, b, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
        vk::ImageCopy copy{.srcSubresource = {a.range.aspectMask, 0, 0, a.range.layerCount},
                           .dstSubresource = {a.range.aspectMask, 0, 0, a.range.layerCount},
                           .extent = {a.extent.width, a.extent.height, 1}};
        cmd.copyImage(*a.image, a.layout, *b.image, b.layout, copy);
        arrays.imageCopy(size_t(src.count) * src.stride);
      });
    });
    return dst;
  };
  frames.setLayer = [&](const ArrayView& dst, int i, const ArrayView& src) {
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::ReadWrite}}, {}, [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        auto& a = readable(cmd, targets.at(src.storage->slot));
        auto& b = readable(cmd, targets.at(dst.storage->slot));
        use(cmd, a, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
        use(cmd, b, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
        const vk::Offset3D end{int(a.extent.width), int(a.extent.height), 1};
        // A blit also converts between formats.
        vk::ImageBlit blit{.srcSubresource = {Aspect::eColor, 0, 0, 1},
                           .srcOffsets = {{vk::Offset3D{}, end}},
                           .dstSubresource = {Aspect::eColor, 0, uint32_t(i), 1},
                           .dstOffsets = {{vk::Offset3D{}, end}}};
        cmd.blitImage(*a.image, a.layout, *b.image, b.layout, blit, vk::Filter::eNearest);
        b.filtered = false;
        arrays.imageCopy(size_t(src.count) * dst.stride);
      });
    });
  };
  frames.levels = [&](const ArrayView& src) {
    auto& from = targets.at(src.storage->slot);
    const auto size = from.resolved.extent;
    const auto levels = uint32_t(std::bit_width(std::max(size.width, size.height)));
    const auto kind = from.kind == Surface::Color ? Surface::Srgb8 : from.kind;
    auto dst = src;
    dst.role = ArrayRole::Image;
    dst.version.reset();
    dst.storage = acquire(src.storage->name, kind, size, from.resolved.format, from.resolved.layers, levels);
    targets.at(dst.storage->slot).define();
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {}, [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        auto& a = readable(cmd, targets.at(src.storage->slot));
        auto& b = targets.at(dst.storage->slot).resolved;
        const auto layers = b.range.layerCount;
        use(cmd, a, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
        use(cmd, b, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
        vk::ImageCopy copy{.srcSubresource = {Aspect::eColor, 0, 0, layers},
                           .dstSubresource = {Aspect::eColor, 0, 0, layers},
                           .extent = {size.width, size.height, 1}};
        cmd.copyImage(*a.image, a.layout, *b.image, b.layout, copy);
        auto side = [&](uint32_t k) {
          return vk::Offset3D{int(std::max(size.width >> k, 1u)), int(std::max(size.height >> k, 1u)), 1};
        };
        for (uint32_t k = 1; k <= levels; ++k) {
          vk::ImageMemoryBarrier done{.srcAccessMask = Access::eTransferWrite,
                                      .dstAccessMask = Access::eTransferRead,
                                      .oldLayout = Layout::eTransferDstOptimal,
                                      .newLayout = Layout::eTransferSrcOptimal,
                                      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                      .image = *b.image,
                                      .subresourceRange = {Aspect::eColor, k - 1, 1, 0, layers}};
          cmd.pipelineBarrier(Stage::eTransfer, Stage::eTransfer, {}, {}, {}, done);
          if (k == levels)
            break;
          vk::ImageBlit blit{.srcSubresource = {Aspect::eColor, k - 1, 0, layers},
                             .srcOffsets = {{vk::Offset3D{}, side(k - 1)}},
                             .dstSubresource = {Aspect::eColor, k, 0, layers},
                             .dstOffsets = {{vk::Offset3D{}, side(k)}}};
          cmd.blitImage(*b.image, Layout::eTransferSrcOptimal, *b.image, Layout::eTransferDstOptimal, blit,
                        vk::Filter::eLinear);
        }
        b.layout = Layout::eTransferSrcOptimal;
        b.access = Access::eTransferRead;
        b.filtered = true;
        arrays.imageCopy(size_t(src.count) * src.stride);
      });
    });
    return dst;
  };
  frames.reset = [&](const Ref& ref, Color initial) {
    auto& t = targets.at(ref->slot);
    if (t.resolved.format == depthFormat && !(initial[0] >= 0 && initial[0] <= 1))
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
    if (live && !presented && implicit)
      observe(implicit);
  };
  frames.next = [&] {
    finishFrame();
    finished = finished || (limit && frame >= limit) || (live && !window.poll());
    if (finished)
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
    const auto [across, down] = loop.tile;
    const auto shape = across ? frames.diag.current.range : Index(count ? *count : 0);
    const auto most = across ? Index(mostItems(1, down), mostItems(0, across)) : Index(frames.maxItems);
    if (loop.kind == "kernel" && (shape.at[0] > most.at[0] || shape.at[1] > most.at[1]))
      frames.fail("VG E0202  Too many iterations for one dispatch (" + std::string(across ? "shape " : "count ") +
                  shape.show() + ", limit " + most.show() + ")", nullptr);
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
    // The targets of a draw, all of one size.
    const bool drawing = !loop.colors.empty() || !loop.depth.empty();
    // Four samples per pixel only live during the draw. The images hold their average.
    std::vector<Ref> scratch;
    auto multisampled = [&](const std::string& name) {
      const auto& pixels = targets.at(schedule.resolve(bindings, name)->slot);
      if (pixels.kind <= Surface::Shadow)
        frames.fail("VG E0102  smooth expects images created with lengths, not " + name, nullptr);
      scratch.push_back(acquire("samples", Surface::Samples, pixels.resolved.extent, pixels.resolved.format));
    };
    if (loop.smooth) {
      std::ranges::for_each(loop.colors, multisampled);
      if (!loop.depth.empty()) multisampled(loop.depth);
    }
    std::vector<Target*> colors;
    std::vector<vk::Format> formats;
    Target* depth = nullptr;
    vk::Extent2D extent;
    auto rate = Samples::e1;
    auto attach = [&](const std::string& name) {
      auto& t = targets.at(schedule.resolve(bindings, name)->slot);
      const auto size = t.resolved.extent;
      const auto count = t.kind <= Surface::Depth ? samples : Samples::e1;
      if (!extent.width) {
        extent = size;
        rate = loop.smooth ? Samples::e4 : count;
      }
      if (size != extent)
        frames.fail("VG E0202  Targets have different sizes (" + std::to_string(extent.height) + " x " +
                    std::to_string(extent.width) + " vs " + std::to_string(size.height) + " x " +
                    std::to_string(size.width) + ")", nullptr);
      if (count != rate && !loop.smooth)
        frames.fail("VG E0102  Cannot draw into " + t.ref->name + " together with a target of the other kind",
                    nullptr);
      return &t;
    };
    for (const auto& name : loop.colors) {
      auto& t = *colors.emplace_back(attach(name));
      formats.push_back(t.resolved.format);
      if (loop.kind != "color" && !(gpu.getFormatProperties(formats.back()).optimalTilingFeatures &
                                    vk::FormatFeatureFlagBits::eColorAttachmentBlend))
        frames.fail("VG E0102  This device cannot blend into the format of " + t.ref->name, nullptr);
    }
    if (colors.size() > limits.maxColorAttachments)
      frames.fail("VG E0102  This device draws into " + std::to_string(limits.maxColorAttachments) +
                  " images at once, not " + std::to_string(colors.size()), nullptr);
    if (!loop.depth.empty()) {
      const auto& ref = schedule.resolve(bindings, loop.depth);
      const auto kind = targets.at(ref->slot).kind;
      if (kind != Surface::Depth32 && kind != (colors.empty() ? Surface::Shadow : Surface::Depth))
        throw std::runtime_error("Wrong depth extent for " + ref->name +
                                 (colors.empty() ? ": expected shadowSize" : ": expected size"));
      depth = attach(loop.depth);
    }
    auto checkFeedback = [&](const Ref& ref) {
      const bool written = std::ranges::any_of(colors, [&](auto* t) { return t->ref == ref; });
      if (written || (depth && depth->ref == ref && !loop.tested))
        throw std::runtime_error(std::string(function) + ": image feedback on " + ref->name);
    };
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
        const auto offset = uint32_t(slot) * blockBytes;
        const vk::ArrayProxy<const uint32_t> offsets(buffered, &offset);
        if (buffered)
          std::memcpy(blockData + offset, globals.data(), globalBytes);
        else if (!globals.empty())
          cmd.pushConstants(*layout, range.stageFlags, 0, range.size, globals.data());
        for (const auto& arg : args) {
          if (!arg.view.image())
            continue;
          auto& t = targets.at(arg.view.storage->slot);
          if (arg.writesEach && arg.access == AccessMode::Write && count && *count == arg.view.count)
            t.define();  // Every pixel gets a new value.
          auto& img = readable(cmd, t);
          if (arg.access == AccessMode::Read) {
            read(cmd, img);
            continue;
          }
          img.filtered = false;
          use(cmd, img, Layout::eGeneral, shaders, Access::eShaderRead | Access::eShaderWrite);
        }
        auto fetch = [&](const Loop& op) {
          for (const auto& name : op.reads)
            read(cmd, readable(cmd, targets.at(resolved(name)->slot)));
        };
        if (!drawing) {
          fetch(loop);
          cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0,
                                 bindingsFor(loop, slot, args, resolved, mesh), offsets);
          cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *loop.pipelines.at({}));
          if (across) {
            cmd.dispatch(1 + (shape.at[1] - 1) / across, 1 + (shape.at[0] - 1) / down, 1);
          } else if (count) {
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
            checkFeedback(ref);
          }
          fetch(draw);
        }
        for (const auto& arg : args)
          checkFeedback(arg.view.storage);
        auto attachment = [](Target& t, Image& img) {
          vk::RenderingAttachmentInfo result{.imageView = *img.first,
                                             .imageLayout = img.layout,
                                             .loadOp = t.initial ? vk::AttachmentLoadOp::eClear
                                                                 : vk::AttachmentLoadOp::eLoad,
                                             .storeOp = vk::AttachmentStoreOp::eStore};
          if (t.initial) {
            if (img.format != depthFormat)
              result.clearValue.color = vk::ClearColorValue{*t.initial};
            else
              result.clearValue.depthStencil = vk::ClearDepthStencilValue{(*t.initial)[0], 0};
            t.initial.reset();
          }
          t.readable = true;
          return result;
        };
        auto pipelineFor = [&](Loop& op, const std::string& id) {
          auto& pipeline = op.pipelines[{formats, rate}];
          if (!pipeline)
            pipeline = graphics(dev, *layout, module, id, op, formats, rate);
          return *pipeline;
        };
        std::vector<std::array<vk::DescriptorSet, 2>> sets;
        for (auto j = batch.begin; j < batch.end; ++j)
          sets.push_back(bindingsFor(loops[j], slot, args, resolved, mesh));
        auto render = [&](const auto& outputs, const auto& zOut, auto&& body) {
          const vk::Rect2D rect{{}, extent};
          cmd.beginRendering({.renderArea = rect,
                              .layerCount = 1,
                              .colorAttachmentCount = uint32_t(outputs.size()),
                              .pColorAttachments = outputs.data(),
                              .pDepthAttachment = depth ? &zOut : nullptr});
          cmd.setViewport(0, vk::Viewport{0, 0, float(extent.width), float(extent.height), 0, 1});
          cmd.setScissor(0, rect);
          body();
          cmd.endRendering();
        };
        auto write = [&](Image& img) {
          img.filtered = false;
          // Resolving a depth image is a color output for synchronization.
          const auto output = Stage::eColorAttachmentOutput;
          const auto color = Access::eColorAttachmentRead | Access::eColorAttachmentWrite;
          if (img.format != depthFormat)
            use(cmd, img, Layout::eColorAttachmentOptimal, output, color);
          else
            use(cmd, img, Layout::eDepthStencilAttachmentOptimal, loop.smooth ? tests | output : tests,
                Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite |
                    (loop.smooth ? color : vk::AccessFlags{}));
        };
        std::vector<Target*> all = colors;
        if (depth)
          all.push_back(depth);
        const auto sample = [&](size_t i) -> Image& { return targets.at(scratch[i]->slot).resolved; };
        std::vector<vk::RenderingAttachmentInfo> outputs;
        vk::RenderingAttachmentInfo zOut{};
        // Unless every image was just cleared, its pixels are the starting value of all samples.
        if (loop.smooth && (loop.tested || !std::ranges::all_of(all, [](auto* t) { return t->initial.has_value(); }))) {
          for (size_t i = 0; i < all.size(); ++i) {
            read(cmd, readable(cmd, *all[i]));
            write(sample(i));
            outputs.push_back({.imageView = *sample(i).view,
                               .imageLayout = sample(i).layout,
                               .loadOp = vk::AttachmentLoadOp::eDontCare,
                               .storeOp = vk::AttachmentStoreOp::eStore});
          }
          if (depth) {
            zOut = outputs.back();
            outputs.pop_back();
          }
          auto& load = loads[batch.begin];
          load.kind = "load";
          load.depth = loop.depth;
          render(outputs, zOut, [&] {
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             pipelineFor(load, std::to_string(batch.begin) + ".load"));
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *layout, 0, sets[0], offsets);
            cmd.draw(3, 1, 0, 0);
          });
          outputs.clear();
        }
        for (size_t i = 0; i < all.size(); ++i) {
          auto& t = *all[i];
          const bool color = t.resolved.format != depthFormat;
          if (t.kind == Surface::Depth32 && loop.tested && !loop.smooth) {
            read(cmd, readable(cmd, t));
            zOut = attachment(t, t.resolved);
            zOut.storeOp = vk::AttachmentStoreOp::eNone;
            continue;
          }
          auto* samples = loop.smooth ? &sample(i) : t.samples.image ? &t.samples : nullptr;
          auto& img = samples ? *samples : t.resolved;
          write(img);
          auto result = attachment(t, img);
          if (samples && (color || !loop.tested)) {
            write(t.resolved);
            result.resolveMode = color ? vk::ResolveModeFlagBits::eAverage : vk::ResolveModeFlagBits::eSampleZero;
            result.resolveImageView = *t.resolved.first;
            result.resolveImageLayout = t.resolved.layout;
          }
          if (loop.smooth)
            result.storeOp = vk::AttachmentStoreOp::eDontCare;
          if (color)
            outputs.push_back(result);
          else
            zOut = result;
        }
        if (!colors.empty() && !presented && (function.empty() || schedule.globals.contains(batch.output)))
          implicit = resolved(batch.output);
        render(outputs, zOut, [&] {
          for (auto j = batch.begin; j < batch.end; ++j) {
            auto& draw = loops[j];
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipelineFor(draw, std::to_string(j)));
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *layout, 0, sets[j - batch.begin], offsets);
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
        });
      });
    });
    for (const auto& ref : scratch)
      ref->access.record(AccessMode::Write, jobs.issued);
  };

  auto began = Clock::now();
  try {
    program(frames);
    finishFrame();
    if (!live && !computeOnly) {
      if (!presented && implicit)
        observe(implicit);
      if (output.empty())
        throw std::runtime_error("CPU main finished without presenting an image");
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
            << unsigned(samples) << "x | globals=" << globalBytes << " B | meshes=" << meshes.size()
            << ", upload " << uploaded << " B | dispatches=" << dispatches << ", draws=" << draws
            << ", passes=" << passes << (indirectDraws ? ", direct_triangles=" : ", triangles=")
            << triangles << " | output " << output << " | frames=" << frame
            << ", presented=" << (live ? frame : 0) << ", host_waits=" << jobs.waits
            << ", image_copies=" << imageCopies << ", image_copy_bytes=" << imageCopyBytes
            << ", readback=" << (live ? 0 : shown.width * shown.height * 4) << " B\n";
}
