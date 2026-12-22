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
#include <chrono>
#include <optional>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "queue.hpp"
#include "schedule.hpp"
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

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
};

struct Mesh {
  Buffer storage;
  uint32_t count;
};

struct Image {
  vk::UniqueDeviceMemory memory;
  vk::UniqueImage image;
  vk::UniqueImageView view;
  vk::ImageSubresourceRange range;
  vk::Extent2D extent;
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

struct Allocation {
  ArrayView view;
  Buffer buffer;
};

struct Loop {
  std::string kind, source, color, depth;
  std::vector<std::string> reads;
  std::optional<size_t> instances;
  std::array<Buffer, GpuQueue::capacity> draws{};
  vk::UniquePipeline pipeline;
  std::array<vk::DescriptorSet, GpuQueue::capacity> sets{};
};

// Mesh rows describe consecutive slices of meshes.bin. Only loop rows select shaders.
std::vector<Loop> read_plan(Schedule& schedule, uint32_t& arraySlots, auto&& loadMesh) {
  std::ifstream file("plan.txt");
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

std::vector<uint32_t> readWords(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  auto size = std::streamoff(file.tellg());
  if (size < 0 || size % 4)
    throw std::runtime_error(path);
  std::vector<uint32_t> words(size / 4);
  if (size && !file.seekg(0).read(reinterpret_cast<char*>(words.data()), size))
    throw std::runtime_error(path);
  return words;
}

vk::UniqueShaderModule shader(vk::Device dev, const std::string& path) {
  const auto code = readWords(path);
  if (code.size() < 5)
    throw std::runtime_error(path);
  return dev.createShaderModuleUnique({.codeSize = code.size() * 4, .pCode = code.data()});
}

vk::UniquePipeline graphics(vk::Device dev, vk::PipelineLayout layout, const std::string& id,
                            bool shaded, Samples samples) {
  auto vs = shader(dev, id + ".vert.spv");
  vk::UniqueShaderModule fs;
  if (shaded)
    fs = shader(dev, id + ".frag.spv");
  vk::PipelineShaderStageCreateInfo stages[] = {
      {.stage = Shader::eVertex, .module = *vs, .pName = "main"},
      {.stage = Shader::eFragment, .module = fs.get(), .pName = "main"}};
  // The vertex shader indexes the same storage array as the compute shader.
  vk::PipelineVertexInputStateCreateInfo inputs{};
  vk::PipelineInputAssemblyStateCreateInfo assembly{.topology =
                                                        vk::PrimitiveTopology::eTriangleList};
  vk::PipelineViewportStateCreateInfo viewport{.viewportCount = 1, .scissorCount = 1};
  vk::PipelineRasterizationStateCreateInfo raster{.lineWidth = 1.0f};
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

int main(int argc, char** argv) try {
  if (argc != 4)
    throw std::runtime_error("Run demo.py to compile a .vg file first");
  const bool live = std::string(argv[2]) == "window";
  const bool computeOnly = std::string(argv[2]) == "compute";
  const auto limit = std::stoul(argv[3]);
#ifndef _WIN32
  if (live)
    throw std::runtime_error("Window mode requires Windows. Use --headless.");
#endif
  vk::ApplicationInfo app{.pApplicationName = "VG", .apiVersion = VK_API_VERSION_1_3};
  const char* surfaceExtensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_KHR_win32_surface"};
  auto instance = vk::createInstanceUnique({.pApplicationInfo = &app,
                                            .enabledExtensionCount = live ? 2u : 0u,
                                            .ppEnabledExtensionNames = surfaceExtensions});
  Window window;
  auto surface = live ? window.open(*instance) : vk::UniqueSurfaceKHR{};
  vk::PhysicalDevice gpu;
  for (auto choice : instance->enumeratePhysicalDevices()) {
    auto info = choice.getProperties();
    if (std::string(info.deviceName.data()).find(argv[1]) != std::string::npos) {
      gpu = choice;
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
      .fragmentStoresAndAtomics = available.features.fragmentStoresAndAtomics};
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
  uint64_t allocated = 0;
  auto allocate = [&](vk::MemoryRequirements req, vk::MemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
      if ((req.memoryTypeBits & (1u << i)) &&
          (memory.memoryTypes[i].propertyFlags & flags) == flags) {
        allocated += req.size;
        return dev.allocateMemoryUnique({.allocationSize = req.size, .memoryTypeIndex = i});
      }
    throw std::runtime_error("No compatible Vulkan memory type");
  };
  auto buffer = [&](size_t size, vk::BufferUsageFlags usage) {
    auto b = dev.createBufferUnique({.size = size, .usage = usage});
    auto mem = allocate(dev.getBufferMemoryRequirements(*b),
                        vk::MemoryPropertyFlagBits::eHostVisible |
                            vk::MemoryPropertyFlagBits::eHostCoherent);
    dev.bindBufferMemory(*b, *mem, 0);
    return Buffer{std::move(mem), std::move(b)};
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
    auto mem =
        allocate(dev.getImageMemoryRequirements(*img), vk::MemoryPropertyFlagBits::eDeviceLocal);
    dev.bindImageMemory(*img, *mem, 0);
    vk::ImageSubresourceRange range{fmt == depthFormat ? Aspect::eDepth : Aspect::eColor, 0, 1, 0,
                                    1};
    auto view = dev.createImageViewUnique({.image = *img,
                                           .viewType = vk::ImageViewType::e2D,
                                           .format = fmt,
                                           .subresourceRange = range});
    return Image{std::move(mem), std::move(img), std::move(view), range, {w, h}};
  };

  const auto limits = gpu.getProperties().limits;
  auto globals = readWords("globals.bin");
  if (globals.size() > limits.maxPushConstantsSize / 4)
    throw std::runtime_error("Global variables need " + std::to_string(globals.size() * 4) +
                             " bytes, device supports " +
                             std::to_string(limits.maxPushConstantsSize));
  std::vector<Mesh> meshes;
  std::ifstream blob("meshes.bin", std::ios::binary);
  size_t uploaded = 0;
  uint32_t arraySlots = 0;
  Schedule schedule;
  auto loops =
      read_plan(schedule, arraySlots, [&](const std::string& name, uint32_t count, size_t bytes) {
        if (bytes > limits.maxStorageBufferRange || schedule.globals.contains(name + ".vertices"))
          throw std::runtime_error("Oversized or duplicate mesh: " + name);
        auto storage = buffer(bytes, vk::BufferUsageFlagBits::eStorageBuffer);
        auto dst = dev.mapMemory(*storage.memory, 0, bytes);
        blob.read(static_cast<char*>(dst), bytes);
        dev.unmapMemory(*storage.memory);
        if (!blob)
          throw std::runtime_error("Missing data in meshes.bin for " + name);
        schedule.globals[name + ".vertices"] = std::make_shared<Storage>(meshes.size(), name);
        meshes.push_back({std::move(storage), count});
        uploaded += bytes;
      });
  Buffer readback;
  if (!live && !computeOnly)
    readback = buffer(width * height * 4, vk::BufferUsageFlagBits::eTransferDst);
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
  auto acquire = [&](const std::string& name, Surface kind) {
    // The next GPU use is ordered after this slot's previous users by Schedule.
    for (auto& target : targets) {
      if (target.ref.use_count() == 1 && target.kind == kind) {
        target.ref->name = name;
        return target.ref;
      }
    }
    auto ref = std::make_shared<Storage>(targets.size(), name);
    auto& t = targets.emplace_back(Target{ref, kind, {}, {}});
    if (kind == Surface::Shadow)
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
    return ref;
  };

  using Type = vk::DescriptorType;
  if (!timeline.timelineSemaphore)
    throw std::runtime_error("VG requires timeline semaphores");
  const auto setCount = GpuQueue::capacity * std::max(1u, uint32_t(loops.size()));
  const uint32_t arrayBase =
      std::any_of(loops.begin(), loops.end(), [](const Loop& l) { return l.kind != "kernel"; });
  const auto storageSlots = std::max(arrayBase + arraySlots, 1u);
  uint32_t maxReads = 0;
  for (const auto& loop : loops)
    maxReads = std::max(maxReads, uint32_t(loop.reads.size()));
  if (maxReads >
      std::min(limits.maxPerStageDescriptorSampledImages, limits.maxPerStageDescriptorSamplers))
    throw std::runtime_error("Too many images sampled in one loop");
  std::vector<vk::DescriptorSetLayoutBinding> bindings{
      {0, Type::eStorageBuffer, 1, Shader::eCompute | Shader::eVertex}};
  if (storageSlots >
      std::min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers))
    throw std::runtime_error("Too many Array arguments for one GPU function");
  for (uint32_t i = 1; i < storageSlots; ++i)
    bindings.push_back(
        {i, Type::eStorageBuffer, 1, Shader::eCompute | Shader::eVertex | Shader::eFragment});
  for (uint32_t i = 0; i < maxReads; ++i)
    bindings.push_back({storageSlots + i, Type::eCombinedImageSampler, 1, Shader::eFragment});
  auto descriptors = dev.createDescriptorSetLayoutUnique(
      {.bindingCount = uint32_t(bindings.size()), .pBindings = bindings.data()});
  vk::DescriptorPoolSize sizes[] = {{Type::eStorageBuffer, setCount * storageSlots},
                                    {Type::eCombinedImageSampler, setCount * maxReads}};
  auto pool = dev.createDescriptorPoolUnique(
      {.maxSets = setCount, .poolSizeCount = maxReads ? 2u : 1u, .pPoolSizes = sizes});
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
  auto bindStorage = [&](vk::DescriptorSet set, uint32_t slot, const Buffer& buffer) {
    vk::DescriptorBufferInfo storage{*buffer.buffer, 0, VK_WHOLE_SIZE};
    vk::WriteDescriptorSet write{.dstSet = set,
                                 .dstBinding = slot,
                                 .descriptorCount = 1,
                                 .descriptorType = Type::eStorageBuffer,
                                 .pBufferInfo = &storage};
    dev.updateDescriptorSets(write, {});
  };
  // A clear can be folded into the next loadOp. A sample or presentation may
  // be the first observer instead. Preserve the initial value for MSAA loads.
  auto readable = [&](vk::CommandBuffer cmd, Target& t) -> Image& {
    if (t.kind == Surface::Depth)
      throw std::runtime_error("Cannot sample camera depth " + t.ref->name);
    auto& img = t.resolved;
    if (!t.readable) {
      use(cmd, img, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
      if (t.kind == Surface::Color)
        cmd.clearColorImage(*img.image, img.layout, vk::ClearColorValue{t.initial.value()},
                            img.range);
      else
        cmd.clearDepthStencilImage(*img.image, img.layout, {t.initial.value()[0], 0}, img.range);
      t.readable = true;
    }
    return img;
  };
  std::vector<Allocation> arrays;
  for (size_t i = 0; i < loops.size(); ++i) {
    auto& loop = loops[i];
    std::string id = std::to_string(i);
    std::cout << id << " " << loop.kind << " " << loop.source << '\n';
    if (loop.depth.empty()) {
      auto kernel = shader(dev, id + ".comp.spv");
      vk::ComputePipelineCreateInfo cs{
          .stage = {.stage = Shader::eCompute, .module = *kernel, .pName = "main"},
          .layout = *layout};
      loop.pipeline = std::move(dev.createComputePipelineUnique({}, cs).value);
    } else {
      const bool shaded = !loop.color.empty();
      loop.pipeline = graphics(dev, *layout, id, shaded, shaded ? samples : Samples::e1);
    }
  }

  // A recording slot is safe to update after its previous submission completes.
  // Resolve even mesh and sampler descriptors again: the actuals may have changed.
  auto bindingsFor = [&](Loop& loop, size_t slot, Arrays args, auto&& resolved) {
    auto& set = loop.sets[slot];
    if (!set)
      set = newSet();
    if (loop.kind != "kernel")
      bindStorage(set, 0, meshes.at(resolved(loop.source + ".vertices")->slot).storage);
    uint32_t index = storageSlots;
    for (const auto& name : loop.reads) {
      auto& img = targets.at(resolved(name)->slot).resolved;
      vk::DescriptorImageInfo sample{*sampler, *img.view, Layout::eShaderReadOnlyOptimal};
      vk::WriteDescriptorSet write{.dstSet = set,
                                   .dstBinding = index++,
                                   .descriptorCount = 1,
                                   .descriptorType = Type::eCombinedImageSampler,
                                   .pImageInfo = &sample};
      dev.updateDescriptorSets(write, {});
    }
    index = arrayBase;
    for (const auto& arg : args)
      bindStorage(set, index++, arrays.at(arg.view.storage->slot).buffer);
    return set;
  };

  auto queue = dev.getQueue(family, 0);
  GpuQueue jobs(dev, queue, family);
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  size_t frame = 0, dispatches = 0, triangles = 0, passes = 0, draws = 0;
  size_t indirectDispatches = 0, indirectDraws = 0, hostReads = 0;
  bool active = false, presented = false;
  Ref implicit;
  std::string output;
  Frames frames{.values = std::as_writable_bytes(std::span(globals)),
                .batchCount = schedule.batches.size()};
  frames.maxItems = int(std::min<uint64_t>(INT32_MAX, uint64_t(limits.maxComputeWorkGroupCount[0]) * 64));
  frames.allocate = [&](int count, size_t stride) {
    if (count <= 0 || size_t(count) > limits.maxStorageBufferRange / stride)
      throw std::runtime_error("Array exceeds device storage buffer limit");
    using Buf = vk::BufferUsageFlagBits;
    constexpr auto usage =
        Buf::eStorageBuffer | Buf::eIndirectBuffer | Buf::eTransferSrc | Buf::eTransferDst;
    // CPU initialization needs exclusive access. Prefer a completed allocation,
    // and bound the number of pending candidates by the queue depth.
    size_t pending = 0;
    for (const auto& entry : arrays) {
      const auto& view = entry.view;
      if (view.storage.use_count() != 1 || view.count != count || view.stride != stride)
        continue;
      const auto prior = view.storage->access.lastUse;
      if (!jobs.ready(prior)) {
        if (++pending < GpuQueue::capacity)
          continue;
        jobs.wait(prior);
      }
      return view;
    }
    auto storage = buffer(count * stride, usage);
    auto data = dev.mapMemory(*storage.memory, 0, VK_WHOLE_SIZE);
    ArrayView view{std::make_shared<Storage>(arrays.size(), "array"), static_cast<std::byte*>(data),
                   count, stride};
    arrays.push_back({view, std::move(storage)});
    return view;
  };
  frames.touch = [&](const Ref& ref, AccessMode mode) {
    if (mode == AccessMode::Read || mode == AccessMode::ReadWrite)
      ++hostReads;
    jobs.wait(ref->access.dependency(mode));
  };
  frames.copyValue = [&](ArrayView src, ArrayView dst, size_t offset) {
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {},
                    [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        cmd.copyBuffer(*arrays.at(src.storage->slot).buffer.buffer,
                       *arrays.at(dst.storage->slot).buffer.buffer,
                       vk::BufferCopy{.srcOffset = offset, .size = dst.count * dst.stride});
      });
    });
  };
  frames.lookup = [&](const std::string& name) { return schedule.globals.at(name); };
  frames.image = acquire;
  frames.reset = [&](const Ref& ref, Color initial) {
    auto& t = targets.at(ref->slot);
    if (t.kind != Surface::Color && !(initial[0] >= 0 && initial[0] <= 1))
      throw std::runtime_error("Initial depth must be in [0,1]");
    t.initial = initial;
    t.readable = false;
  };
  auto observe = [&](const Ref& ref) {
    auto& target = targets.at(ref->slot);
    output = ref->name;
    if (live) {
      dev.resetCommandPool(*commands);
      presentCmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
      auto& color = readable(presentCmd, target);
      use(presentCmd, color, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
      swapchain->present(dev, queue, presentCmd, *color.image, color.extent);
      queue.waitIdle();
      return;
    }
    auto serial = jobs.submit(jobs.issued, [&](vk::CommandBuffer cmd, size_t) {
      auto& color = readable(cmd, target);
      use(cmd, color, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
      vk::BufferImageCopy copy{.imageSubresource = {Aspect::eColor, 0, 0, 1},
                               .imageExtent = {width, height, 1}};
      cmd.copyImageToBuffer(*color.image, Layout::eTransferSrcOptimal, *readback.buffer, copy);
    });
    ref->access.record(AccessMode::Read, serial);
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
    if (args.size() > arraySlots)
      throw std::runtime_error("Invalid binding count");
    if (loop.kind == "kernel" && count && !*count)
      return;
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
    schedule.submit(batch, args, bindings, [&](uint64_t dependency, auto&& resolved) {
      auto vertices = [&](const Loop& op) {
        return meshes.at(resolved(op.source + ".vertices")->slot).count;
      };
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t slot) {
        if (!globals.empty())
          cmd.pushConstants(*layout, range.stageFlags, 0, range.size, globals.data());
        if (loop.depth.empty()) {
          cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0,
                                 bindingsFor(loop, slot, args, resolved), {});
          cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *loop.pipeline);
          if (count) {
            const uint32_t items = loop.kind == "kernel" ? uint32_t(*count) : vertices(loop);
            const uint32_t groups = 1 + (items - 1) / 64;
            if (groups > limits.maxComputeWorkGroupCount[0])
              throw std::runtime_error("Too many elements for one dispatch: " + loop.source);
            cmd.dispatch(groups, 1, 1);
          } else {
            const auto [launch, src, dst] = std::get<DeviceRange>(work);
            const auto command = *arrays.at(src).buffer.buffer;
            if (launch == DeviceRange::Indirect) {
              cmd.dispatchIndirect(command, 0);
              ++indirectDispatches;
            } else {
              // A collective must finish its result even for an empty input.
              cmd.dispatch(1, 1, 1);
            }
            // Preserve the result length even when zero groups run or src is later reused.
            if (src != dst) {
              // A helper can read the previous destination length during this map.
              for (const auto& arg : args)
                if (arg.view.storage->slot == dst && arg.access == AccessMode::ReadWrite)
                  cmd.pipelineBarrier(Stage::eComputeShader, Stage::eTransfer, {}, {}, {}, {});
              constexpr auto bytes = sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t);
              cmd.copyBuffer(command, *arrays.at(dst).buffer.buffer, vk::BufferCopy{.size = bytes});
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
              packet = buffer(sizeof(vk::DrawIndirectCommand),
                              vk::BufferUsageFlagBits::eTransferDst |
                                  vk::BufferUsageFlagBits::eIndirectBuffer);
            const auto dst = *packet.buffer;
            const auto src = *arrays.at(items(draw).length->storage->slot).buffer.buffer;
            const auto n = vertices(draw);
            cmd.updateBuffer(dst, 0, sizeof(n), &n);
            cmd.copyBuffer(
                src, dst,
                vk::BufferCopy{.srcOffset = sizeof(vk::DispatchIndirectCommand),
                               .dstOffset = offsetof(vk::DrawIndirectCommand, instanceCount),
                               .size = sizeof(uint32_t)});
            cmd.fillBuffer(dst, offsetof(vk::DrawIndirectCommand, firstVertex),
                           2 * sizeof(uint32_t), 0);
            vk::MemoryBarrier ready{.srcAccessMask = Access::eTransferWrite,
                                    .dstAccessMask = Access::eIndirectCommandRead};
            cmd.pipelineBarrier(Stage::eTransfer, Stage::eDrawIndirect, {}, ready, {}, {});
          }
          for (const auto& name : draw.reads) {
            const auto& ref = resolved(name);
            if (ref == depth.ref || (shaded && ref == resolved(batch.output)))
              throw std::runtime_error(std::string(function) + ": image feedback on " + ref->name);
            auto& input = readable(cmd, targets.at(ref->slot));
            use(cmd, input, Layout::eShaderReadOnlyOptimal, Stage::eFragmentShader,
                Access::eShaderRead);
          }
        }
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
                                 bindingsFor(draw, slot, args, resolved), {});
          if (draw.instances && items(draw).length) {
            cmd.drawIndirect(*draw.draws[slot].buffer, 0, 1, sizeof(vk::DrawIndirectCommand));
            ++indirectDraws;
          } else {
            const auto instances = draw.instances ? uint32_t(items(draw).count) : 1u;
            cmd.draw(vertices(draw), instances, 0, 0);
            triangles += size_t(vertices(draw) / 3) * instances;
          }
          ++draws;
        }
        cmd.endRendering();
      });
    });
  };

  try {
    runProgram(frames);
    finishFrame();
    if (!live && !computeOnly) {
      if (!frame)
        throw std::runtime_error("CPU main finished without drawing a frame");
      if (!presented)
        observe(implicit);
    }
    jobs.wait(jobs.issued);
    if (frames.fault.view.storage && frames.fault[0])
      throw std::out_of_range((frames.fault[0] & 2) ? "GPU range out of bounds"
                                                    : "GPU array index out of bounds");
  } catch (...) {
    queue.waitIdle();
    throw;
  }
  for (auto& array : arrays)
    dev.unmapMemory(*array.buffer.memory);
  std::cout << "targets=" << targets.size() << " | allocated_bytes=" << allocated << " | ";
  if (computeOnly) {
    std::cout << "arrays=" << arrays.size() << " | dispatches=" << dispatches
              << " | host_waits=" << jobs.waits << " | indirect=" << indirectDispatches
              << " | host_reads=" << hostReads << '\n';
    return 0;
  }
  if (!live) {
    std::ofstream out("frame.rgba", std::ios::binary);
    out.write(reinterpret_cast<const char*>(&width), 4);
    out.write(reinterpret_cast<const char*>(&height), 4);
    auto pixels = dev.mapMemory(*readback.memory, 0, VK_WHOLE_SIZE);
    out.write(static_cast<const char*>(pixels), width * height * 4);
    dev.unmapMemory(*readback.memory);
    out.close();
    if (!out)
      throw std::runtime_error("Cannot write frame.rgba");
  }
  std::cout << "arrays=" << arrays.size() << " | indirect_draws=" << indirectDraws
            << " | indirect=" << indirectDispatches << " | host_reads=" << hostReads << " | MSAA "
            << unsigned(samples) << "x | globals=" << range.size << " B | meshes=" << meshes.size()
            << ", upload " << uploaded << " B | dispatches=" << dispatches << ", draws=" << draws
            << ", passes=" << passes << (indirectDraws ? ", direct_triangles=" : ", triangles=")
            << triangles << " | output " << output << " | frames=" << frame
            << ", presented=" << (live ? frame : 0) << ", host_waits=" << jobs.waits
            << ", readback=" << (live ? 0 : width * height * 4) << " B\n";
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
