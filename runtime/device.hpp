#pragma once
// Choose a GPU, create the Vulkan device and allocate its memory. GpuQueue submits the work, and ArrayStore and
// ImagePool decide what to keep.
#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>
#include "arrays.hpp"
#include "backend.hpp"
#include "vk.hpp"
#include "window.hpp"

constexpr uint32_t width = 1440, height = 1080;
constexpr auto depthFormat = vk::Format::eD32Sfloat;
constexpr auto colorFormat = vk::Format::eR8G8B8A8Srgb;
using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;
using Layout = vk::ImageLayout;
using Aspect = vk::ImageAspectFlagBits;
using Shader = vk::ShaderStageFlagBits;
using Samples = vk::SampleCountFlagBits;

// The adapter with its one queue and its memory, and in window mode the window that this queue presents to.
struct Device {
  // Destruction runs from the last member to the first: swapchain, device, surface, window, instance. Keep this order.
  using Mem = vk::MemoryPropertyFlagBits;
  const bool live, computeOnly;
  vk::UniqueInstance instance;
  AppWindow window;
  vk::UniqueSurfaceKHR surface;
  vk::PhysicalDevice gpu;
  vk::PhysicalDeviceLimits limits;
  uint32_t family = 0, deviceOnlyTypes = 0;
  vk::PhysicalDeviceFeatures core;
  vk::UniqueDevice device;
  vk::Device dev;
  std::optional<Swapchain> swapchain;
  vk::PhysicalDeviceMemoryProperties memory;
  uint64_t allocated = 0;
  vk::Queue queue;
  bool profile;

  explicit Device(const vg::Options& options)
      : live(options.mode == vg::Mode::Window), computeOnly(options.mode == vg::Mode::Compute) {
    loadVulkan();
    std::vector<vk::PhysicalDevice> gpus;
    try {
      instance = vulkanInstance(live ? AppWindow::extension : nullptr);
      gpus = instance->enumeratePhysicalDevices();
    } catch (const vk::SystemError& e) {
      if (e.code() != vk::Result::eErrorIncompatibleDriver && e.code() != vk::Result::eErrorInitializationFailed) throw;
      throw std::runtime_error("No Vulkan driver was found for a GPU. Install the driver of the GPU.");
    }
    if (live) surface = window.open(*instance, options.width, options.height);
    std::string found;
    for (auto choice : gpus) {
      const std::string name = choice.getProperties().deviceName.data();
      found += (found.empty() ? "" : ", ") + name;
      if (name.find(options.device) == std::string::npos) continue;
      gpu = choice;
      if (options.report) std::cout << "Vulkan: " << name << '\n';
      break;
    }
    if (!gpu)
      throw std::runtime_error("No GPU has " + options.device + " in its name. Vulkan found: " +
                               (found.empty() ? "none" : found));
    const auto properties = gpu.getProperties();
    if (properties.apiVersion < VK_API_VERSION_1_3)
      throw std::runtime_error(std::string(properties.deviceName.data()) + " has Vulkan 1." +
                               std::to_string(VK_API_VERSION_MINOR(properties.apiVersion)) +
                               " and VG needs 1.3. Install a newer driver or choose another GPU with --device.");
    auto queues = gpu.getQueueFamilyProperties();
    auto find = [&](vk::QueueFlags needed) {
      for (family = 0; family < queues.size(); ++family)
        if ((queues[family].queueFlags & needed) == needed && (!live || gpu.getSurfaceSupportKHR(family, *surface)))
          return true;
      return false;
    };
    // A program without draws can still clear, copy and scale images, which takes graphics commands.
    if (!find(vk::QueueFlagBits::eCompute | vk::QueueFlagBits::eGraphics) && computeOnly)
      find(vk::QueueFlagBits::eCompute);
    if (family == queues.size())
      throw std::runtime_error("This GPU has no compatible queue");
    auto formats =
        vk::FormatFeatureFlagBits::eDepthStencilAttachment | vk::FormatFeatureFlagBits::eSampledImage;
    if (!computeOnly &&
        (gpu.getFormatProperties(depthFormat).optimalTilingFeatures & formats) != formats)
      throw std::runtime_error("D32 sampling and attachment support required");
    const float priority = 1;
    vk::DeviceQueueCreateInfo qi{
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    vk::PhysicalDeviceTimelineSemaphoreFeatures timeline{};
    vk::PhysicalDeviceVulkan13Features supported{.pNext = &timeline};
    vk::PhysicalDeviceFeatures2 available{.pNext = &supported};
    gpu.getFeatures2(&available);
    if (!timeline.timelineSemaphore)
      throw std::runtime_error("VG requires timeline semaphores");
    if (!supported.maintenance4)
      throw std::runtime_error("VG requires Vulkan maintenance4");
    if (!computeOnly && !supported.dynamicRendering)
      throw std::runtime_error("Drawing requires dynamic rendering");
    vk::PhysicalDeviceVulkan13Features features{
        .pNext = &timeline, .dynamicRendering = !computeOnly, .maintenance4 = true};
    core = vk::PhysicalDeviceFeatures{
        .robustBufferAccess = available.features.robustBufferAccess,
        .vertexPipelineStoresAndAtomics = available.features.vertexPipelineStoresAndAtomics,
        .fragmentStoresAndAtomics = available.features.fragmentStoresAndAtomics,
        .shaderStorageImageReadWithoutFormat = available.features.shaderStorageImageReadWithoutFormat,
        .shaderStorageImageWriteWithoutFormat = available.features.shaderStorageImageWriteWithoutFormat};
    const char* extensions[2] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    uint32_t count = live ? 1 : 0;
#ifdef __APPLE__
    // MoltenVK 1.4.2 still advertises this extension. Newer SDK headers omit its name.
    for (const auto& ext : gpu.enumerateDeviceExtensionProperties())
      if (std::string_view(ext.extensionName.data()) == "VK_KHR_portability_subset")
        extensions[count++] = "VK_KHR_portability_subset";
#endif
    device = gpu.createDeviceUnique({.pNext = &features,
                                     .queueCreateInfoCount = 1,
                                     .pQueueCreateInfos = &qi,
                                     .enabledExtensionCount = count,
                                     .ppEnabledExtensionNames = extensions,
                                     .pEnabledFeatures = &core});
    dev = *device;
    if (live)
      swapchain.emplace(gpu, dev, *surface, colorFormat);
    memory = gpu.getMemoryProperties();
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      auto flags = memory.memoryTypes[i].propertyFlags;
      if ((flags & Mem::eDeviceLocal) && !(flags & Mem::eHostVisible))
        deviceOnlyTypes |= 1u << i;
    }
    queue = dev.getQueue(family, 0);
    profile = std::getenv("VG_PROFILE") && queues[family].timestampValidBits;
    limits = properties.limits;
  }

  std::optional<uint32_t> memoryType(uint32_t types, vk::MemoryPropertyFlags flags) const {
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
      if ((types & (1u << i)) && (memory.memoryTypes[i].propertyFlags & flags) == flags)
        return i;
    return {};
  }

  vk::UniqueDeviceMemory allocate(vk::MemoryRequirements req, vk::MemoryPropertyFlags flags, bool local = false) {
    // Explicit device storage still uses staging on unified memory. Auto maps these buffers directly.
    if (local && deviceOnlyTypes) req.memoryTypeBits &= deviceOnlyTypes;
    if (auto type = memoryType(req.memoryTypeBits, flags)) {
      allocated += req.size;
      return dev.allocateMemoryUnique({.allocationSize = req.size, .memoryTypeIndex = *type});
    }
    if (local)
      return vk::UniqueDeviceMemory{};  // ArrayStore can retry mapped storage in auto mode.
    throw std::runtime_error("No compatible Vulkan memory type");
  }

  Buffer buffer(size_t size, vk::BufferUsageFlags usage, bool local = false, size_t budget = SIZE_MAX) {
    auto b = dev.createBufferUnique({.size = size, .usage = usage});
    auto flags = local ? Mem::eDeviceLocal : Mem::eHostVisible | Mem::eHostCoherent;
    auto req = dev.getBufferMemoryRequirements(*b);
    if (req.size > budget) return {};  // A layout copy must fit including the device's padding.
    // The CPU reads what the GPU only copies to. Reading memory without a cache takes several times longer.
    const auto cached = flags | Mem::eHostCached;
    if (usage == vk::BufferUsageFlagBits::eTransferDst && memoryType(req.memoryTypeBits, cached))
      flags = cached;
    auto mem = allocate(req, flags, local);
    if (!mem)
      return Buffer{};
    dev.bindBufferMemory(*b, *mem, 0);
    return Buffer{std::move(mem), std::move(b), size, size_t(req.size)};
  }

  int mostItems(int axis, uint32_t group) const {
    return int(std::min<uint64_t>(INT32_MAX, uint64_t(limits.maxComputeWorkGroupCount[axis]) * group));
  }
};
