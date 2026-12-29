#include "vk.hpp"
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE
int main() {
  loadVulkan();
#ifdef __APPLE__
  const auto window = vulkanInstance(VK_EXT_METAL_SURFACE_EXTENSION_NAME), compute = vulkanInstance();
  if (window->enumeratePhysicalDevices().empty() || compute->enumeratePhysicalDevices().empty()) return 1;
  if (!VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateMetalSurfaceEXT) return 1;
#else
  const char* surface = VK_KHR_SURFACE_EXTENSION_NAME;
  auto open = [&](uint32_t extensions) {
    auto instance = vk::createInstanceUnique({.enabledExtensionCount = extensions,
                                              .ppEnabledExtensionNames = &surface});
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);
    return instance;
  };
  const auto window = open(1), compute = open(0);
#endif
  return VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySurfaceKHR ? 0 : 1;
}
