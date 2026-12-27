#include "vk.hpp"
int main() {
  loadVulkan();
  const char* surface = VK_KHR_SURFACE_EXTENSION_NAME;
  auto open = [&](uint32_t extensions) {
    auto instance = vk::createInstanceUnique({.enabledExtensionCount = extensions,
                                              .ppEnabledExtensionNames = &surface});
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);
    return instance;
  };
  const auto window = open(1), compute = open(0);
  return VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySurfaceKHR ? 0 : 1;
}
