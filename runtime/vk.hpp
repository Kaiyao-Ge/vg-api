#pragma once
// Vulkan-Hpp, and the Vulkan library, which the launcher loads itself.
#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#else
#include <dlfcn.h>
#endif
#define VK_NO_PROTOTYPES  // Vulkan-Hpp then calls through a table of functions.
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
// Its own namespace, because a C++ program with a VG module can use Vulkan-Hpp in another way.
#define VULKAN_HPP_NAMESPACE vg_vk
namespace vg_vk {}
namespace vk = vg_vk;
#include <vulkan/vulkan.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

// As with static linking, the functions that the library itself exports come first: they work for every instance and
// device, so several sessions can be open at once. An older library lacks the newer ones and finds them in the driver.
inline PFN_vkVoidFunction VKAPI_CALL vulkanFunction(VkInstance instance, const char* name) {
#ifdef _WIN32
  static const auto library = LoadLibraryW(L"vulkan-1.dll");
  const auto symbol = [](const char* s) {
    return library ? reinterpret_cast<void*>(GetProcAddress(library, s)) : nullptr;
  };
#else
  static const auto library = dlopen("libvulkan.so.1", RTLD_NOW);
  const auto symbol = [](const char* s) { return library ? dlsym(library, s) : nullptr; };
#endif
  const auto exported = reinterpret_cast<PFN_vkVoidFunction>(symbol(name));
  if (exported || !instance) return exported;
  return reinterpret_cast<PFN_vkGetInstanceProcAddr>(symbol("vkGetInstanceProcAddr"))(instance, name);
}

// Runs when a device opens, so that the launcher can say what is missing.
inline void loadVulkan() {
  if (!vulkanFunction({}, "vkGetInstanceProcAddr"))
#ifdef _WIN32
    throw std::runtime_error("Vulkan is missing. Install the driver of the GPU.");
#else
    throw std::runtime_error("Vulkan is missing. Install its loader (libvulkan1 on Ubuntu) and the driver of the GPU.");
#endif
  VULKAN_HPP_DEFAULT_DISPATCHER.init(vulkanFunction);
}
