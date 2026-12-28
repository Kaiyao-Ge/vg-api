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
#ifdef __APPLE__
#define VK_USE_PLATFORM_METAL_EXT
#include "platform.hpp"
#endif
#endif
#define VK_NO_PROTOTYPES  // Vulkan-Hpp then calls through a table of functions.
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
// Its own namespace, because a C++ program with a VG module can use Vulkan-Hpp in another way.
#define VULKAN_HPP_NAMESPACE vg_vk
namespace vg_vk {}
namespace vk = vg_vk;
#include <vulkan/vulkan.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#ifdef __APPLE__
// A packaged application carries its driver. The SDK loader supports validation during development.
struct MacVulkan {
  void* library;
  bool bundled;
  MacVulkan() {
    auto path = vg::executable().parent_path() / "libMoltenVK.dylib";
    bundled = std::filesystem::exists(path);
    library = dlopen(bundled ? path.c_str() : "libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
  }
};
inline const MacVulkan& macVulkan() {
  static const MacVulkan vulkan;
  return vulkan;
}
#endif

// As with static linking, the functions that the library itself exports come first: they work for every instance and
// device, so several sessions can be open at once. An older library lacks the newer ones and finds them in the driver.
inline PFN_vkVoidFunction VKAPI_CALL vulkanFunction(VkInstance instance, const char* name) {
#ifdef _WIN32
  static const auto library = LoadLibraryW(L"vulkan-1.dll");
  const auto symbol = [](const char* s) {
    return library ? reinterpret_cast<void*>(GetProcAddress(library, s)) : nullptr;
  };
#else
#ifdef __APPLE__
  static const auto library = macVulkan().library;
#else
  static const auto library = dlopen("libvulkan.so.1", RTLD_NOW);
#endif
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
#elif defined(__APPLE__)
    throw std::runtime_error("Cannot load libMoltenVK.dylib beside the executable or libvulkan.1.dylib from the Vulkan SDK.");
#else
    throw std::runtime_error("Vulkan is missing. Install its loader (libvulkan1 on Ubuntu) and the driver of the GPU.");
#endif
  VULKAN_HPP_DEFAULT_DISPATCHER.init(vulkanFunction);
}

inline vk::UniqueInstance vulkanInstance(const char* surface = nullptr) {
  vk::ApplicationInfo app{.pApplicationName = "VG", .apiVersion = VK_API_VERSION_1_3};
  const char* extensions[3] = {VK_KHR_SURFACE_EXTENSION_NAME, surface};
  uint32_t count = surface ? 2 : 0;
  vk::InstanceCreateFlags flags;
#ifdef __APPLE__
  if (!macVulkan().bundled) {
    extensions[count++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
  }
#endif
  auto instance = vk::createInstanceUnique({.flags = flags, .pApplicationInfo = &app,
                                             .enabledExtensionCount = count, .ppEnabledExtensionNames = extensions});
  VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);
  return instance;
}
