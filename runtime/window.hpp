#pragma once
// The native window, its input, and the swapchain. Presenter decides when to show an image.
#ifdef __APPLE__
#include "window_mac.hpp"
#elif !defined(_WIN32)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <dlfcn.h>
#include <vulkan/vulkan_xlib.h>
#endif

// Only open() needs a desktop, so rendering without a window works without one.
// The name is AppWindow because Xlib has a type named Window.
struct AppWindow {
#ifdef _WIN32
  static constexpr const char* extension = "VK_KHR_win32_surface";
  HWND handle{};
  std::array<bool, 256> pressed{};  // Since the last frame, so that a press shorter than a frame still counts.
  static LRESULT CALLBACK events(HWND hwnd, UINT message, WPARAM key, LPARAM data) {
    if (message == WM_CLOSE || (message == WM_KEYDOWN && key == VK_ESCAPE)) {
      PostQuitMessage(0);
      return 0;
    }
    return DefWindowProcW(hwnd, message, key, data);
  }

  vk::UniqueSurfaceKHR open(vk::Instance instance, int width, int height) {
    const auto module = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = events;
    wc.hInstance = module;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = L"VGWindow";
    if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
      throw std::runtime_error("Cannot register Win32 window");
    RECT rect{0, 0, width, height};
    AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, false);
    handle = CreateWindowW(wc.lpszClassName, L"VG", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                           rect.right - rect.left, rect.bottom - rect.top, nullptr, nullptr, module,
                           nullptr);
    if (!handle)
      throw std::runtime_error("Cannot create Win32 window");
    return instance.createWin32SurfaceKHRUnique({.hinstance = module, .hwnd = handle});
  }

  // Returns false once the user closes the window or presses Escape. Blocks while it is minimized or not shown.
  bool poll() {
    pressed = {};
    if (!IsWindowVisible(handle))
      ShowWindow(handle, SW_SHOW);
    for (;;) {
      MSG event;
      while (PeekMessageW(&event, nullptr, 0, 0, PM_REMOVE)) {
        if (event.message == WM_QUIT)
          return false;
        for (UINT down : {WM_KEYDOWN, WM_SYSKEYDOWN, WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN})
          if (event.message == down) addKeys(pressed);
        TranslateMessage(&event);
        DispatchMessageW(&event);
      }
      RECT rect{};
      GetClientRect(handle, &rect);
      if (rect.right && rect.bottom)
        return true;
      WaitMessage();
    }
  }

  // The keyboard state follows the messages that this thread has taken from its queue.
  static void addKeys(std::array<bool, 256>& down) {
    BYTE keys[256]{};
    if (GetKeyboardState(keys))
      for (size_t i = 0; i < down.size(); ++i) down[i] |= (keys[i] & 128) != 0;
  }

  // Positions count from the top left corner of the window.
  void snapshot(vg::Input& input) const {
    input.down = {};
    input.x = input.y = -1;
    if (GetFocus() != handle) return;
    input.down = pressed;
    addKeys(input.down);
    POINT p{};
    if (GetCursorPos(&p) && ScreenToClient(handle, &p)) {
      input.x = p.x;
      input.y = p.y;
    }
  }

  ~AppWindow() {
    if (handle)
      DestroyWindow(handle);
  }
#elif defined(__APPLE__)
  static constexpr const char* extension = VK_EXT_METAL_SURFACE_EXTENSION_NAME;
  MacWindow window;

  vk::UniqueSurfaceKHR open(vk::Instance instance, int width, int height) {
    return instance.createMetalSurfaceEXTUnique({.pLayer = window.open(width, height)});
  }
  bool poll() { return window.poll(); }
  void snapshot(vg::Input& input) const { window.snapshot(input); }
#else
  static constexpr const char* extension = "VK_KHR_xlib_surface";
  // Loaded when a window opens, so that machines without a desktop can still render.
  struct Xlib {
    void* library = dlopen("libX11.so.6", RTLD_NOW);
#define X(name) decltype(&::name) name = library ? reinterpret_cast<decltype(&::name)>(dlsym(library, #name)) : nullptr;
    X(XOpenDisplay) X(XCloseDisplay) X(XCreateSimpleWindow) X(XDestroyWindow) X(XStoreName) X(XSelectInput)
    X(XMapWindow) X(XInternAtom) X(XSetWMProtocols) X(XPending) X(XNextEvent) X(XLookupKeysym)
    X(XGetInputFocus) X(XQueryKeymap) X(XKeysymToKeycode) X(XQueryPointer) X(XGetWindowProperty) X(XFree)
#undef X
  };
  std::optional<Xlib> x;
  Display* display{};
  ::Window handle{};
  Atom closing{}, state{};
  bool mapped = false, iconic = false;
  // Key codes and buttons since the last frame, so that a press shorter than a frame still counts.
  std::array<char, 32> pressed{};
  unsigned clicked = 0;

  vk::UniqueSurfaceKHR open(vk::Instance instance, int width, int height) {
    x.emplace();
    display = x->library ? x->XOpenDisplay(nullptr) : nullptr;
    if (!display)
      throw std::runtime_error("Cannot open an X11 display. Use --headless.");
    handle = x->XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, unsigned(width), unsigned(height),
                                    0, 0, 0);
    x->XStoreName(display, handle, "VG");
    x->XSelectInput(display, handle, KeyPressMask | ButtonPressMask | StructureNotifyMask | PropertyChangeMask);
    closing = x->XInternAtom(display, "WM_DELETE_WINDOW", False);
    state = x->XInternAtom(display, "WM_STATE", False);
    x->XSetWMProtocols(display, handle, &closing, 1);
    const VkXlibSurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR, nullptr, 0, display, handle};
    VkSurfaceKHR surface{};
    const auto create = PFN_vkCreateXlibSurfaceKHR(instance.getProcAddr("vkCreateXlibSurfaceKHR"));
    if (create(instance, &info, nullptr, &surface) != VK_SUCCESS)
      throw std::runtime_error("Cannot create X11 surface");
    x->XMapWindow(display, handle);
    return vk::UniqueSurfaceKHR(surface, instance);
  }

  // Some window managers keep a minimised window mapped and only change its state.
  bool minimised() const {
    Atom type;
    int format;
    unsigned long count, rest;
    unsigned char* data = nullptr;
    x->XGetWindowProperty(display, handle, state, 0, 1, False, state, &type, &format, &count, &rest, &data);
    const bool result = data && count && *reinterpret_cast<long*>(data) == IconicState;
    if (data) x->XFree(data);
    return result;
  }

  // Returns false once the user closes the window or presses Escape. Blocks while it is minimized or not shown.
  bool poll() {
    pressed = {};
    clicked = 0;
    while (!mapped || iconic || x->XPending(display)) {
      XEvent event;
      x->XNextEvent(display, &event);
      if (event.type == MapNotify || event.type == UnmapNotify)
        mapped = event.type == MapNotify;
      else if (event.type == PropertyNotify && event.xproperty.atom == state)
        iconic = minimised();
      else if ((event.type == ClientMessage && Atom(event.xclient.data.l[0]) == closing) ||
               (event.type == KeyPress && x->XLookupKeysym(&event.xkey, 0) == XK_Escape))
        return false;
      else if (event.type == KeyPress)
        pressed[event.xkey.keycode / 8] |= char(1 << event.xkey.keycode % 8);
      else if (event.type == ButtonPress)
        clicked |= Button1Mask << (event.xbutton.button - Button1);
    }
    return true;
  }

  // Programs see Windows key codes everywhere. Letters and digits have the same code in both systems.
  static KeySym keysym(int code) {
    if (code >= '0' && code <= '9') return KeySym(code);
    if (code >= 'A' && code <= 'Z') return KeySym(code + 32);
    if (code >= 0x60 && code <= 0x69) return XK_KP_0 + KeySym(code - 0x60);
    if (code >= 0x70 && code <= 0x7b) return XK_F1 + KeySym(code - 0x70);
    static const std::map<int, KeySym> others{
        {0x08, XK_BackSpace}, {0x09, XK_Tab}, {0x0d, XK_Return}, {0x14, XK_Caps_Lock}, {0x1b, XK_Escape},
        {0x20, XK_space}, {0x21, XK_Prior}, {0x22, XK_Next}, {0x23, XK_End}, {0x24, XK_Home}, {0x25, XK_Left},
        {0x26, XK_Up}, {0x27, XK_Right}, {0x28, XK_Down}, {0x2d, XK_Insert}, {0x2e, XK_Delete},
        {0x6a, XK_KP_Multiply}, {0x6b, XK_KP_Add}, {0x6d, XK_KP_Subtract}, {0x6e, XK_KP_Decimal},
        {0x6f, XK_KP_Divide}, {0xa0, XK_Shift_L}, {0xa1, XK_Shift_R}, {0xa2, XK_Control_L}, {0xa3, XK_Control_R},
        {0xa4, XK_Alt_L}, {0xa5, XK_Alt_R}, {0xba, XK_semicolon}, {0xbb, XK_equal}, {0xbc, XK_comma},
        {0xbd, XK_minus}, {0xbe, XK_period}, {0xbf, XK_slash}, {0xc0, XK_grave}, {0xdb, XK_bracketleft},
        {0xdc, XK_backslash}, {0xdd, XK_bracketright}, {0xde, XK_apostrophe}};
    auto it = others.find(code);
    return it == others.end() ? NoSymbol : it->second;
  }

  // Positions count from the top left corner of the window.
  void snapshot(vg::Input& input) const {
    input.down = {};
    input.x = input.y = -1;
    ::Window focus, root, child;
    int revert, rootX, rootY;
    x->XGetInputFocus(display, &focus, &revert);
    if (focus != handle) return;
    char keys[32];
    x->XQueryKeymap(display, keys);
    for (int i = 0; i < int(input.down.size()); ++i)
      if (const auto symbol = keysym(i)) {
        const auto key = x->XKeysymToKeycode(display, symbol);
        input.down[i] = key && ((keys[key / 8] | pressed[key / 8]) >> key % 8 & 1);
      }
    for (int i : {0, 1, 2}) input.down[0x10 + i] = input.down[0xa0 + 2 * i] || input.down[0xa1 + 2 * i];
    unsigned buttons = 0;
    if (x->XQueryPointer(display, handle, &root, &child, &rootX, &rootY, &input.x, &input.y, &buttons)) {
      buttons |= clicked;
      input.down[1] = buttons & Button1Mask;
      input.down[2] = buttons & Button3Mask;
      input.down[4] = buttons & Button2Mask;
    }
  }

  ~AppWindow() {
    if (handle) x->XDestroyWindow(display, handle);
    if (display) x->XCloseDisplay(display);
  }
#endif
};

// Returns the largest centered area of the window that keeps the aspect ratio of the image.
inline vk::Rect2D fit(vk::Extent2D image, vk::Extent2D window) {
  const double scale = std::min(double(window.width) / image.width, double(window.height) / image.height);
  auto side = [&](uint32_t n) { return std::max(1u, uint32_t(std::lround(n * scale))); };
  const vk::Extent2D size{side(image.width), side(image.height)};
  return {{int(window.width - size.width) / 2, int(window.height - size.height) / 2}, size};
}

struct Swapchain {
  vk::PhysicalDevice gpu;
  vk::Device dev;
  vk::SurfaceKHR surface;
  vk::SurfaceFormatKHR format;
  vk::UniqueSwapchainKHR chain{};
  vk::Extent2D extent{};
  std::vector<vk::Image> images{};
  vk::UniqueSemaphore acquired{};
  std::vector<vk::UniqueSemaphore> ready{};
  uint32_t index = 0;

  Swapchain(vk::PhysicalDevice adapter, vk::Device device, vk::SurfaceKHR target, vk::Format source)
      : gpu(adapter), dev(device), surface(target) {
    const auto formats = gpu.getSurfaceFormatsKHR(surface);
    const auto found = std::find_if(formats.begin(), formats.end(), [](const auto& f) {
      return (f.format == vk::Format::eB8G8R8A8Srgb || f.format == vk::Format::eR8G8B8A8Srgb) &&
             f.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear;
    });
    using F = vk::FormatFeatureFlagBits;
    const auto src = F::eBlitSrc | F::eSampledImageFilterLinear;
    if (found == formats.end() ||
        !(gpu.getSurfaceCapabilitiesKHR(surface).supportedUsageFlags & vk::ImageUsageFlagBits::eTransferDst) ||
        !(gpu.getFormatProperties(found->format).optimalTilingFeatures & F::eBlitDst) ||
        (gpu.getFormatProperties(source).optimalTilingFeatures & src) != src)
      throw std::runtime_error("Window needs an sRGB swapchain with filtered blit support");
    format = *found;
    acquired = dev.createSemaphoreUnique({});
  }

  // Creates the swapchain, or recreates it if the window size has changed or stale is true. If the window has no area,
  // returns false and keeps the last swapchain and extent.
  bool resize(bool stale = false) {
    const auto caps = gpu.getSurfaceCapabilitiesKHR(surface);
    if (!caps.currentExtent.width || !caps.currentExtent.height)
      return false;
    if (chain && !stale && caps.currentExtent == extent)
      return true;
    extent = caps.currentExtent;
    auto count = caps.minImageCount + 1;
    if (caps.maxImageCount)
      count = std::min(count, caps.maxImageCount);
    chain = dev.createSwapchainKHRUnique({.surface = surface,
                                          .minImageCount = count,
                                          .imageFormat = format.format,
                                          .imageColorSpace = format.colorSpace,
                                          .imageExtent = extent,
                                          .imageArrayLayers = 1,
                                          .imageUsage = vk::ImageUsageFlagBits::eTransferDst,
                                          .preTransform = caps.currentTransform,
                                          .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque,
                                          .presentMode = vk::PresentModeKHR::eFifo,
                                          .clipped = true,
                                          .oldSwapchain = *chain});
    images = dev.getSwapchainImagesKHR(*chain);
    // A presentation wait is retired when its own swapchain image is reacquired.
    ready.clear();
    for (size_t i = 0; i < images.size(); ++i)
      ready.push_back(dev.createSemaphoreUnique({}));
    return true;
  }

  // Acquires the next swapchain image. The window can change after the start of a frame, so this checks its size again.
  // Returns false if the window has no area.
  bool acquire() {
    for (bool stale = false; resize(stale); stale = true)
      try {
        index = dev.acquireNextImageKHR(*chain, UINT64_MAX, *acquired).value;
        return true;
      } catch (const vk::OutOfDateKHRError&) {}
    return false;
  }

  void present(vk::Queue queue, vk::CommandBuffer cmd, vk::Image source,
               const vk::ImageSubresourceLayers& part, vk::Extent2D size) {
    using Access = vk::AccessFlagBits;
    using Stage = vk::PipelineStageFlagBits;
    using Layout = vk::ImageLayout;
    vk::ImageMemoryBarrier barrier{
        .dstAccessMask = Access::eTransferWrite,
        .oldLayout = Layout::eUndefined,
        .newLayout = Layout::eTransferDstOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = images[index],
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
    // The submission waits for the acquired image in the transfer stage, so the layout may only change after it.
    cmd.pipelineBarrier(Stage::eTransfer, Stage::eTransfer, {}, {}, {}, barrier);
    vk::ImageBlit blit{};
    blit.srcSubresource = part;
    blit.dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
    blit.srcOffsets[1] = vk::Offset3D{int(size.width), int(size.height), 1};
    const auto [corner, area] = fit(size, extent);
    blit.dstOffsets[0] = vk::Offset3D{corner.x, corner.y, 0};
    blit.dstOffsets[1] = vk::Offset3D{corner.x + int(area.width), corner.y + int(area.height), 1};
    if (area != extent) {
      const vk::ClearColorValue black{std::array{0.f, 0.f, 0.f, 1.f}};
      cmd.clearColorImage(images[index], Layout::eTransferDstOptimal, black, barrier.subresourceRange);
      vk::MemoryBarrier order{.srcAccessMask = Access::eTransferWrite, .dstAccessMask = Access::eTransferWrite};
      cmd.pipelineBarrier(Stage::eTransfer, Stage::eTransfer, {}, order, {}, {});
    }
    cmd.blitImage(source, Layout::eGeneral, images[index], Layout::eTransferDstOptimal,
                  blit, vk::Filter::eLinear);
    barrier.srcAccessMask = Access::eTransferWrite;
    barrier.dstAccessMask = {};
    barrier.oldLayout = Layout::eTransferDstOptimal;
    barrier.newLayout = Layout::ePresentSrcKHR;
    cmd.pipelineBarrier(Stage::eTransfer, Stage::eBottomOfPipe, {}, {}, {}, barrier);
    cmd.end();

    const vk::PipelineStageFlags wait = Stage::eTransfer;
    vk::SubmitInfo submit{.waitSemaphoreCount = 1,
                          .pWaitSemaphores = &*acquired,
                          .pWaitDstStageMask = &wait,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd,
                          .signalSemaphoreCount = 1,
                          .pSignalSemaphores = &*ready[index]};
    queue.submit(submit);
    vk::PresentInfoKHR info{.waitSemaphoreCount = 1,
                            .pWaitSemaphores = &*ready[index],
                            .swapchainCount = 1,
                            .pSwapchains = &*chain,
                            .pImageIndices = &index};
    try {
      (void)queue.presentKHR(info);
    } catch (const vk::OutOfDateKHRError&) {  // The next acquire replaces the swapchain.
    } catch (...) {
      queue.waitIdle();
      throw;
    }
  }
};
