#pragma once

// A fixed-size window. Keep the offscreen renderer usable without a desktop.
struct Window {
#ifdef _WIN32
  HWND handle{};
  static LRESULT CALLBACK events(HWND hwnd, UINT message, WPARAM key, LPARAM data) {
    if (message == WM_CLOSE || (message == WM_KEYDOWN && key == VK_ESCAPE)) {
      PostQuitMessage(0);
      return 0;
    }
    return DefWindowProcW(hwnd, message, key, data);
  }

  vk::UniqueSurfaceKHR open(vk::Instance instance) {
    const auto module = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = events;
    wc.hInstance = module;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = L"VGWindow";
    if (!RegisterClassW(&wc))
      throw std::runtime_error("Cannot register Win32 window");
    constexpr DWORD style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT rect{0, 0, 960, 720};
    AdjustWindowRect(&rect, style, false);
    handle = CreateWindowW(wc.lpszClassName, L"VG", style, CW_USEDEFAULT, CW_USEDEFAULT,
                           rect.right - rect.left, rect.bottom - rect.top, nullptr, nullptr, module,
                           nullptr);
    if (!handle)
      throw std::runtime_error("Cannot create Win32 window");
    return instance.createWin32SurfaceKHRUnique({.hinstance = module, .hwnd = handle});
  }

  bool poll() const {
    if (!IsWindowVisible(handle))
      ShowWindow(handle, SW_SHOW);
    for (;;) {
      MSG event;
      while (PeekMessageW(&event, nullptr, 0, 0, PM_REMOVE)) {
        if (event.message == WM_QUIT)
          return false;
        TranslateMessage(&event);
        DispatchMessageW(&event);
      }
      if (!IsIconic(handle))
        return true;
      WaitMessage();
    }
  }

  void snapshot(vg::Input& input, int width, int height) const {
    input = {};
    if (GetFocus() != handle) return;
    BYTE keys[256]{};
    if (GetKeyboardState(keys))
      for (size_t i = 0; i < input.down.size(); ++i) input.down[i] = (keys[i] & 128) != 0;
    POINT p{};
    RECT rect{};
    if (GetCursorPos(&p) && ScreenToClient(handle, &p) && GetClientRect(handle, &rect) && PtInRect(&rect, p)) {
      input.x = int(p.x * width / rect.right);
      input.y = int(p.y * height / rect.bottom);
    }
  }

  ~Window() {
    if (handle)
      DestroyWindow(handle);
  }
#else
  vk::UniqueSurfaceKHR open(vk::Instance) {
    throw std::runtime_error("Window mode requires Windows. Use --headless.");
  }
  bool poll() const { return false; }
#endif
};

struct Swapchain {
  vk::UniqueSwapchainKHR chain;
  vk::Extent2D extent;
  std::vector<vk::Image> images;
  vk::UniqueSemaphore acquired;
  std::vector<vk::UniqueSemaphore> ready;

  Swapchain(vk::PhysicalDevice gpu, vk::Device dev, vk::SurfaceKHR surface, vk::Format source) {
    const auto caps = gpu.getSurfaceCapabilitiesKHR(surface);
    const auto formats = gpu.getSurfaceFormatsKHR(surface);
    const auto format = std::find_if(formats.begin(), formats.end(), [](const auto& f) {
      return (f.format == vk::Format::eB8G8R8A8Srgb || f.format == vk::Format::eR8G8B8A8Srgb) &&
             f.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear;
    });
    using F = vk::FormatFeatureFlagBits;
    const auto src = F::eBlitSrc | F::eSampledImageFilterLinear;
    if (format == formats.end() ||
        !(caps.supportedUsageFlags & vk::ImageUsageFlagBits::eTransferDst) ||
        !(gpu.getFormatProperties(format->format).optimalTilingFeatures & F::eBlitDst) ||
        (gpu.getFormatProperties(source).optimalTilingFeatures & src) != src)
      throw std::runtime_error("Window needs an sRGB swapchain with filtered blit support");
    extent = caps.currentExtent;
    auto count = caps.minImageCount + 1;
    if (caps.maxImageCount)
      count = std::min(count, caps.maxImageCount);
    chain = dev.createSwapchainKHRUnique({.surface = surface,
                                          .minImageCount = count,
                                          .imageFormat = format->format,
                                          .imageColorSpace = format->colorSpace,
                                          .imageExtent = extent,
                                          .imageArrayLayers = 1,
                                          .imageUsage = vk::ImageUsageFlagBits::eTransferDst,
                                          .preTransform = caps.currentTransform,
                                          .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque,
                                          .presentMode = vk::PresentModeKHR::eFifo,
                                          .clipped = true});
    images = dev.getSwapchainImagesKHR(*chain);
    acquired = dev.createSemaphoreUnique({});
    // A presentation wait is retired when its own swapchain image is reacquired.
    for (size_t i = 0; i < images.size(); ++i)
      ready.push_back(dev.createSemaphoreUnique({}));
  }

  void present(vk::Device dev, vk::Queue queue, vk::CommandBuffer cmd, vk::Image source,
               vk::Extent2D size) {
    auto index = dev.acquireNextImageKHR(*chain, UINT64_MAX, *acquired).value;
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
    cmd.pipelineBarrier(Stage::eTransfer, Stage::eTransfer, {}, {}, {}, barrier);
    vk::ImageBlit blit{};
    blit.srcSubresource = blit.dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
    blit.srcOffsets[1] = vk::Offset3D{int(size.width), int(size.height), 1};
    blit.dstOffsets[1] = vk::Offset3D{int(extent.width), int(extent.height), 1};
    cmd.blitImage(source, Layout::eTransferSrcOptimal, images[index], Layout::eTransferDstOptimal,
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
    } catch (...) {
      queue.waitIdle();
      throw;
    }
  }
};
