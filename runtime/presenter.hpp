#pragma once
#include "images.hpp"
#include <chrono>

using Clock = std::chrono::steady_clock;

// The frame loop, and the way out of an image: to the window, or to a buffer that the CPU reads at the end.
struct Presenter {
  const vg::Options& options;
  Device& device;
  GpuQueue& jobs;
  ArrayStore& arrays;
  ImagePool& images;
  Frames& frames;
  const vk::Device dev = device.dev;
  const bool live = device.live;
  const size_t limit = options.frames;
  Buffer readback{};
  vk::UniqueCommandPool commands = dev.createCommandPoolUnique({.queueFamilyIndex = device.family});
  vk::CommandBuffer presentCmd =
      dev.allocateCommandBuffers({.commandPool = *commands, .commandBufferCount = 1})[0];
  Clock::time_point start{};
  size_t frame = 0, imageCopies = 0, imageCopyBytes = 0;
  vk::Extent2D shown{width, height};
  bool active = false, presented = false, finished = false;
  ArrayView implicit{};
  std::string output{};

  void observe(const ArrayView& source) {
    frames.check();
    auto& target = images.target(source);
    const auto range = target.range(source);
    output = source.storage->name;
    shown = size(source);
    if (live) {
      jobs.flush();  // The swapchain submits directly to the same queue.
      if (!device.swapchain->acquire())
        return;
      dev.resetCommandPool(*commands);
      presentCmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
      auto& color = images.readable(presentCmd, source);
      images.copyFrom(presentCmd, color, range);
      device.swapchain->present(device.queue, presentCmd, *color.image, level(range), shown);
      device.queue.waitIdle();
      return;
    }
    const size_t bytes = size_t(shown.width) * shown.height * 4;
    if (readback.capacity < bytes) {
      if (readback.buffer)
        jobs.wait(jobs.issued);
      auto next = device.buffer(bytes, vk::BufferUsageFlagBits::eTransferDst);
      std::swap(readback, next);
    }
    // A blit encodes linear pixels as sRGB.
    const bool encode = target.resolved.format != colorFormat;
    const auto result = encode ? frames.surface("shown", Surface::Srgb8, source.shape, 4) : source;
    auto serial = jobs.submit(jobs.issued, [&](vk::CommandBuffer cmd, size_t) {
      auto& color = images.target(result).resolved;
      const auto drawn = images.target(result).range(result);
      if (encode) {
        images.copy(cmd, images.readable(cmd, source), range, color, drawn);
        images.target(result).define(drawn);
      }
      images.copyFrom(cmd, images.readable(cmd, result), drawn);
      vk::BufferImageCopy copy{.imageSubresource = level(drawn),
                               .imageExtent = {shown.width, shown.height, 1}};
      cmd.copyImageToBuffer(*color.image, Layout::eTransferSrcOptimal, *readback.buffer, copy);
      ++imageCopies;
      imageCopyBytes += bytes;
    });
    source.storage->access.record(AccessMode::Read, serial);
    if (encode)
      result.storage->access.record(AccessMode::Write, serial);
  }
  void finishFrame() {
    if (!active)
      return;
    arrays.trim();
    images.dropImages(images.frameStart);
    images.frameStart = jobs.issued;
    active = false;
    ++frame;
    if (live && !presented && implicit.storage)
      observe(implicit);
  }

  void bind() {
    frames.present = [&](const ArrayView& image, const char* site) {
      if (!active || presented)
        frames.fail("Expected one present per active frame", site);
      observe(image);
      presented = true;
      implicit = {};
    };
    frames.next = [&] {
      finishFrame();
      finished = finished || (limit && frame >= limit) || (live && !device.window.poll());
      if (finished)
        return false;
      if (live) {
        device.swapchain->resize();
        if (options.input) {
          auto& input = *options.input;
          const auto [w, h] = device.swapchain->extent;
          device.window.snapshot(input);
          input.width = int(w);
          input.height = int(h);
          if (!frame) shown = device.swapchain->extent;
          const auto [corner, area] = fit(shown, device.swapchain->extent);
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
      implicit = {};
      presented = false;
      active = true;
      return true;
    };
  }
};
