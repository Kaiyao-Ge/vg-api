#pragma once
#include "device.hpp"
#include <bit>

// One, two or four components of each storage format. sRGB encodes colors, so it always has four.
inline vk::Format pixelFormat(Surface kind, int channels) {
  using F = vk::Format;
  constexpr F formats[][3] = {{F::eR16Sfloat, F::eR16G16Sfloat, F::eR16G16B16A16Sfloat},
                              {F::eR32Sfloat, F::eR32G32Sfloat, F::eR32G32B32A32Sfloat},
                              {F::eR8Unorm, F::eR8G8Unorm, F::eR8G8B8A8Unorm}};
  if (kind == Surface::Color || kind == Surface::Srgb8)
    return colorFormat;
  if (kind == Surface::Depth || kind == Surface::Depth32)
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
  Samples rate;
  size_t bytes;
  uint32_t layers;  // Zero without a layer axis.
  bool filtered = false;  // The other levels match level 0.
  Layout layout = Layout::eUndefined;
  vk::PipelineStageFlags stage = Stage::eTopOfPipe;
  vk::AccessFlags access{};
};

// A depth image can be tested and read in one draw.
inline Layout sampledLayout(const Image& img) {
  return img.format == depthFormat ? Layout::eDepthStencilReadOnlyOptimal : Layout::eShaderReadOnlyOptimal;
}

struct Target {
  Ref ref;
  Surface kind;
  Image resolved, samples;
  std::optional<Color> initial{};
  bool readable = false;

  size_t bytes() const { return resolved.bytes + samples.bytes; }
  // Its pixels are defined. Samples are not, so they still need the initial value.
  void define() {
    readable = true;
    if (!samples.image) initial.reset();
  }
};

// All images of a program. A slot is free for the next image when only the pool still refers to it.
struct ImagePool {
  using Usage = vk::ImageUsageFlagBits;
  Device& device;
  GpuQueue& jobs;
  Schedule& schedule;
  ArrayStore& arrays;
  const vk::Device dev = device.dev;
  const vk::PhysicalDeviceLimits& limits = device.limits;
  const bool computeOnly = device.computeOnly;
  const Samples samples = colorSamples();
  uint64_t imageBytes = 0, allocations = 0;
  uint64_t frameStart = 0;  // The last job of the previous frame.
  std::vector<Target> targets{};
  // Reads may follow in any shader stage without another barrier.
  const vk::PipelineStageFlags shaders =
      computeOnly ? Stage::eComputeShader : Stage::eVertexShader | Stage::eFragmentShader | Stage::eComputeShader;
  const vk::PipelineStageFlags tests = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;

  // Only color targets use MSAA. Sampled depth images remain single-sampled.
  Samples colorSamples() const {
    auto supported = [&](vk::Format fmt, vk::ImageUsageFlags usage) {
      return device.gpu
          .getImageFormatProperties(fmt, vk::ImageType::e2D, vk::ImageTiling::eOptimal, usage, {})
          .sampleCounts;
    };
    const auto copied = Usage::eTransferSrc | Usage::eTransferDst;
    if (!computeOnly && (supported(colorFormat, copied | Usage::eColorAttachment) &
                         supported(depthFormat, copied | Usage::eDepthStencilAttachment) & Samples::e4))
      return Samples::e4;
    return Samples::e1;
  }

  Image image(uint32_t w, uint32_t h, vk::Format fmt, vk::ImageUsageFlags usage,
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
    auto mem = device.allocate(req, vk::MemoryPropertyFlagBits::eDeviceLocal);
    imageBytes += req.size;
    ++allocations;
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
                 samples, size_t(req.size), layers};
  }

  // Free idle images that no job issued after this serial has used.
  void dropImages(uint64_t serial) {
    for (auto& t : targets)
      if (t.ref.use_count() == 1 && t.ref->access.bound <= serial && jobs.ready(t.ref->access.bound)) {
        imageBytes -= t.bytes();
        Target retired{};
        std::swap(retired, t);
      }
  }

  Ref acquire(const std::string& name, Surface kind, vk::Extent2D extent, vk::Format format,
              uint32_t layers = 0, uint32_t levels = 1) {
    // The next GPU use is ordered after this slot's previous users by Schedule.
    for (auto& target : targets) {
      if (target.ref.use_count() == 1 && target.kind == kind && target.resolved.extent == extent &&
          target.resolved.format == format && target.resolved.layers == layers &&
          target.resolved.range.levelCount == levels) {
        target.ref->name = name;
        return target.ref;
      }
    }
    // This frame's images stay for the next one. A miss that dropped them would lead to the next miss.
    dropImages(frameStart);
    size_t waiting = 0;
    for (const auto& t : targets)
      if (t.ref.use_count() == 1)
        waiting += t.bytes();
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
      usage |= Usage::eTransferSrc | Usage::eTransferDst;
    if (kind == Surface::Color && samples != Samples::e1)
      t.samples = image(extent.width, extent.height, format, usage, samples);
    if (kind != Surface::Samples && kind != Surface::Depth)
      usage |= Usage::eSampled;
    if (kind == Surface::Half || kind == Surface::Float || kind == Surface::Unorm8)
      usage |= Usage::eStorage;
    const auto rate = kind == Surface::Samples ? Samples::e4 : kind == Surface::Depth ? samples : Samples::e1;
    t.resolved = image(extent.width, extent.height, format, usage, rate, layers, levels);
    t.ref = ref;
    return ref;
  }

  // Track the last use of each physical image. Only consecutive reads need no barrier.
  void use(vk::CommandBuffer cmd, Image& img, Layout after, vk::PipelineStageFlags to,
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
  }

  void read(vk::CommandBuffer cmd, Image& img) {
    if (img.format == depthFormat && !computeOnly)
      use(cmd, img, sampledLayout(img), shaders | tests, Access::eShaderRead | Access::eDepthStencilAttachmentRead);
    else
      use(cmd, img, sampledLayout(img), shaders, Access::eShaderRead);
  }

  // A clear can be folded into the next loadOp. A sample or presentation may
  // be the first observer instead. Preserve the initial value for MSAA loads.
  Image& readable(vk::CommandBuffer cmd, Target& t) {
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
  }

  void bind(Frames& frames) {
    frames.surface = [&](const std::string& name, Surface kind, Index shape, int channels) {
      const auto [layers, h, w] = shape.rank > 2 ? shape.at : std::array{0, shape.at[0], shape.at[1]};
      auto ref = acquire(name, kind, {uint32_t(w), uint32_t(h)}, pixelFormat(kind, channels), uint32_t(layers));
      auto& t = targets.at(ref->slot);
      const bool depth = t.resolved.format == depthFormat;
      t.initial = Color{depth ? 1.0f : 0.0f};
      t.readable = false;
      const bool full = depth || kind == Surface::Float;
      const size_t texel = channels * (full ? 4 : kind == Surface::Half ? 2 : 1);
      return ArrayView{ref, std::max(layers, 1) * h * w, texel, ArrayRole::Image, {}, {}, shape};
    };
    // An image of the same kind. If the source waits for its initial value, so does the new one.
    auto another = [&](const ArrayView& src, uint32_t levels = 1) {
      const auto slot = src.storage->slot;
      const auto& img = targets.at(slot).resolved;
      auto dst = src;
      dst.version.reset();
      dst.storage = acquire(src.storage->name, targets.at(slot).kind, img.extent, img.format, img.layers, levels);
      auto& to = targets.at(dst.storage->slot);
      to.initial = targets.at(slot).initial;
      to.readable = !to.initial;
      return dst;
    };
    // Copy level 0 of all layers and the samples, then record more work on the new image.
    auto copy = [&](const ArrayView& src, const ArrayView& dst, auto finish) {
      schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {}, [&](uint64_t dependency, auto&&) {
        return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
          auto& from = targets.at(src.storage->slot);
          auto& to = targets.at(dst.storage->slot);
          size_t texels = 0;
          auto move = [&](Image& a, Image& b) {
            use(cmd, a, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
            use(cmd, b, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
            const vk::ImageSubresourceLayers all{a.range.aspectMask, 0, 0, a.range.layerCount};
            vk::ImageCopy region{.srcSubresource = all, .dstSubresource = all,
                                 .extent = {a.extent.width, a.extent.height, 1}};
            cmd.copyImage(*a.image, a.layout, *b.image, b.layout, region);
            texels += size_t(src.count) * size_t(a.rate);
          };
          if (!from.readable)
            readable(cmd, from);
          move(from.resolved, to.resolved);
          if (from.samples.image && !from.initial)
            move(from.samples, to.samples);
          finish(cmd, to.resolved);
          arrays.imageCopy(texels * src.stride);
        });
      });
    };
    frames.nextImage = [&, another, copy](const ArrayView& src, bool preserve) {
      auto dst = another(src);
      if (preserve && !targets.at(dst.storage->slot).initial)
        copy(src, dst, [](vk::CommandBuffer, Image&) {});
      return dst;
    };
    frames.setLayer = [&](const ArrayView& dst, int i, const ArrayView& src) {
      schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::ReadWrite}}, {},
                      [&](uint64_t dependency, auto&&) {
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
    frames.levels = [&, another, copy](const ArrayView& src) {
      const auto size = targets.at(src.storage->slot).resolved.extent;
      const auto levels = uint32_t(std::bit_width(std::max(size.width, size.height)));
      auto dst = another(src, levels);
      targets.at(dst.storage->slot).define();
      copy(src, dst, [&](vk::CommandBuffer cmd, Image& b) {
        const auto layers = b.range.layerCount;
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
  }
};
