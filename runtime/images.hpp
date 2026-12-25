#pragma once
#include "device.hpp"
#include <bit>
#include <map>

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

using Range = vk::ImageSubresourceRange;

struct Image {
  // The last use of one layer of one level.
  struct Use {
    Layout layout = Layout::eUndefined;
    vk::PipelineStageFlags stage = Stage::eTopOfPipe;
    vk::AccessFlags access{};
    bool operator==(const Use&) const = default;
  };
  vk::UniqueDeviceMemory memory;
  vk::UniqueImage image;
  Range all;
  vk::Extent2D extent;
  vk::Format format;
  Samples rate;
  size_t bytes;
  uint32_t layers;  // Zero without a layer axis.
  std::vector<Use> uses{all.levelCount * all.layerCount};
  std::map<std::pair<Range, vk::ImageViewType>, vk::UniqueImageView> views{};  // Made at the first use.

  size_t at(uint32_t level, uint32_t layer) const { return level * all.layerCount + layer; }
  size_t at(const Range& r) const { return at(r.baseMipLevel, r.baseArrayLayer); }
  Layout layout(const Range& r) const { return uses[at(r)].layout; }
  vk::Extent3D size(uint32_t level) const {
    return {std::max(extent.width >> level, 1u), std::max(extent.height >> level, 1u), 1};
  }
  std::array<vk::Offset3D, 2> corners(uint32_t level) const {
    const auto n = size(level);
    return {vk::Offset3D{}, vk::Offset3D{int(n.width), int(n.height), 1}};
  }
  // Visit every layer of every level.
  void each(const Range& r, auto&& visit) const {
    for (uint32_t k = 0; k < r.levelCount; ++k)
      for (uint32_t i = 0; i < r.layerCount; ++i) visit(at(r.baseMipLevel + k, r.baseArrayLayer + i));
  }
  // Split a range where the key changes. What has no key is left out.
  std::vector<Range> blocks(const Range& r, auto&& key) const {
    std::vector<Range> found;
    for (uint32_t k = r.baseMipLevel; k < r.baseMipLevel + r.levelCount; ++k) {
      for (uint32_t i = r.baseArrayLayer; i < r.baseArrayLayer + r.layerCount; ++i) {
        const auto mine = key(at(k, i));
        if (!mine) continue;
        auto* last = found.empty() ? nullptr : &found.back();
        if (last && last->baseMipLevel == k && last->baseArrayLayer + last->layerCount == i && key(at(*last)) == mine)
          ++last->layerCount;
        else
          found.push_back({r.aspectMask, k, 1, i, 1});
      }
      if (found.size() < 2) continue;
      auto &above = found.end()[-2], &below = found.back();
      if (above.baseMipLevel + above.levelCount == k && below.baseMipLevel == k && key(at(above)) == key(at(below)) &&
          above.baseArrayLayer == below.baseArrayLayer && above.layerCount == below.layerCount) {
        ++above.levelCount;
        found.pop_back();
      }
    }
    return found;
  }
};

inline vk::Extent2D size(const ArrayView& v) {
  const int k = v.shape.rank - 2;
  return {uint32_t(v.shape.at[k + 1]), uint32_t(v.shape.at[k])};
}
inline vk::ImageSubresourceLayers level(const Range& r, uint32_t k = 0) {
  return {r.aspectMask, r.baseMipLevel + k, r.baseArrayLayer, r.layerCount};
}

// A depth image can be tested and read in one draw.
inline Layout sampledLayout(const Image& img) {
  return img.format == depthFormat ? Layout::eDepthStencilReadOnlyOptimal : Layout::eShaderReadOnlyOptimal;
}

// What one layer of one level holds.
struct Pixels {
  std::optional<Color> initial{};
  bool readable = false;
};

struct Target {
  Ref ref;
  Surface kind;
  Image resolved, samples;
  std::vector<Pixels> pixels{};
  uint64_t lent = 0;  // The next job at the time it was handed out.

  size_t bytes() const { return resolved.bytes + samples.bytes; }
  Range range(const ArrayView& v) const {
    return {resolved.all.aspectMask, uint32_t(v.level), uint32_t(v.levels), uint32_t(v.layer), uint32_t(v.layers())};
  }
  Pixels& at(const ArrayView& v) { return pixels[resolved.at(range(v))]; }
  // Only the first level of an image created from a color has four samples.
  bool sampled(const ArrayView& v) const { return kind <= Surface::Depth && !v.level; }
  // Its pixels are defined. Samples are not, so they still need the initial value.
  void define(const Range& r) {
    resolved.each(r, [&](size_t i) {
      pixels[i].readable = true;
      if (!samples.image || i) pixels[i].initial.reset();
    });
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
    const Range all{fmt == depthFormat ? Aspect::eDepth : Aspect::eColor, 0, levels, 0, std::max(layers, 1u)};
    return Image{std::move(mem), std::move(img), all, {w, h}, fmt, samples, size_t(req.size), layers};
  }

  vk::ImageView view(Image& img, const Range& range, vk::ImageViewType type = vk::ImageViewType::e2D) const {
    auto& view = img.views[{range, type}];
    if (!view)
      view = dev.createImageViewUnique(
          {.image = *img.image, .viewType = type, .format = img.format, .subresourceRange = range});
    return *view;
  }

  Target& target(const ArrayView& v) { return targets.at(v.storage->slot); }

  // Free idle images that no job after this serial has used or could have used.
  void dropImages(uint64_t serial) {
    for (auto& t : targets)
      if (t.ref.use_count() == 1 && std::max(t.ref->access.bound, t.lent) <= serial && jobs.ready(t.ref->access.bound)) {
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
          target.resolved.all.levelCount == levels) {
        target.ref->name = name;
        target.lent = jobs.issued + 1;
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
      dropImages(jobs.issued + 1);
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
    t.pixels.resize(t.resolved.uses.size());
    t.ref = ref;
    t.lent = jobs.issued + 1;
    return ref;
  }

  // Only consecutive reads need no barrier.
  void use(vk::CommandBuffer cmd, Image& img, const Range& range, Layout after, vk::PipelineStageFlags to,
           vk::AccessFlags dst) {
    std::vector<vk::ImageMemoryBarrier> barriers;
    vk::PipelineStageFlags from{};
    for (const auto& part : img.blocks(range, [&](size_t i) {
           const auto& last = img.uses[i];
           const bool ready = last.layout == after && after == sampledLayout(img);
           return ready ? std::nullopt : std::optional(last);
         })) {
      const auto& last = img.uses[img.at(part)];
      from |= last.stage;
      barriers.push_back({.srcAccessMask = last.access,
                          .dstAccessMask = dst,
                          .oldLayout = last.layout,
                          .newLayout = after,
                          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                          .image = *img.image,
                          .subresourceRange = part});
    }
    if (barriers.empty()) return;
    cmd.pipelineBarrier(from, to, {}, {}, {}, barriers);
    img.each(range, [&](size_t i) { img.uses[i] = {after, to, dst}; });
  }
  void copyFrom(vk::CommandBuffer cmd, Image& img, const Range& range) {
    use(cmd, img, range, Layout::eTransferSrcOptimal, Stage::eTransfer, Access::eTransferRead);
  }
  void copyTo(vk::CommandBuffer cmd, Image& img, const Range& range) {
    use(cmd, img, range, Layout::eTransferDstOptimal, Stage::eTransfer, Access::eTransferWrite);
  }

  void read(vk::CommandBuffer cmd, Image& img, const Range& range) {
    if (img.format == depthFormat && !computeOnly)
      use(cmd, img, range, sampledLayout(img), shaders | tests,
          Access::eShaderRead | Access::eDepthStencilAttachmentRead);
    else
      use(cmd, img, range, sampledLayout(img), shaders, Access::eShaderRead);
  }
  void read(vk::CommandBuffer cmd, const ArrayView& v) { read(cmd, readable(cmd, v), target(v).range(v)); }

  // A clear can be folded into the next loadOp. A sample or presentation may
  // be the first observer instead. Preserve the initial value for MSAA loads.
  Image& readable(vk::CommandBuffer cmd, const ArrayView& v) {
    auto& t = target(v);
    if (t.kind == Surface::Depth)
      throw std::runtime_error("Cannot sample camera depth " + t.ref->name);
    auto& img = t.resolved;
    for (const auto& part : img.blocks(t.range(v), [&](size_t i) {
           return t.pixels[i].readable ? std::nullopt : std::optional(t.pixels[i].initial.value());
         })) {
      const auto value = *t.pixels[img.at(part)].initial;
      copyTo(cmd, img, part);
      if (img.format != depthFormat)
        cmd.clearColorImage(*img.image, Layout::eTransferDstOptimal, vk::ClearColorValue{value}, part);
      else
        cmd.clearDepthStencilImage(*img.image, Layout::eTransferDstOptimal, {value[0], 0}, part);
      t.define(part);
    }
    return img;
  }

  // Copy the common levels of two images of the same size. A blit also converts between formats.
  void copy(vk::CommandBuffer cmd, Image& a, const Range& from, Image& b, const Range& to) {
    copyFrom(cmd, a, from);
    copyTo(cmd, b, to);
    for (uint32_t k = 0; k < from.levelCount; ++k) {
      const auto src = level(from, k), dst = level(to, k);
      if (a.format == b.format) {
        cmd.copyImage(*a.image, Layout::eTransferSrcOptimal, *b.image, Layout::eTransferDstOptimal,
                      vk::ImageCopy{.srcSubresource = src, .dstSubresource = dst, .extent = a.size(src.mipLevel)});
      } else {
        blit(cmd, a, src, b, dst, vk::Filter::eNearest);
      }
    }
  }
  static void blit(vk::CommandBuffer cmd, Image& a, const vk::ImageSubresourceLayers& src, Image& b,
                   const vk::ImageSubresourceLayers& dst, vk::Filter filter) {
    vk::ImageBlit blit{.srcSubresource = src, .srcOffsets = {{a.corners(src.mipLevel)}},
                       .dstSubresource = dst, .dstOffsets = {{b.corners(dst.mipLevel)}}};
    cmd.blitImage(*a.image, Layout::eTransferSrcOptimal, *b.image, Layout::eTransferDstOptimal, blit, filter);
  }

  // Give one image the values of another. Where the source waits for its initial value, so does the result,
  // unless a copy has to convert it.
  void transfer(const ArrayView& src, const ArrayView& dst) {
    auto &from = target(src), &to = target(dst);
    auto range = from.range(src);
    range.levelCount = uint32_t(std::min(src.levels, dst.levels));
    const auto first = to.range(dst);
    auto same = [&](Range r) {
      r.baseMipLevel += first.baseMipLevel - range.baseMipLevel;
      r.baseArrayLayer += first.baseArrayLayer - range.baseArrayLayer;
      return r;
    };
    const bool convert = from.resolved.format != to.resolved.format;
    const auto parts = from.resolved.blocks(range, [&](size_t i) {
      return from.pixels[i].initial && !convert ? std::nullopt : std::optional(true);
    });
    for (uint32_t k = 0; k < range.levelCount; ++k)
      for (uint32_t i = 0; i < range.layerCount; ++i) {
        auto value = from.pixels[from.resolved.at(range.baseMipLevel + k, range.baseArrayLayer + i)].initial;
        if (convert) value.reset();
        to.pixels[to.resolved.at(first.baseMipLevel + k, first.baseArrayLayer + i)] = {value, !value};
      }
    if (parts.empty()) return;
    const bool four = from.samples.image && to.samples.image && !src.level && !dst.level && parts[0].baseMipLevel == 0;
    record(src, dst, [&](vk::CommandBuffer cmd) {
      if (convert) readable(cmd, src);
      size_t texels = 0;
      auto move = [&](Image& a, Image& b, const Range& part) {
        copy(cmd, a, part, b, same(part));
        for (uint32_t k = 0; k < part.levelCount; ++k) {
          const auto n = a.size(part.baseMipLevel + k);
          texels += size_t(n.width) * n.height * part.layerCount * size_t(a.rate);
        }
      };
      for (const auto& part : parts) move(from.resolved, to.resolved, part);
      if (four) move(from.samples, to.samples, from.samples.all);
      arrays.imageCopy(texels * dst.stride);
    });
  }
  void record(const ArrayView& src, const ArrayView& dst, auto&& commands) {
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::ReadWrite}}, {}, [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) { commands(cmd); });
    });
  }

  void bind(Frames& frames) {
    frames.surface = [&](const std::string& name, Surface kind, Index shape, int channels) {
      const auto [layers, h, w] = shape.rank > 2 ? shape.at : std::array{0, shape.at[0], shape.at[1]};
      auto ref = acquire(name, kind, {uint32_t(w), uint32_t(h)}, pixelFormat(kind, channels), uint32_t(layers));
      auto& t = targets.at(ref->slot);
      const bool depth = t.resolved.format == depthFormat;
      std::ranges::fill(t.pixels, Pixels{Color{depth ? 1.0f : 0.0f}});
      const bool full = depth || kind == Surface::Float;
      const size_t texel = channels * (full ? 4 : kind == Surface::Half ? 2 : 1);
      return ArrayView{ref, std::max(layers, 1) * h * w, texel, ArrayRole::Image, {}, {}, shape};
    };
    // Storage of its own for an image like this one.
    auto another = [&](const ArrayView& src, int levels) {
      const auto& t = target(src);
      const auto kind = t.kind == Surface::Color && !t.sampled(src) ? Surface::Srgb8 : t.kind;
      auto dst = src;
      dst.version.reset();
      dst.whole = nullptr;
      dst.layer = dst.level = 0;
      dst.levels = levels;
      dst.storage = acquire(src.storage->name, kind, size(src), t.resolved.format,
                            src.shape.rank > 2 ? uint32_t(src.layers()) : 0, uint32_t(levels));
      std::ranges::fill(target(dst).pixels, Pixels{{}, true});
      return dst;
    };
    frames.nextImage = [&, another](const ArrayView& src, bool preserve) {
      auto dst = another(src, src.levels);
      if (preserve) transfer(src, dst);
      return dst;
    };
    frames.copyImage = [&](const ArrayView& src, const ArrayView& dst, const char* site) {
      auto &from = target(src), &to = target(dst);
      // Colors are resolved when they are drawn, but depths with four samples are not.
      if (from.sampled(src) != to.sampled(dst) && (to.sampled(dst) || to.kind == Surface::Depth32))
        frames.fail("VG E0102  Cannot copy " + from.ref->name + " into a part of " + to.ref->name +
                    ", because only one of them has four samples per pixel", site);
      transfer(src, dst);
    };
    frames.smaller = [&, another](const ArrayView& src) {
      const auto [w, h] = size(src);
      auto dst = another(src, std::bit_width(std::max(w, h)));
      auto first = src;
      first.levels = 1;
      transfer(first, dst);
      auto& t = target(dst);
      auto& img = t.resolved;
      auto top = img.all;
      top.levelCount = 1;
      const auto parts = img.blocks(
          top, [&](size_t i) { return t.pixels[i].initial ? std::nullopt : std::optional(true); });
      for (size_t i = img.all.layerCount; i < t.pixels.size(); ++i) t.pixels[i] = t.pixels[i - img.all.layerCount];
      if (parts.empty() || dst.levels == 1) return dst;
      record(dst, dst, [&](vk::CommandBuffer cmd) {
        for (auto part : parts)
          for (; part.baseMipLevel + 1 < img.all.levelCount; ++part.baseMipLevel) {
            auto next = part;
            ++next.baseMipLevel;
            copyFrom(cmd, img, part);
            copyTo(cmd, img, next);
            blit(cmd, img, level(part), img, level(next), vk::Filter::eLinear);
          }
      });
      return dst;
    };
    frames.reset = [&](const ArrayView& v, Color initial) {
      auto& t = target(v);
      if (t.resolved.format == depthFormat && !(initial[0] >= 0 && initial[0] <= 1))
        throw std::runtime_error("Initial depth must be in [0,1]");
      t.resolved.each(t.range(v), [&](size_t i) { t.pixels[i] = {initial}; });
    };
  }
};
