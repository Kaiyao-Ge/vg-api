#pragma once
#include "images.hpp"
#include "pipelines.hpp"
#include "presenter.hpp"

struct Counts {
  size_t dispatches = 0, triangles = 0, passes = 0, draws = 0;
  size_t indirectDispatches = 0, indirectDraws = 0;
};

// One call of a loop, or of consecutive draws into the same targets.
struct Launch {
  Device& device;
  GpuQueue& jobs;
  Plan& plan;
  ArrayStore& arrays;
  Pipelines& pipelines;
  Frames& frames;
  ImagePool& images;
  Presenter& presenter;
  Counts& counts;
  const Batch& batch;
  const DispatchSize& work;
  Arrays args;
  Bindings bindings;
  std::string_view function;
  const vk::PhysicalDeviceLimits& limits = device.limits;
  Schedule& schedule = plan.schedule;
  std::vector<Loop>& loops = plan.loops;
  std::vector<Target>& targets = images.targets;
  Loop& loop = loops.at(batch.begin);
  const int* count = std::get_if<int>(&work);
  const Index shape = loop.tile.width ? frames.diag.current.range : Index(count ? *count : 0);
  // Four samples per pixel only live during the draw. The images hold their average.
  std::vector<Ref> scratch{};
  // The targets of a draw, all of one size.
  std::vector<const ArrayView*> colors{};
  std::vector<vk::Format> formats{};
  const ArrayView* depth = nullptr;
  vk::Extent2D extent{};
  Samples rate = Samples::e1;
  // The job that is being recorded.
  vk::CommandBuffer cmd{};
  size_t slot = 0;

  const ArrayView& resolved(const std::string& name) const { return schedule.resolve(bindings, name); }
  const ArrayView& mesh(const Loop& op) const {
    return std::ranges::find(bindings, op.source + ".vertices", &Binding::name)->view;
  }
  uint32_t corners(const Loop& op) const {
    const auto& m = mesh(op);
    return uint32_t(m.indices ? m.indices->count : m.count);
  }
  // Reuse the count produced by any variable-length array. Vertex count is
  // known at binding time. Only the device reads the live instance count.
  const ArrayView& items(const Loop& op) const {
    if (*op.instances >= args.size())
      throw std::runtime_error("Missing instance domain");
    return args.begin()[*op.instances].view;
  }
  Image& sample(size_t i) const { return targets.at(scratch[i]->slot).resolved; }

  void run() {
    if (args.size() > plan.arraySlots + plan.maxReads + plan.storageImages)
      throw std::runtime_error("Invalid binding count");
    if (loop.kind == "kernel" && count && !*count)
      return;
    const auto [across, down] = loop.tile;
    const auto most = across ? Index(device.mostItems(1, down), device.mostItems(0, across)) : Index(frames.maxItems);
    if (loop.kind == "kernel")
      frames.fit(shape, most);
    for (const auto& arg : args) {
      if (!arg.view.image()) continue;
      const auto& t = images.target(arg.view);
      if (arg.access != AccessMode::Read && t.resolved.format == colorFormat)
        frames.fail("VG E0102  A loop cannot write " + arg.view.storage->name + ", which is stored as srgb8", nullptr);
      if (t.kind == Surface::Depth)
        frames.fail("VG E0102  Cannot read " + t.ref->name +
                    ", which has four samples per pixel. Create it with a height and a width", nullptr);
    }
    // Only the legacy implicit targets carry initialization on the first write.
    for (const auto& [name, mode] : batch.effects) {
      if (mode != AccessMode::Write)
        continue;
      auto& image = schedule.globals[name];
      const bool color = name == batch.output;
      if (!image.storage)
        image = batch.output.empty()
                    ? frames.surface(name, Surface::Depth32, {int(shadowSize), int(shadowSize)}, 1)
                    : frames.surface(name, color ? Surface::Color : Surface::Depth, {int(height), int(width)},
                                     color ? 4 : 1);
      frames.reset(image, {color ? 0.f : 1.f});
    }
    findTargets();
    arrays.prepare(args, count);
    for (const auto& binding : bindings)
      if (!binding.view.image())
        arrays.prepare(binding.view);
    schedule.submit(batch, args, bindings, [&](uint64_t dependency, auto&&) {
      return jobs.submit(dependency, [&](vk::CommandBuffer buffer, size_t index) {
        cmd = buffer;
        slot = index;
        record();
      });
    });
    for (const auto& ref : scratch)
      ref->access.record(AccessMode::Write, jobs.issued);
  }

  void findTargets() {
    auto multisampled = [&](const std::string& name) {
      const auto& v = resolved(name);
      const auto& t = images.target(v);
      if (t.sampled(v))
        frames.fail("VG E0102  smooth expects images created with lengths, not " + name, nullptr);
      scratch.push_back(images.acquire("samples", Surface::Samples, size(v), t.resolved.format));
    };
    if (loop.smooth) {
      std::ranges::for_each(loop.colors, multisampled);
      if (!loop.depth.empty()) multisampled(loop.depth);
    }
    auto attach = [&](const std::string& name) {
      const auto& v = resolved(name);
      const auto& t = images.target(v);
      const auto mine = size(v);
      const auto count = t.sampled(v) ? images.samples : Samples::e1;
      if (!extent.width) {
        extent = mine;
        rate = loop.smooth ? Samples::e4 : count;
      }
      if (mine != extent)
        frames.fail("VG E0202  Targets have different sizes (" + std::to_string(extent.height) + " x " +
                    std::to_string(extent.width) + " vs " + std::to_string(mine.height) + " x " +
                    std::to_string(mine.width) + ")", nullptr);
      if (count != rate && !loop.smooth) {
        auto four = t.ref->name, one = images.target(resolved(loop.colors.front())).ref->name;
        if (count == Samples::e1) std::swap(four, one);
        frames.fail("VG E0102  " + four + " has four samples per pixel and " + one +
                    " has one. Create " + four + " with a height and a width too", nullptr);
      }
      return &v;
    };
    for (const auto& name : loop.colors) {
      const auto& t = images.target(*colors.emplace_back(attach(name)));
      formats.push_back(t.resolved.format);
      if (loop.kind != "color" && !(device.gpu.getFormatProperties(formats.back()).optimalTilingFeatures &
                                    vk::FormatFeatureFlagBits::eColorAttachmentBlend))
        frames.fail("VG E0102  This device cannot blend into the format of " + t.ref->name, nullptr);
    }
    if (colors.size() > limits.maxColorAttachments)
      frames.fail("VG E0102  This device draws into " + std::to_string(limits.maxColorAttachments) +
                  " images at once, not " + std::to_string(colors.size()), nullptr);
    if (!loop.depth.empty())
      depth = attach(loop.depth);
  }

  void checkFeedback(const ArrayView& v) const {
    const bool written = std::ranges::any_of(colors, [&](auto* t) { return overlap(*t, v); });
    if (written || (depth && overlap(*depth, v) && !loop.tested))
      throw std::runtime_error(std::string(function) + ": image feedback on " + v.storage->name);
  }

  void record() {
    const auto& globals = plan.globals;
    if (pipelines.buffered)
      std::memcpy(pipelines.blockData + slot * pipelines.blockBytes, globals.data(), pipelines.globalBytes);
    else if (!globals.empty())
      cmd.pushConstants(*pipelines.layout, pipelines.range.stageFlags, 0, pipelines.range.size, globals.data());
    for (const auto& arg : args) {
      if (!arg.view.image())
        continue;
      if (arg.access == AccessMode::Read) {
        images.read(cmd, arg.view);
        continue;
      }
      auto& t = images.target(arg.view);
      const auto range = t.range(arg.view);
      if (arg.writesEach && arg.access == AccessMode::Write && count && *count == arg.view.count)
        t.define(range);  // Every pixel gets a new value.
      images.use(cmd, images.readable(cmd, arg.view), range, Layout::eGeneral, images.shaders,
                 Access::eShaderRead | Access::eShaderWrite);
    }
    if (loop.colors.empty() && loop.depth.empty())
      dispatch();
    else
      draw();
  }

  void fetch(const Loop& op) {
    for (const auto& name : op.reads)
      images.read(cmd, resolved(name));
  }

  // A recording slot is safe to update after its previous submission completes.
  // Resolve even mesh and sampler descriptors again: the actuals may have changed.
  std::array<vk::DescriptorSet, 2> bindingsFor(Loop& loop) {
    auto& set = loop.sets[slot];
    if (!set)
      set = pipelines.newSet(*pipelines.descriptors);
    if (loop.kind != "kernel") {
      const auto& vertices = mesh(loop);
      pipelines.bindStorage(set, 0, arrays.buffer(vertices.storage->slot), vertices.count * vertices.stride);
    }
    using Type = vk::DescriptorType;
    // The compiler numbers the bindings of each kind in this order.
    uint32_t index = pipelines.arrayBase, fetched = pipelines.storageSlots;
    uint32_t stored = fetched + plan.maxReads;
    auto bindImage = [&](const ArrayView& v, bool read, bool cube = false) {
      using View = vk::ImageViewType;
      auto& t = images.target(v);
      const auto kind = cube ? View::eCube : v.shape.rank > 2 ? View::e2DArray : View::e2D;
      vk::DescriptorImageInfo info{{}, images.view(t.resolved, t.range(v), kind),
                                   read ? sampledLayout(t.resolved) : Layout::eGeneral};
      vk::WriteDescriptorSet write{.dstSet = set,
                                   .dstBinding = read ? fetched++ : stored++,
                                   .descriptorCount = 1,
                                   .descriptorType = read ? Type::eSampledImage : Type::eStorageImage,
                                   .pImageInfo = &info};
      device.dev.updateDescriptorSets(write, {});
    };
    for (const auto& arg : args) {
      if (arg.view.image())
        bindImage(arg.view, arg.access == AccessMode::Read);
      else
        pipelines.bindStorage(set, index++, arrays.buffer(arg.view.storage->slot), arg.view.count * arg.view.stride);
    }
    for (const auto& name : loop.reads)
      bindImage(resolved(name), true);
    for (auto i : loop.cubes)
      bindImage(args.begin()[i].view, true, true);
    if (loop.smooth) {
      for (const auto& name : loop.colors)
        bindImage(resolved(name), true);
      if (!loop.depth.empty())
        bindImage(resolved(loop.depth), true);
    }
    return {set, pipelines.samplerSet};
  }

  void bind(vk::PipelineBindPoint point, const std::array<vk::DescriptorSet, 2>& sets) {
    const auto offset = uint32_t(slot) * pipelines.blockBytes;
    cmd.bindDescriptorSets(point, *pipelines.layout, 0, sets, {pipelines.buffered, &offset});
  }

  void dispatch() {
    const auto [across, down] = loop.tile;
    fetch(loop);
    bind(vk::PipelineBindPoint::eCompute, bindingsFor(loop));
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *loop.pipelines.at({}));
    if (across) {
      cmd.dispatch(1 + (shape.at[1] - 1) / across, 1 + (shape.at[0] - 1) / down, 1);
    } else if (count) {
      const uint32_t items = loop.kind == "kernel" ? uint32_t(*count) : uint32_t(mesh(loop).count);
      const uint32_t groups = 1 + (items - 1) / plan.workgroupSize;
      if (groups > limits.maxComputeWorkGroupCount[0])
        throw std::runtime_error("Too many elements for one dispatch: " + loop.source);
      cmd.dispatch(groups, 1, 1);
    } else {
      const auto [src, dst] = std::get<DeviceRange>(work);
      const auto command = *arrays.buffer(src).buffer;
      cmd.dispatchIndirect(command, 0);
      ++counts.indirectDispatches;
      // Preserve the result length even when zero groups run or src is later reused.
      if (src != dst) {
        // A helper can read the previous destination length during this map. AMD skips a barrier without accesses.
        vk::MemoryBarrier read{.srcAccessMask = Access::eShaderRead, .dstAccessMask = Access::eTransferWrite};
        for (const auto& arg : args)
          if (arg.view.storage->slot == dst && arg.access == AccessMode::ReadWrite)
            cmd.pipelineBarrier(Stage::eComputeShader, Stage::eTransfer, {}, read, {}, {});
        constexpr auto bytes = sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t);
        arrays.controlCopy(bytes);
        cmd.copyBuffer(command, *arrays.buffer(dst).buffer, vk::BufferCopy{.size = bytes});
      }
    }
    ++counts.dispatches;
  }

  // The GPU knows the instance count of this draw.
  void writePacket(Loop& draw) {
    auto& packet = draw.draws[slot];
    if (!packet.buffer)
      packet = device.buffer(sizeof(vk::DrawIndexedIndirectCommand),
                             vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndirectBuffer);
    const auto dst = *packet.buffer;
    const auto src = *arrays.buffer(items(draw).length->storage->slot).buffer;
    const auto n = corners(draw);
    // Both commands start with the corners and the instances. The rest is zero.
    cmd.updateBuffer(dst, 0, sizeof(n), &n);
    arrays.controlUpload(sizeof(n));
    arrays.controlCopy(sizeof(uint32_t));
    cmd.copyBuffer(
        src, dst,
        vk::BufferCopy{.srcOffset = sizeof(vk::DispatchIndirectCommand),
                       .dstOffset = offsetof(vk::DrawIndirectCommand, instanceCount),
                       .size = sizeof(uint32_t)});
    cmd.fillBuffer(dst, offsetof(vk::DrawIndirectCommand, firstVertex),
                   3 * sizeof(uint32_t), 0);
    vk::MemoryBarrier ready{.srcAccessMask = Access::eTransferWrite,
                            .dstAccessMask = Access::eIndirectCommandRead};
    cmd.pipelineBarrier(Stage::eTransfer, Stage::eDrawIndirect, {}, ready, {}, {});
  }

  vk::RenderingAttachmentInfo attachment(Pixels& pixels, Image& img, const Range& range) const {
    auto& initial = pixels.initial;
    vk::RenderingAttachmentInfo result{.imageView = images.view(img, range),
                                       .imageLayout = img.layout(range),
                                       .loadOp = initial ? vk::AttachmentLoadOp::eClear
                                                         : vk::AttachmentLoadOp::eLoad,
                                       .storeOp = vk::AttachmentStoreOp::eStore};
    if (initial) {
      if (img.format != depthFormat)
        result.clearValue.color = vk::ClearColorValue{*initial};
      else
        result.clearValue.depthStencil = vk::ClearDepthStencilValue{(*initial)[0], 0};
    }
    pixels = {{}, true};
    return result;
  }

  void write(Image& img, const Range& range) {
    // Resolving a depth image is a color output for synchronization.
    const auto output = Stage::eColorAttachmentOutput;
    const auto color = Access::eColorAttachmentRead | Access::eColorAttachmentWrite;
    if (img.format != depthFormat)
      images.use(cmd, img, range, Layout::eColorAttachmentOptimal, output, color);
    else
      images.use(cmd, img, range, Layout::eDepthStencilAttachmentOptimal,
                 loop.smooth ? images.tests | output : images.tests,
                 Access::eDepthStencilAttachmentRead | Access::eDepthStencilAttachmentWrite |
                     (loop.smooth ? color : vk::AccessFlags{}));
  }

  void render(const auto& outputs, const auto& zOut, auto&& body) {
    const vk::Rect2D rect{{}, extent};
    cmd.beginRendering({.renderArea = rect,
                        .layerCount = 1,
                        .colorAttachmentCount = uint32_t(outputs.size()),
                        .pColorAttachments = outputs.data(),
                        .pDepthAttachment = depth ? &zOut : nullptr});
    cmd.setViewport(0, vk::Viewport{0, 0, float(extent.width), float(extent.height), 0, 1});
    cmd.setScissor(0, rect);
    body();
    cmd.endRendering();
  }

  // Unless every image was just cleared, its pixels are the starting value of all samples.
  void loadSamples(const std::vector<const ArrayView*>& all, const std::array<vk::DescriptorSet, 2>& sets) {
    std::vector<vk::RenderingAttachmentInfo> outputs;
    vk::RenderingAttachmentInfo zOut{};
    for (size_t i = 0; i < all.size(); ++i) {
      auto& img = sample(i);
      images.read(cmd, *all[i]);
      write(img, img.all);
      outputs.push_back({.imageView = images.view(img, img.all),
                         .imageLayout = img.layout(img.all),
                         .loadOp = vk::AttachmentLoadOp::eDontCare,
                         .storeOp = vk::AttachmentStoreOp::eStore});
    }
    if (depth) {
      zOut = outputs.back();
      outputs.pop_back();
    }
    auto& load = pipelines.loads[batch.begin];
    load.kind = "load";
    load.depth = loop.depth;
    render(outputs, zOut, [&] {
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics,
                       pipelines.draw(load, std::to_string(batch.begin) + ".load", formats, rate));
      bind(vk::PipelineBindPoint::eGraphics, sets);
      cmd.draw(3, 1, 0, 0);
    });
  }

  void draw() {
    ++counts.passes;
    for (size_t i = batch.begin; i < batch.end; ++i) {
      auto& draw = loops[i];
      if (draw.instances && items(draw).length)
        writePacket(draw);
      for (const auto& name : draw.reads)
        checkFeedback(resolved(name));
      fetch(draw);
    }
    for (const auto& arg : args)
      checkFeedback(arg.view);
    std::vector<std::array<vk::DescriptorSet, 2>> sets;
    for (auto j = batch.begin; j < batch.end; ++j)
      sets.push_back(bindingsFor(loops[j]));
    auto all = colors;
    if (depth)
      all.push_back(depth);
    if (loop.smooth && (loop.tested || !std::ranges::all_of(all, [&](auto* v) {
          return images.target(*v).at(*v).initial.has_value();
        })))
      loadSamples(all, sets[0]);
    std::vector<vk::RenderingAttachmentInfo> outputs;
    vk::RenderingAttachmentInfo zOut{};
    for (size_t i = 0; i < all.size(); ++i) {
      auto& t = images.target(*all[i]);
      const auto range = t.range(*all[i]);
      const bool color = t.resolved.format != depthFormat;
      if (t.kind == Surface::Depth32 && loop.tested && !loop.smooth) {
        images.read(cmd, *all[i]);
        zOut = attachment(t.at(*all[i]), t.resolved, range);
        zOut.storeOp = vk::AttachmentStoreOp::eNone;
        continue;
      }
      auto* samples = loop.smooth ? &sample(i) : t.samples.image && t.sampled(*all[i]) ? &t.samples : nullptr;
      auto& img = samples ? *samples : t.resolved;
      const auto drawn = samples ? img.all : range;
      write(img, drawn);
      auto result = attachment(t.at(*all[i]), img, drawn);
      if (samples && (color || !loop.tested)) {
        write(t.resolved, range);
        result.resolveMode = color ? vk::ResolveModeFlagBits::eAverage : vk::ResolveModeFlagBits::eSampleZero;
        result.resolveImageView = images.view(t.resolved, range);
        result.resolveImageLayout = t.resolved.layout(range);
      }
      if (loop.smooth)
        result.storeOp = vk::AttachmentStoreOp::eDontCare;
      if (color)
        outputs.push_back(result);
      else
        zOut = result;
    }
    if (!batch.output.empty()) {
      if (!presenter.active)
        frames.fail("Draw into the undeclared image " + batch.output + " inside nextFrame()", nullptr);
      if (!presenter.presented)
        presenter.implicit = resolved(batch.output);
    }
    render(outputs, zOut, [&] {
      for (auto j = batch.begin; j < batch.end; ++j) {
        auto& draw = loops[j];
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipelines.draw(draw, std::to_string(j), formats, rate));
        bind(vk::PipelineBindPoint::eGraphics, sets[j - batch.begin]);
        const auto& indices = mesh(draw).indices;
        if (indices)
          cmd.bindIndexBuffer(*arrays.buffer(indices->storage->slot).buffer, 0, vk::IndexType::eUint32);
        if (draw.instances && items(draw).length) {
          const auto packet = *draw.draws[slot].buffer;
          if (indices)
            cmd.drawIndexedIndirect(packet, 0, 1, sizeof(vk::DrawIndexedIndirectCommand));
          else
            cmd.drawIndirect(packet, 0, 1, sizeof(vk::DrawIndirectCommand));
          ++counts.indirectDraws;
        } else {
          const auto instances = draw.instances ? uint32_t(items(draw).count) : 1u;
          const auto n = corners(draw);
          if (indices)
            cmd.drawIndexed(n, instances, 0, 0, 0);
          else
            cmd.draw(n, instances, 0, 0);
          counts.triangles += size_t(n / 3) * instances;
        }
        ++counts.draws;
      }
    });
  }
};
