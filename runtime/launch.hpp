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
  std::vector<Target*> colors{};
  std::vector<vk::Format> formats{};
  Target* depth = nullptr;
  vk::Extent2D extent{};
  Samples rate = Samples::e1;
  // The job that is being recorded.
  vk::CommandBuffer cmd{};
  size_t slot = 0;

  const Ref& resolved(const std::string& name) const { return schedule.resolve(bindings, name); }
  const ArrayView& mesh(const Loop& op) const {
    return std::ranges::find(bindings, op.source + ".vertices", &Binding::name)->mesh;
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
    if (loop.kind == "kernel" && (shape.at[0] > most.at[0] || shape.at[1] > most.at[1]))
      frames.fail("VG E0202  Too many iterations for one dispatch (" + std::string(across ? "shape " : "count ") +
                  shape.show() + ", limit " + most.show() + ")", nullptr);
    for (const auto& arg : args)
      if (arg.view.image() && arg.access != AccessMode::Read &&
          targets.at(arg.view.storage->slot).resolved.format == colorFormat)
        frames.fail("VG E0102  A loop cannot write " + arg.view.storage->name + ", which is stored as srgb8", nullptr);
    // Only the legacy implicit targets carry initialization on the first write.
    for (const auto& [name, mode] : batch.effects) {
      if (mode != AccessMode::Write)
        continue;
      auto& ref = schedule.globals[name];
      const bool color = name == batch.output;
      if (!ref)
        ref = images.acquire(name, color                  ? Surface::Color
                                   : batch.output.empty() ? Surface::Shadow
                                                          : Surface::Depth);
      frames.reset(ref, {color ? 0.f : 1.f});
    }
    findTargets();
    arrays.prepare(args, count);
    for (const auto& binding : bindings)
      if (binding.mesh.storage)
        arrays.prepare(binding.mesh);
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
      const auto& pixels = targets.at(schedule.resolve(bindings, name)->slot);
      if (pixels.kind <= Surface::Shadow)
        frames.fail("VG E0102  smooth expects images created with lengths, not " + name, nullptr);
      scratch.push_back(images.acquire("samples", Surface::Samples, pixels.resolved.extent, pixels.resolved.format));
    };
    if (loop.smooth) {
      std::ranges::for_each(loop.colors, multisampled);
      if (!loop.depth.empty()) multisampled(loop.depth);
    }
    auto attach = [&](const std::string& name) {
      auto& t = targets.at(schedule.resolve(bindings, name)->slot);
      const auto size = t.resolved.extent;
      const auto count = t.kind <= Surface::Depth ? images.samples : Samples::e1;
      if (!extent.width) {
        extent = size;
        rate = loop.smooth ? Samples::e4 : count;
      }
      if (size != extent)
        frames.fail("VG E0202  Targets have different sizes (" + std::to_string(extent.height) + " x " +
                    std::to_string(extent.width) + " vs " + std::to_string(size.height) + " x " +
                    std::to_string(size.width) + ")", nullptr);
      if (count != rate && !loop.smooth)
        frames.fail("VG E0102  Cannot draw into " + t.ref->name + " together with a target of the other kind",
                    nullptr);
      return &t;
    };
    for (const auto& name : loop.colors) {
      auto& t = *colors.emplace_back(attach(name));
      formats.push_back(t.resolved.format);
      if (loop.kind != "color" && !(device.gpu.getFormatProperties(formats.back()).optimalTilingFeatures &
                                    vk::FormatFeatureFlagBits::eColorAttachmentBlend))
        frames.fail("VG E0102  This device cannot blend into the format of " + t.ref->name, nullptr);
    }
    if (colors.size() > limits.maxColorAttachments)
      frames.fail("VG E0102  This device draws into " + std::to_string(limits.maxColorAttachments) +
                  " images at once, not " + std::to_string(colors.size()), nullptr);
    if (!loop.depth.empty()) {
      const auto& ref = schedule.resolve(bindings, loop.depth);
      const auto kind = targets.at(ref->slot).kind;
      if (kind != Surface::Depth32 && kind != (colors.empty() ? Surface::Shadow : Surface::Depth))
        throw std::runtime_error("Wrong depth extent for " + ref->name +
                                 (colors.empty() ? ": expected shadowSize" : ": expected size"));
      depth = attach(loop.depth);
    }
  }

  void checkFeedback(const Ref& ref) const {
    const bool written = std::ranges::any_of(colors, [&](auto* t) { return t->ref == ref; });
    if (written || (depth && depth->ref == ref && !loop.tested))
      throw std::runtime_error(std::string(function) + ": image feedback on " + ref->name);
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
      auto& t = targets.at(arg.view.storage->slot);
      if (arg.writesEach && arg.access == AccessMode::Write && count && *count == arg.view.count)
        t.define();  // Every pixel gets a new value.
      auto& img = images.readable(cmd, t);
      if (arg.access == AccessMode::Read) {
        images.read(cmd, img);
        continue;
      }
      img.filtered = false;
      images.use(cmd, img, Layout::eGeneral, images.shaders, Access::eShaderRead | Access::eShaderWrite);
    }
    if (loop.colors.empty() && loop.depth.empty())
      dispatch();
    else
      draw();
  }

  void fetch(const Loop& op) {
    for (const auto& name : op.reads)
      images.read(cmd, images.readable(cmd, targets.at(resolved(name)->slot)));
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
    auto bindImage = [&](const Ref& ref, bool read, bool cube = false) {
      auto& img = targets.at(ref->slot).resolved;
      auto& faces = img.cubes[img.filtered];
      if (cube && !faces) {
        auto range = img.range;
        if (!img.filtered) range.levelCount = 1;
        faces = device.dev.createImageViewUnique({.image = *img.image,
                                                 .viewType = vk::ImageViewType::eCube,
                                                 .format = img.format,
                                                 .subresourceRange = range});
      }
      vk::DescriptorImageInfo info{{}, cube ? *faces : img.filtered ? *img.view : *img.first,
                                   read ? sampledLayout(img) : Layout::eGeneral};
      vk::WriteDescriptorSet write{.dstSet = set,
                                   .dstBinding = read ? fetched++ : stored++,
                                   .descriptorCount = 1,
                                   .descriptorType = read ? Type::eSampledImage : Type::eStorageImage,
                                   .pImageInfo = &info};
      device.dev.updateDescriptorSets(write, {});
    };
    for (const auto& arg : args) {
      if (arg.view.image())
        bindImage(arg.view.storage, arg.access == AccessMode::Read);
      else
        pipelines.bindStorage(set, index++, arrays.buffer(arg.view.storage->slot), arg.view.count * arg.view.stride);
    }
    for (const auto& name : loop.reads)
      bindImage(resolved(name), true);
    for (auto i : loop.cubes)
      bindImage(args.begin()[i].view.storage, true, true);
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

  static vk::RenderingAttachmentInfo attachment(Target& t, const Image& img) {
    vk::RenderingAttachmentInfo result{.imageView = *img.first,
                                       .imageLayout = img.layout,
                                       .loadOp = t.initial ? vk::AttachmentLoadOp::eClear
                                                           : vk::AttachmentLoadOp::eLoad,
                                       .storeOp = vk::AttachmentStoreOp::eStore};
    if (t.initial) {
      if (img.format != depthFormat)
        result.clearValue.color = vk::ClearColorValue{*t.initial};
      else
        result.clearValue.depthStencil = vk::ClearDepthStencilValue{(*t.initial)[0], 0};
      t.initial.reset();
    }
    t.readable = true;
    return result;
  }

  void write(Image& img) {
    img.filtered = false;
    // Resolving a depth image is a color output for synchronization.
    const auto output = Stage::eColorAttachmentOutput;
    const auto color = Access::eColorAttachmentRead | Access::eColorAttachmentWrite;
    if (img.format != depthFormat)
      images.use(cmd, img, Layout::eColorAttachmentOptimal, output, color);
    else
      images.use(cmd, img, Layout::eDepthStencilAttachmentOptimal, loop.smooth ? images.tests | output : images.tests,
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
  void loadSamples(const std::vector<Target*>& all, const std::array<vk::DescriptorSet, 2>& sets) {
    std::vector<vk::RenderingAttachmentInfo> outputs;
    vk::RenderingAttachmentInfo zOut{};
    for (size_t i = 0; i < all.size(); ++i) {
      images.read(cmd, images.readable(cmd, *all[i]));
      write(sample(i));
      outputs.push_back({.imageView = *sample(i).view,
                         .imageLayout = sample(i).layout,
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
    if (!presenter.active)
      throw std::runtime_error("Call raster functions inside nextFrame()");
    ++counts.passes;
    for (size_t i = batch.begin; i < batch.end; ++i) {
      auto& draw = loops[i];
      if (draw.instances && items(draw).length)
        writePacket(draw);
      for (const auto& name : draw.reads) {
        const auto& ref = resolved(name);
        checkFeedback(ref);
      }
      fetch(draw);
    }
    for (const auto& arg : args)
      checkFeedback(arg.view.storage);
    std::vector<std::array<vk::DescriptorSet, 2>> sets;
    for (auto j = batch.begin; j < batch.end; ++j)
      sets.push_back(bindingsFor(loops[j]));
    std::vector<Target*> all = colors;
    if (depth)
      all.push_back(depth);
    if (loop.smooth && (loop.tested || !std::ranges::all_of(all, [](auto* t) { return t->initial.has_value(); })))
      loadSamples(all, sets[0]);
    std::vector<vk::RenderingAttachmentInfo> outputs;
    vk::RenderingAttachmentInfo zOut{};
    for (size_t i = 0; i < all.size(); ++i) {
      auto& t = *all[i];
      const bool color = t.resolved.format != depthFormat;
      if (t.kind == Surface::Depth32 && loop.tested && !loop.smooth) {
        images.read(cmd, images.readable(cmd, t));
        zOut = attachment(t, t.resolved);
        zOut.storeOp = vk::AttachmentStoreOp::eNone;
        continue;
      }
      auto* samples = loop.smooth ? &sample(i) : t.samples.image ? &t.samples : nullptr;
      auto& img = samples ? *samples : t.resolved;
      write(img);
      auto result = attachment(t, img);
      if (samples && (color || !loop.tested)) {
        write(t.resolved);
        result.resolveMode = color ? vk::ResolveModeFlagBits::eAverage : vk::ResolveModeFlagBits::eSampleZero;
        result.resolveImageView = *t.resolved.first;
        result.resolveImageLayout = t.resolved.layout;
      }
      if (loop.smooth)
        result.storeOp = vk::AttachmentStoreOp::eDontCare;
      if (color)
        outputs.push_back(result);
      else
        zOut = result;
    }
    if (!colors.empty() && !presenter.presented && (function.empty() || schedule.globals.contains(batch.output)))
      presenter.implicit = resolved(batch.output);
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
