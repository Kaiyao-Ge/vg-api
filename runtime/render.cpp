// Execute the source-ordered plan of the compiler.
#include "launch.hpp"
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

static void report(const vg::Options& options, const Device& device, const Plan& plan, GpuQueue& jobs,
                   const ArrayStore& arrays, const Pipelines& pipelines, const ImagePool& images,
                   const Presenter& presenter, const Counts& counts, Clock::time_point began) {
  const auto& [dispatches, triangles, passes, draws, indirectDispatches, indirectDraws] = counts;
  const bool live = device.live, computeOnly = device.computeOnly;
  const auto& readback = presenter.readback;
  const auto shown = presenter.shown;
  if (options.report) {
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-began).count();
    std::cout << "program_us=" << us << " queue_submits=" << jobs.submits << " barriers=" << jobs.barriers
              << " image_allocations=" << images.allocations << " image_bytes=" << images.imageBytes
              << " readback_bytes=" << readback.bytes
              << " max_groups_y=" << device.limits.maxComputeWorkGroupCount[1]
              << " compute_pipelines=" << pipelines.computeCount;
    if (const auto [work, whole] = jobs.frameTicks(); !work.empty()) {
      auto time = [&](const std::vector<uint64_t>& ticks, size_t percent) {
        return std::llround(double(ticks[(ticks.size() - 1) * percent / 100]) * device.limits.timestampPeriod / 1000);
      };
      std::cout << " gpu_us=" << time(work, 50) << " gpu_p95_us=" << time(work, 95)
                << " frame_us=" << time(whole, 50) << " frame_p95_us=" << time(whole, 95);
    }
    std::cout << '\n';
    arrays.report();
    std::cout << "targets=" << images.targets.size() << " | allocated_bytes=" << device.allocated << " | ";
  }
  if (computeOnly) {
    if (!options.report)
      return;
    std::cout << "arrays=" << arrays.size() << " | dispatches=" << dispatches
              << " | host_waits=" << jobs.waits << " | indirect=" << indirectDispatches
              << " | host_reads=" << arrays.hostReads << '\n';
    return;
  }
  if (!live && options.onImage) {
    auto pixels = static_cast<const unsigned char*>(device.dev.mapMemory(*readback.memory, 0, VK_WHOLE_SIZE));
    try {
      options.onImage(shown.width, shown.height, {pixels, size_t(shown.width) * shown.height * 4});
    } catch (...) {
      device.dev.unmapMemory(*readback.memory);
      throw;
    }
    device.dev.unmapMemory(*readback.memory);
  }
  if (!options.report)
    return;
  std::cout << "arrays=" << arrays.size() << " | indirect_draws=" << indirectDraws
            << " | indirect=" << indirectDispatches << " | host_reads=" << arrays.hostReads << " | MSAA "
            << unsigned(images.samples) << "x | globals=" << pipelines.globalBytes << " B | meshes="
            << plan.meshes.size() << ", upload " << plan.uploaded << " B | dispatches=" << dispatches << ", draws=" << draws
            << ", passes=" << passes << (indirectDraws ? ", direct_triangles=" : ", triangles=")
            << triangles << " | output " << presenter.output << " | frames=" << presenter.frame
            << ", presented=" << (live ? presenter.frame : 0) << ", host_waits=" << jobs.waits
            << ", image_copies=" << presenter.imageCopies << ", image_copy_bytes=" << presenter.imageCopyBytes
            << ", readback=" << (live ? 0 : shown.width * shown.height * 4) << " B\n";
}

std::shared_ptr<Device> openDevice(const vg::Options& options) { return std::make_shared<Device>(options); }

void execute(Device& device, const std::filesystem::path& module, const vg::Options& options,
             const std::function<void(Frames&)>& program) {
  device.allocated = 0;
  GpuQueue jobs(device.dev, device.queue, device.family, device.profile);
  Plan plan(module);
  auto buffer = [&](size_t size, vk::BufferUsageFlags usage, bool local, size_t budget) {
    return device.buffer(size, usage, local, budget);
  };
  ArrayStore arrays(device.dev, jobs, plan.schedule, buffer, device.limits.maxStorageBufferRange, options.storage,
                    device.deviceOnlyTypes != 0);
  Pipelines pipelines(module, device, plan, options.report);
  Frames frames{.values = std::as_writable_bytes(std::span(plan.globals))};
  frames.lengthWords = sizeof(vk::DispatchIndirectCommand) / sizeof(int) + 1;
  frames.workgroupSize = int(plan.workgroupSize);
  frames.maxItems = device.mostItems(0, plan.workgroupSize);
  ImagePool images{device, jobs, plan.schedule, arrays};
  Presenter presenter{options, device, jobs, arrays, images, frames};
  Counts counts;
  arrays.bind(frames);
  images.bind(frames);
  presenter.bind();
  frames.launch = [&](size_t index, const DispatchSize& work, Arrays args, Bindings bindings,
                      std::string_view function) {
    Launch{device, jobs, plan, arrays, pipelines, frames, images, presenter, counts,
           plan.schedule.batches.at(index), work, args, bindings, function}.run();
  };
  std::ifstream blob(module / "meshes.bin", std::ios::binary);
  std::map<std::string, ArrayView> models;
  Clock::time_point began;
  try {
    for (const auto& [name, count, bytes] : plan.meshes) {
      std::vector<std::byte> vertices(bytes);
      if (!blob.read(reinterpret_cast<char*>(vertices.data()), bytes))
        throw std::runtime_error("Missing data in meshes.bin for " + name);
      models[name] = frames.allocate(count, bytes / count, ArrayRole::Data, ArrayUse::Host);
      frames.writeBytes(models[name], 0, vertices);
    }
    frames.lookup = [&](const std::string& name) { return models.at(name); };
    began = Clock::now();
    program(frames);
    presenter.finishFrame();
    if (!device.live && !device.computeOnly) {
      if (presenter.implicit.storage)
        presenter.observe(presenter.implicit);
      if (presenter.output.empty())
        throw std::runtime_error("CPU main finished without presenting an image");
    }
    jobs.wait(jobs.issued);
    frames.check();
#ifdef __APPLE__
    // MoltenVK can signal a timeline before Metal's completion handlers return temporary buffers
    // to the command pool. Drain the queue once, before releasing any session resources.
    if (jobs.submits) device.queue.waitIdle();
#endif
  } catch (...) {
    // Preserve the original exception even when the device was lost.
    (void)VULKAN_HPP_DEFAULT_DISPATCHER.vkQueueWaitIdle(device.queue);
    throw;
  }
  arrays.trim(nullptr, {});
  report(options, device, plan, jobs, arrays, pipelines, images, presenter, counts, began);
}

void vg::execute(const std::filesystem::path& module, const Options& options,
                 const std::function<void(Frames&)>& program) {
  ::execute(*openDevice(options), module, options, program);
}
