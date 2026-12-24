// Execute the source-ordered plan produced by demo.py.
#include "launch.hpp"

static void report(const vg::Options& options, const Device& device, const Plan& plan, GpuQueue& jobs,
                   const ArrayStore& arrays, const Pipelines& pipelines, const ImagePool& images,
                   const Presenter& presenter, const Counts& counts, Clock::time_point began) {
  const auto& [dispatches, triangles, passes, draws, indirectDispatches, indirectDraws] = counts;
  const bool live = device.live, computeOnly = device.computeOnly;
  const auto dev = device.dev;
  const auto& limits = device.limits;
  const auto allocated = device.allocated, imageBytes = images.imageBytes;
  const auto& targets = images.targets;
  const auto& meshes = plan.meshes;
  const auto& readback = presenter.readback;
  const auto& output = presenter.output;
  const auto shown = presenter.shown;
  const auto samples = images.samples;
  const auto globalBytes = pipelines.globalBytes;
  const size_t uploaded = plan.uploaded, frame = presenter.frame;
  const size_t imageCopies = presenter.imageCopies, imageCopyBytes = presenter.imageCopyBytes;
  if (options.report) {
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-began).count();
    std::cout << "program_us=" << us << " queue_submits=" << jobs.submits
              << " image_bytes=" << imageBytes << " readback_bytes=" << readback.bytes;
    if (const auto ticks = jobs.frameTicks(); !ticks.empty()) {
      auto time = [&](size_t percent) {
        return std::llround(double(ticks[(ticks.size() - 1) * percent / 100]) * limits.timestampPeriod / 1000);
      };
      std::cout << " gpu_us=" << time(50) << " gpu_p95_us=" << time(95);
    }
    std::cout << '\n';
    arrays.report();
    std::cout << "targets=" << targets.size() << " | allocated_bytes=" << allocated << " | ";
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
    auto pixels = static_cast<const unsigned char*>(dev.mapMemory(*readback.memory, 0, VK_WHOLE_SIZE));
    try {
      options.onImage(shown.width, shown.height, {pixels, size_t(shown.width) * shown.height * 4});
    } catch (...) {
      dev.unmapMemory(*readback.memory);
      throw;
    }
    dev.unmapMemory(*readback.memory);
  }
  if (!options.report)
    return;
  std::cout << "arrays=" << arrays.size() << " | indirect_draws=" << indirectDraws
            << " | indirect=" << indirectDispatches << " | host_reads=" << arrays.hostReads << " | MSAA "
            << unsigned(samples) << "x | globals=" << globalBytes << " B | meshes=" << meshes.size()
            << ", upload " << uploaded << " B | dispatches=" << dispatches << ", draws=" << draws
            << ", passes=" << passes << (indirectDraws ? ", direct_triangles=" : ", triangles=")
            << triangles << " | output " << output << " | frames=" << frame
            << ", presented=" << (live ? frame : 0) << ", host_waits=" << jobs.waits
            << ", image_copies=" << imageCopies << ", image_copy_bytes=" << imageCopyBytes
            << ", readback=" << (live ? 0 : shown.width * shown.height * 4) << " B\n";
}

void vg::execute(const std::filesystem::path& module, const Options& options,
                 const std::function<void(Frames&)>& program) {
  Device device(options);
  GpuQueue jobs(device.dev, device.queue, device.family, device.profile);
  Plan plan(module);
  auto buffer = [&](size_t size, vk::BufferUsageFlags usage, bool local) { return device.buffer(size, usage, local); };
  ArrayStore arrays(device.dev, jobs, plan.schedule, buffer, device.limits.maxStorageBufferRange, options.storage,
                    device.deviceOnlyTypes != 0);
  Pipelines pipelines(module, device, plan, options.report);
  Frames frames{.values = std::as_writable_bytes(std::span(plan.globals)),
                .batchCount = plan.schedule.batches.size()};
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
  for (const auto& [name, count, bytes] : plan.meshes) {
    std::vector<std::byte> vertices(bytes);
    if (!blob.read(reinterpret_cast<char*>(vertices.data()), bytes))
      throw std::runtime_error("Missing data in meshes.bin for " + name);
    models[name] = frames.allocate(count, bytes / count, ArrayRole::Data, ArrayUse::Host);
    frames.writeBytes(models[name], 0, vertices);
  }
  frames.lookup = [&](const std::string& name) { return models.at(name); };

  auto began = Clock::now();
  try {
    program(frames);
    presenter.finishFrame();
    if (!device.live && !device.computeOnly) {
      if (!presenter.presented && presenter.implicit)
        presenter.observe(presenter.implicit);
      if (presenter.output.empty())
        throw std::runtime_error("CPU main finished without presenting an image");
    }
    jobs.wait(jobs.issued);
    frames.check();
  } catch (...) {
    device.queue.waitIdle();
    throw;
  }
  arrays.trim();
  report(options, device, plan, jobs, arrays, pipelines, images, presenter, counts, began);
}
