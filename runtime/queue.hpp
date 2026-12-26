#pragma once
// Record jobs into command buffers, submit them and wait for them. Callers say which job a new one depends on.
#include <vulkan/vulkan.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

// One serial per logical job, one timeline signal per submitted group. A job
// keeps its own descriptor slot even when several share a command buffer.
class GpuQueue {
public:
  static constexpr uint32_t capacity = 64;

  GpuQueue(vk::Device device, vk::Queue queue, uint32_t family, bool profile) : dev(device), queue_(queue) {
    if (profile)
      stamps = dev.createQueryPoolUnique({.queryType = vk::QueryType::eTimestamp, .queryCount = 2 * capacity});
    vk::SemaphoreTypeCreateInfo type{.semaphoreType = vk::SemaphoreType::eTimeline};
    timeline = dev.createSemaphoreUnique({.pNext = &type});
    pool = dev.createCommandPoolUnique(
        {.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer, .queueFamilyIndex = family});
    auto commands =
        dev.allocateCommandBuffers({.commandPool = *pool, .commandBufferCount = capacity});
    for (size_t i = 0; i < capacity; ++i)
      slots[i] = commands[i];
  }

  bool ready(uint64_t value) const {
    return value <= completed || (value <= submitted && dev.getSemaphoreCounterValue(*timeline) >= value);
  }

  void wait(uint64_t value) {
    if (value <= completed)
      return;
    if (value > submitted)
      flush();
    // A group signals only its final job, never an intermediate serial.
    // The entry still belongs to this serial, because submit() retires a job before it reuses its slot.
    value = signal[(value - 1) % capacity];
    vk::SemaphoreWaitInfo info{.semaphoreCount = 1, .pSemaphores = &*timeline, .pValues = &value};
    if (dev.waitSemaphores(info, UINT64_MAX) != vk::Result::eSuccess)
      throw std::runtime_error("Compute wait timed out");
    completed = value;
    ++waits;
  }

  // While record runs, its job has the serial issued + 1. It must not submit, flush or wait.
  uint64_t submit(uint64_t dependency, auto&& record) {
    if (issued >= capacity) {
      const auto reuse = issued + 1 - capacity;
      // Retire the old slot before overwriting its completion value.
      if (reuse > completed) {
        completed = dev.getSemaphoreCounterValue(*timeline);
        if (reuse > completed) wait(reuse);
      }
    }
    const auto group = uint32_t(submitted % capacity);
    auto cmd = slots[group];
    if (issued == submitted) {
      cmd.reset();
      cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
      if (stamps) {
        collect(group);
        cmd.resetQueryPool(*stamps, 2 * group, 2);
        cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *stamps, 2 * group);
        timed[group] = frames;
      }
    }
    order(cmd, dependency);
    record(cmd, issued % capacity);
    ++issued;
    // Leave half the ring available for recording while the GPU runs.
    if (issued - submitted == capacity / 2)
      flush();
    return issued;
  }

  // Let the next commands see everything up to this job. All submissions share this queue. A barrier covers
  // its entire preceding prefix, including transfers and indirect commands. The timeline only tracks
  // completion for the CPU and command-buffer reuse.
  // A job can also depend on its own earlier commands with issued + 1, which is never visible yet.
  void order(vk::CommandBuffer cmd, uint64_t dependency) {
    if (dependency <= visible) return;
    vk::MemoryBarrier memory{
        .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
        .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                        vk::PipelineStageFlagBits::eAllCommands, {}, memory, {}, {});
    visible = issued;
    ++barriers;
  }

  void flush() {
    if (issued == submitted) return;
    auto cmd = slots[submitted % capacity];
    vk::MemoryBarrier host{
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eHostWrite};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                        vk::PipelineStageFlagBits::eHost, {}, host, {}, {});
    if (stamps)
      cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *stamps, 2 * uint32_t(submitted % capacity) + 1);
    cmd.end();

    vk::TimelineSemaphoreSubmitInfo values{.signalSemaphoreValueCount = 1,
                                           .pSignalSemaphoreValues = &issued};
    vk::SubmitInfo submit{.pNext = &values,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd,
                          .signalSemaphoreCount = 1,
                          .pSignalSemaphores = &*timeline};
    queue_.submit(submit);
    for (auto i = submitted; i < issued; ++i)
      signal[i % capacity] = issued;
    submitted = issued;
    ++submits;
  }

  // While profiling, no command buffer spans two frames.
  void nextFrame() {
    if (!stamps) return;
    flush();
    ++frames;
  }

  // Ticks per frame, sorted, without the first quarter of the frames: first the work of the GPU, where
  // command buffers may overlap, then the time since the end of the previous frame, idle time included.
  std::array<std::vector<uint64_t>, 2> frameTicks() {
    if (!stamps) return {};
    wait(issued);
    for (uint32_t i = 0; i < capacity; ++i) collect(i);
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
    std::vector<uint64_t> work(frames + 1), whole(frames + 1);
    uint64_t last = spans.empty() ? 0 : spans[0].begin;
    for (const auto& s : spans) {
      if (s.end <= last) continue;
      work[s.frame] += s.end - std::max(s.begin, last);
      whole[s.frame] += s.end - last;
      last = s.end;
    }
    for (auto* ticks : {&work, &whole}) {
      if (frames) ticks->erase(ticks->begin());  // Work before the first frame.
      ticks->erase(ticks->begin(), ticks->begin() + ptrdiff_t(ticks->size() / 4));
      std::sort(ticks->begin(), ticks->end());
    }
    return {work, whole};
  }

  uint64_t issued = 0, waits = 0, submits = 0, barriers = 0;

private:
  struct Span {
    uint64_t begin, end;
    size_t frame;
  };
  // The previous use of this command buffer is complete.
  void collect(uint32_t group) {
    if (timed[group] == SIZE_MAX) return;
    Span span{0, 0, timed[group]};
    using Flag = vk::QueryResultFlagBits;
    if (dev.getQueryPoolResults(*stamps, 2 * group, 2, 2 * sizeof(uint64_t), &span, sizeof(uint64_t),
                                Flag::e64 | Flag::eWait) != vk::Result::eSuccess)
      throw std::runtime_error("Cannot read GPU time stamps");
    spans.push_back(span);
    timed[group] = SIZE_MAX;
  }
  vk::UniqueQueryPool stamps;
  std::array<size_t, capacity> timed = [] {
    std::array<size_t, capacity> none;
    none.fill(SIZE_MAX);
    return none;
  }();
  std::vector<Span> spans;
  size_t frames = 0;

  vk::Device dev;
  vk::Queue queue_;
  vk::UniqueSemaphore timeline;
  vk::UniqueCommandPool pool;
  std::array<vk::CommandBuffer, capacity> slots;
  std::array<uint64_t, capacity> signal{};
  uint64_t completed = 0, visible = 0, submitted = 0;
};
