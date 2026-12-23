#pragma once
#include <vulkan/vulkan.hpp>
#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>

// One serial per logical job, one timeline signal per submitted group. A job
// keeps its own descriptor slot even when several share a command buffer.
class GpuQueue {
public:
  static constexpr uint32_t capacity = 64;

  GpuQueue(vk::Device device, vk::Queue queue, uint32_t family) : dev(device), queue_(queue) {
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

  void wait(uint64_t value, [[maybe_unused]] bool scalarRead = false) {
    if (value <= completed)
      return;
    const bool pending = value > submitted;
    if (pending)
      flush();
    // A group signals only its final job, never an intermediate serial.
    value = signal[(value - 1) % capacity];
#ifdef _WIN32
    // An immediate scalar read often completes before a sleeping thread would
    // resume. Spend at most 64 us of CPU polling, then always do the host wait.
    if (scalarRead && pending) {
      using Clock = std::chrono::steady_clock;
      const auto deadline = Clock::now() + std::chrono::microseconds(64);
      while (dev.getSemaphoreCounterValue(*timeline) < value && Clock::now() < deadline) {}
    }
#endif
    vk::SemaphoreWaitInfo info{.semaphoreCount = 1, .pSemaphores = &*timeline, .pValues = &value};
    if (dev.waitSemaphores(info, UINT64_MAX) != vk::Result::eSuccess)
      throw std::runtime_error("Compute wait timed out");
    completed = value;
    ++waits;
  }

  uint64_t submit(uint64_t dependency, auto&& record) {
    if (issued >= capacity) {
      const auto reuse = issued + 1 - capacity;
      // Retire the old slot before overwriting its completion value.
      if (reuse > completed) {
        completed = dev.getSemaphoreCounterValue(*timeline);
        if (reuse > completed) wait(reuse);
      }
    }
    auto cmd = slots[submitted % capacity];
    if (issued == submitted) {
      cmd.reset();
      cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    }
    // All submissions share this queue. A barrier covers its entire preceding
    // prefix, including transfers and indirect commands. The timeline only
    // tracks completion for the CPU and command-buffer reuse.
    if (dependency > visible) {
      vk::MemoryBarrier memory{
          .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
          .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
      cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                          vk::PipelineStageFlagBits::eAllCommands, {}, memory, {}, {});
    }
    record(cmd, issued % capacity);
    if (dependency > visible) visible = issued;
    ++issued;
    // Leave half the ring available for recording while the GPU runs.
    if (issued - submitted == capacity / 2)
      flush();
    return issued;
  }

  void flush() {
    if (issued == submitted) return;
    auto cmd = slots[submitted % capacity];
    vk::MemoryBarrier host{
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eHostWrite};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                        vk::PipelineStageFlagBits::eHost, {}, host, {}, {});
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

  uint64_t issued = 0, waits = 0, submits = 0;

private:
  vk::Device dev;
  vk::Queue queue_;
  vk::UniqueSemaphore timeline;
  vk::UniqueCommandPool pool;
  std::array<vk::CommandBuffer, capacity> slots;
  std::array<uint64_t, capacity> signal{};
  uint64_t completed = 0, visible = 0, submitted = 0;
};
