#pragma once
#include <vulkan/vulkan.hpp>
#include <array>
#include <cstdint>
#include <stdexcept>

// Compute and graphics share one timeline. Each in-flight batch has its own
// recording slot and descriptor sets until its completion value is reached.
class GpuQueue {
public:
  static constexpr uint32_t capacity = 8;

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
    return value <= completed || dev.getSemaphoreCounterValue(*timeline) >= value;
  }

  void wait(uint64_t value) {
    if (value <= completed)
      return;
    vk::SemaphoreWaitInfo info{.semaphoreCount = 1, .pSemaphores = &*timeline, .pValues = &value};
    if (dev.waitSemaphores(info, UINT64_MAX) != vk::Result::eSuccess)
      throw std::runtime_error("Compute wait timed out");
    completed = value;
    ++waits;
  }

  uint64_t submit(uint64_t dependency, auto&& record) {
    auto& cmd = slots[issued % capacity];
    if (issued >= capacity) {
      const auto reuse = issued + 1 - capacity;
      if (reuse > completed && dev.getSemaphoreCounterValue(*timeline) < reuse)
        wait(reuse);
    }
    cmd.reset();
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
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
    vk::MemoryBarrier host{
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eHostWrite};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                        vk::PipelineStageFlagBits::eHost, {}, host, {}, {});
    cmd.end();

    const uint64_t next = issued + 1;
    vk::TimelineSemaphoreSubmitInfo values{.signalSemaphoreValueCount = 1,
                                           .pSignalSemaphoreValues = &next};
    vk::SubmitInfo submit{.pNext = &values,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd,
                          .signalSemaphoreCount = 1,
                          .pSignalSemaphores = &*timeline};
    queue_.submit(submit);
    if (dependency > visible) visible = issued;
    issued = next;
    return next;
  }

  uint64_t issued = 0, waits = 0;

private:
  vk::Device dev;
  vk::Queue queue_;
  vk::UniqueSemaphore timeline;
  vk::UniqueCommandPool pool;
  std::array<vk::CommandBuffer, capacity> slots;
  uint64_t completed = 0, visible = 0;
};
