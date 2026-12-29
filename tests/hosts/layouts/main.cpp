// Refuse a third live array instead of filling device memory. The reader must still be able to run.
#include "device.hpp"

int main(int argc, char** argv) {
  Device device({.device = argc > 1 ? argv[1] : ""});
  GpuQueue jobs(device.dev, device.queue, device.family, false);
  Schedule schedule;
  int attempts = 0;
  auto make = [&](size_t bytes, vk::BufferUsageFlags usage, bool local, size_t budget) {
    if (++attempts > 2) throw vk::OutOfDeviceMemoryError("simulated allocation failure");
    return device.buffer(bytes, usage, local, budget);
  };
  ArrayStore arrays(device.dev, jobs, schedule, make, device.limits.maxStorageBufferRange, "auto",
                    device.deviceOnlyTypes != 0);
  Frames frames{};
  arrays.bind(frames);
  auto w = frames.allocate(32, 4, ArrayRole::Data, ArrayUse::Overwrite);
  auto y = frames.allocate(8, 4, ArrayRole::Data, ArrayUse::Overwrite);
  const std::vector<ArrayBinding> args{{w, AccessMode::Read}, {y, AccessMode::Write, true}};
  if (frames.turned(w, {0, 8, 4, 8}, 8, args).copy.storage || attempts <= 2 || arrays.size() != 2) return 1;
  const int lanes = 8;
  arrays.prepare(args, &lanes);
  return arrays.size() == 2 ? 0 : 1;
}
