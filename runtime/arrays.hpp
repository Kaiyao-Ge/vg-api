#pragma once
#include "queue.hpp"
#include "schedule.hpp"
#include <iostream>

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
};

// One allocation per live object. All aliases see the same pending writes.
// A fresh device allocation denotes zero until a command actually needs it.
class ArrayStore {
  using Usage = vk::BufferUsageFlagBits;
  using Factory = std::function<Buffer(size_t, vk::BufferUsageFlags, bool)>;
  struct Allocation {
    ArrayView view;
    Buffer buffer;
    std::byte* mapped = nullptr;
    bool zero = true;
    size_t offset = 0;
    std::vector<std::byte> pending{};
  };
  struct Traffic {
    size_t calls = 0, bytes = 0;
    void add(size_t n) { ++calls; bytes += n; }
  };
  struct Counters {
    Traffic upload, download, copy;
  };

  vk::Device dev;
  GpuQueue& jobs;
  Schedule& schedule;
  Factory make;
  size_t limit;
  std::string policy;
  bool nextDevice;
  std::vector<Allocation> pool;
  Buffer scratch;
  size_t scratchBytes = 0, mapped = 0, transfers = 0, cleared = 0;
  std::array<Counters, 3> stats{};
  Counters& count(const ArrayView& view) { return stats[size_t(view.role)]; }

  ArrayView allocate(int n, size_t stride, ArrayRole role) {
    if (n <= 0 || size_t(n) > limit / stride)
      throw std::runtime_error("Array exceeds device storage buffer limit");
    // Mixed policies alternate by logical allocation, never by use or pool slot.
    const bool local = nextDevice;
    if (policy.starts_with("mixed"))
      nextDevice = !nextDevice;
    const size_t bytes = size_t(n) * stride;
    size_t pending = 0;
    for (auto& a : pool) {
      auto& view = a.view;
      if (view.storage.use_count() != 1 || view.count != n || view.stride != stride ||
          (a.mapped == nullptr) != local)
        continue;
      // Device initialization can queue behind the slot's last use. Only
      // a host memset needs exclusive access before returning the view.
      if (a.mapped) {
        auto prior = view.storage->access.lastUse;
        if (!jobs.ready(prior)) {
          if (++pending < GpuQueue::capacity)
            continue;
          jobs.wait(prior);
        }
        std::memset(a.mapped, 0, bytes);
      }
      view.role = role;
      a.zero = true;
      a.pending.clear();
      a.offset = 0;
      return view;
    }
    auto storage = make(bytes, Usage::eStorageBuffer | Usage::eIndirectBuffer |
                               Usage::eTransferSrc | Usage::eTransferDst, local);
    ArrayView view{std::make_shared<Storage>(pool.size(), "array"), n, stride, role};
    pool.push_back({view, std::move(storage)});
    if (!local) {
      auto& a = pool.back();
      a.mapped = static_cast<std::byte*>(dev.mapMemory(*a.buffer.memory, 0, VK_WHOLE_SIZE));
      std::memset(a.mapped, 0, bytes);
      ++mapped;
    }
    return view;
  }

  uint64_t transfer(Allocation& a, AccessMode mode, auto&& record) {
    auto& history = a.view.storage->access;
    auto serial = jobs.submit(history.dependency(mode), record);
    history.record(mode, serial);
    ++transfers;
    return serial;
  }

  void flush(Allocation& a) {
    if (a.mapped || (!a.zero && a.pending.empty()))
      return;
    // Write alone doesn't prove full coverage. Initialize only the gaps
    // around the first patch. Later patches leave every other byte intact.
    transfer(a, AccessMode::Write, [&](vk::CommandBuffer cmd, size_t) {
      const auto dst = *a.buffer.buffer;
      if (a.zero) {
        size_t bytes = size_t(a.view.count) * a.view.stride;
        size_t end = a.offset + a.pending.size();
        if (a.offset)
          cmd.fillBuffer(dst, 0, a.offset, 0);
        if (end < bytes)
          cmd.fillBuffer(dst, end, bytes - end, 0);
        cleared += bytes - a.pending.size();
      }
      if (!a.pending.empty()) {
        // vkCmdUpdateBuffer takes its own copy during recording.
        cmd.updateBuffer(dst, a.offset, a.pending.size(), a.pending.data());
        count(a.view).upload.add(a.pending.size());
      }
    });
    a.zero = false;
    a.pending.clear();
    a.offset = 0;
  }

  void write(const ArrayView& v, size_t at, std::span<const std::byte> src) {
    auto& a = pool.at(v.storage->slot);
    if (a.mapped) {
      jobs.wait(v.storage->access.lastUse);
      std::memcpy(a.mapped + at, src.data(), src.size());
      return;
    }
    // Keep one contiguous interval, bounded by the Vulkan update limit.
    constexpr size_t maxUpdate = 65536;
    if ((at | src.size()) % 4)
      throw std::runtime_error("Invalid array update size");
    while (src.size() > maxUpdate) {
      write(v, at, src.first(maxUpdate));
      at += maxUpdate;
      src = src.subspan(maxUpdate);
    }
    if (!a.pending.empty() && (at < a.offset || at > a.offset + a.pending.size() ||
                               at + src.size() - a.offset > maxUpdate))
      flush(a);
    if (a.pending.empty())
      a.offset = at;
    size_t start = at - a.offset;
    a.pending.resize(std::max(a.pending.size(), start + src.size()));
    std::memcpy(a.pending.data() + start, src.data(), src.size());
  }

  void read(const ArrayView& v, size_t at, std::span<std::byte> dst) {
    auto& a = pool.at(v.storage->slot);
    if (v.role != ArrayRole::Diagnostic)
      ++hostReads;
    if (a.mapped) {
      jobs.wait(v.storage->access.writer);
      std::memcpy(dst.data(), a.mapped + at, dst.size());
      return;
    }
    if (at >= a.offset && at + dst.size() <= a.offset + a.pending.size()) {
      std::memcpy(dst.data(), a.pending.data() + (at - a.offset), dst.size());
      return;
    }
    if (a.zero) {
      // No GPU producer yet. Overlay any partial host write on the initial zero.
      std::memset(dst.data(), 0, dst.size());
      auto from = std::max(at, a.offset);
      auto to = std::min(at + dst.size(), a.offset + a.pending.size());
      if (from < to)
        std::memcpy(dst.data() + (from - at), a.pending.data() + (from - a.offset), to - from);
      return;
    }
    flush(a);
    // A host observation waits for the copy, so one staging buffer suffices.
    if (scratchBytes < dst.size()) {
      auto next = make(dst.size(), Usage::eTransferDst, false);
      std::swap(scratch, next);
      scratchBytes = dst.size();
    }
    auto serial = transfer(a, AccessMode::Read, [&](vk::CommandBuffer cmd, size_t) {
      cmd.copyBuffer(*a.buffer.buffer, *scratch.buffer, vk::BufferCopy{.srcOffset = at, .size = dst.size()});
    });
    jobs.wait(serial);
    auto data = dev.mapMemory(*scratch.memory, 0, VK_WHOLE_SIZE);
    std::memcpy(dst.data(), data, dst.size());
    dev.unmapMemory(*scratch.memory);
    count(v).download.add(dst.size());
  }

  void snapshot(const ArrayView& src, const ArrayView& dst, size_t offset) {
    flush(pool.at(src.storage->slot));
    // This operation defines all bytes of its freshly allocated result.
    pool.at(dst.storage->slot).zero = false;
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {},
                    [&](uint64_t dependency, auto&&) {
      ++transfers;
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        size_t bytes = size_t(dst.count) * dst.stride;
        cmd.copyBuffer(*buffer(src.storage->slot).buffer, *buffer(dst.storage->slot).buffer,
                       vk::BufferCopy{.srcOffset = offset, .size = bytes});
        count(dst).copy.add(bytes);
      });
    });
  }

public:
  size_t hostReads = 0;

  ArrayStore(vk::Device dev, GpuQueue& jobs, Schedule& schedule, Factory make,
             size_t limit, const std::string& policy)
      : dev(dev), jobs(jobs), schedule(schedule), make(std::move(make)), limit(limit), policy(policy),
        nextDevice(policy == "device" || policy == "mixed-reverse") {
    if (policy != "mapped" && policy != "device" && policy != "mixed" && policy != "mixed-reverse")
      throw std::runtime_error("Unknown storage policy: " + policy);
  }
  ~ArrayStore() {
    for (auto& a : pool)
      if (a.mapped)
        dev.unmapMemory(*a.buffer.memory);
  }
  void bind(Frames& frames) {
    frames.allocate = [this](int n, size_t stride, ArrayRole role) { return allocate(n, stride, role); };
    frames.readBytes = [this](const auto& v, size_t offset, auto dst) { read(v, offset, dst); };
    frames.writeBytes = [this](const auto& v, size_t offset, auto src) { write(v, offset, src); };
    frames.copyValue = [this](auto src, auto dst, size_t offset) { snapshot(src, dst, offset); };
  }
  void prepare(Arrays args) {
    for (const auto& arg : args) {
      if (arg.access != AccessMode::Size)
        flush(pool.at(arg.view.storage->slot));
      if (arg.view.length)
        flush(pool.at(arg.view.length->storage->slot));
    }
  }
  const Buffer& buffer(size_t slot) const { return pool.at(slot).buffer; }
  size_t size() const { return pool.size(); }
  void controlUpload(size_t bytes) { stats[size_t(ArrayRole::Control)].upload.add(bytes); }
  void controlCopy(size_t bytes) { stats[size_t(ArrayRole::Control)].copy.add(bytes); }

  void report() const {
    std::cout << "storage=" << policy << " mapped_arrays=" << mapped
              << " device_arrays=" << pool.size() - mapped << " zero_bytes=" << cleared
              << " transfer_submits=" << transfers << " staging_bytes=" << scratchBytes;
    auto row = [&](ArrayRole role, const char* prefix) {
      const auto& t = stats[size_t(role)];
      std::cout << " " << prefix << "uploads=" << t.upload.calls
                << " " << prefix << "upload_bytes=" << t.upload.bytes
                << " " << prefix << "downloads=" << t.download.calls
                << " " << prefix << "download_bytes=" << t.download.bytes
                << " " << prefix << "copies=" << t.copy.calls
                << " " << prefix << "copy_bytes=" << t.copy.bytes;
    };
    row(ArrayRole::Data, "");
    row(ArrayRole::Control, "control_");
    row(ArrayRole::Diagnostic, "diagnostic_");
    std::cout << '\n';
  }
};
