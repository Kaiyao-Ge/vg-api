#pragma once
#include "queue.hpp"
#include "schedule.hpp"
#include <iostream>

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  size_t capacity = 0, bytes = 0;  // Addressable bytes and actual memory requirement.
};

// One allocation per live object. All aliases see the same pending writes.
// A fresh device allocation denotes zero until a command actually needs it.
class ArrayStore {
  // Bound mapped temporaries independently of command-buffer batching.
  static constexpr size_t pendingLimit = 8;
  using Usage = vk::BufferUsageFlagBits;
  using Factory = std::function<Buffer(size_t, vk::BufferUsageFlags, bool)>;
  struct Allocation {
    ArrayView view;
    Buffer buffer;
    std::byte* mapped = nullptr;
    bool zero = true;
    size_t offset = 0;
    std::vector<std::byte> pending{};
    uint64_t lengthWriter = 0;
    int length = 0;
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
  bool hasDeviceOnly;
  bool nextDevice;
  std::vector<Allocation> pool;
  Buffer scratch;
  size_t scratchBytes = 0, mapped = 0, transfers = 0, cleared = 0;
  std::array<Counters, 3> stats{};
  Counters& count(const ArrayView& view) { return stats[size_t(view.role)]; }

  size_t allocations = 0, releases = 0, reuses = 0, bytesHeld = 0, peak = 0;

  void release(Allocation& a) {
    if (a.mapped) {
      dev.unmapMemory(*a.buffer.memory);
      --mapped;
    }
    bytesHeld -= a.buffer.bytes;
    ++releases;
    // Keep all other slot numbers stable. Destroy the buffer before its memory.
    Allocation retired{};
    std::swap(retired, a);
  }

  ArrayView allocate(int n, size_t stride, ArrayRole role, ArrayUse use) {
    if (n <= 0 || size_t(n) > limit / stride)
      throw std::runtime_error("VG E0202  Array exceeds device storage buffer limit");
    // Mixed policies alternate by logical allocation, never by use or pool slot.
    // Dense CPU traversals favor mapping. Keep large GPU workspaces local even
    // when the CPU occasionally patches an element. Forced policies override this.
    const bool overwrite = use == ArrayUse::Overwrite;
    // On mapped-only devices, reserve a reusable mapped slot before trim().
    const bool local = policy == "auto" ? hasDeviceOnly && role != ArrayRole::Diagnostic &&
        (overwrite || use == ArrayUse::Gpu || (use == ArrayUse::Shared && size_t(n) * stride >= 65536)) : nextDevice;
    if (policy.starts_with("mixed"))
      nextDevice = !nextDevice;
    const size_t bytes = size_t(n) * stride;
    Allocation *best = nullptr, *grow = nullptr;
    size_t pending = 0;
    for (auto& a : pool) {
      if (a.view.storage.use_count() != 1 || (a.mapped == nullptr) != local)
        continue;
      auto prior = a.view.storage->access.lastUse;
      if (a.buffer.capacity < bytes) {
        if (jobs.ready(a.view.storage->access.bound) && (!grow || grow->buffer.capacity < a.buffer.capacity))
          grow = &a;
        continue;
      }
      // Device initialization queues behind prior users. CPU memset needs exclusivity.
      if (a.mapped && !overwrite && !jobs.ready(prior)) {
        if (++pending < pendingLimit)
          continue;
        jobs.wait(prior);
      }
      if (!best || a.buffer.capacity < best->buffer.capacity)
        best = &a;
    }
    // Reserve the next destination before enforcing the idle budget. Even
    // buffers larger than the cache can alternate for consecutive dispatches.
    trim(best ? best : grow);
    if (best) {
      ++reuses;
    } else {
      size_t capacity = bytes, waiting = 0;
      for (const auto& a : pool)
        if (&a != grow && a.view.storage.use_count() == 1)
          waiting += a.buffer.bytes;
      if (waiting > waitingBytes) {
        jobs.wait(jobs.issued);
        trim(grow);
      }
      if (grow) {
        capacity = std::max(bytes, std::min(limit, 2 * grow->buffer.capacity));
        release(*grow);
      }
      auto storage = make(capacity, Usage::eStorageBuffer | Usage::eIndirectBuffer | Usage::eIndexBuffer |
                                    Usage::eTransferSrc | Usage::eTransferDst, local);
      if (!storage.buffer) {
        if (policy == "auto" && local)
          return allocate(n, stride, role, ArrayUse::Host);
        throw std::runtime_error("No compatible non-host-visible device memory for VG arrays");
      }
      size_t slot = 0;
      while (slot < pool.size() && pool[slot].view.storage)
        ++slot;
      if (slot == pool.size())
        pool.emplace_back();
      best = &pool[slot];
      best->view.storage = std::make_shared<Storage>(slot, "array");
      best->buffer = std::move(storage);
      if (!local) {
        best->mapped = static_cast<std::byte*>(dev.mapMemory(*best->buffer.memory, 0, VK_WHOLE_SIZE));
        ++mapped;
      }
      ++allocations;
      bytesHeld += best->buffer.bytes;
      peak = std::max(peak, bytesHeld);
    }
    auto& a = *best;
    if (a.mapped && !overwrite)
      std::memset(a.mapped, 0, bytes);
    a.view = {a.view.storage, n, stride, role};
    a.lengthWriter = 0;
    replace(a);
    a.zero = !overwrite;
    return a.view;
  }

  uint64_t transfer(Allocation& a, AccessMode mode, auto&& record) {
    auto& history = a.view.storage->access;
    auto serial = jobs.submit(history.dependency(mode), record);
    history.record(mode, serial);
    ++transfers;
    return serial;
  }

  // Every byte gets a new value. Drop the zeros and host writes that wait for the first use.
  static void replace(Allocation& a) {
    a.zero = false;
    a.pending.clear();
    a.offset = 0;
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
    replace(a);
  }

  void write(const ArrayView& v, size_t at, std::span<const std::byte> src) {
    auto& a = pool.at(v.storage->slot);
    a.lengthWriter = 0;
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
      hostReads += std::max(size_t(1), dst.size() / v.stride);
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
    // All aliases of a variable-length array share this dispatch packet.
    // A GPU rewrite advances its writer even if the new length happens to match.
    const bool length = v.role == ArrayRole::Control && at == 3 * sizeof(int) && dst.size() == sizeof(int);
    if (length && a.lengthWriter && a.lengthWriter == v.storage->access.writer) {
      std::memcpy(dst.data(), &a.length, sizeof(int));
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
    if (length) {
      std::memcpy(&a.length, dst.data(), sizeof(int));
      a.lengthWriter = v.storage->access.writer;
    }
    count(v).download.add(dst.size());
  }

  void snapshot(const ArrayView& src, const ArrayView& dst, size_t offset) {
    flush(pool.at(src.storage->slot));
    replace(pool.at(dst.storage->slot));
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
             size_t limit, const std::string& policy, bool hasDeviceOnly)
      : dev(dev), jobs(jobs), schedule(schedule), make(std::move(make)), limit(limit), policy(policy),
        hasDeviceOnly(hasDeviceOnly), nextDevice(policy == "device" || policy == "mixed-reverse") {
    if (policy != "mapped" && policy != "device" && policy != "mixed" && policy != "mixed-reverse" &&
        policy != "auto")
      throw std::runtime_error("Unknown storage policy: " + policy);
  }
  ~ArrayStore() {
    for (auto& a : pool)
      if (a.mapped)
        dev.unmapMemory(*a.buffer.memory);
  }
  void bind(Frames& frames) {
    frames.allocate = [this](int n, size_t stride, ArrayRole role, ArrayUse use) {
      return allocate(n, stride, role, use);
    };
    frames.readBytes = [this](const auto& v, size_t offset, auto dst) { read(v, offset, dst); };
    frames.writeBytes = [this](const auto& v, size_t offset, auto src) { write(v, offset, src); };
    frames.copyValue = [this](auto src, auto dst, size_t offset) { snapshot(src, dst, offset); };
  }
  void prepare(Arrays args, const int* count) {
    for (const auto& arg : args) {
      const auto& v = arg.view;
      if (v.image())
        continue;
      if (arg.access != AccessMode::Size) {
        auto& a = pool.at(v.storage->slot);
        // A write through one parameter may read its old input through another.
        if (arg.writesEach && arg.access == AccessMode::Write && count && *count == v.count &&
            !v.length && !a.mapped && std::none_of(args.begin(), args.end(), [&](const auto& other) {
              return &arg != &other && other.view.storage == v.storage && other.access != AccessMode::Size;
            })) {
          // Discard only the contents. The queue still waits for earlier readers.
          replace(a);
        } else {
          flush(a);
        }
      }
      if (arg.view.length)
        flush(pool.at(arg.view.length->storage->slot));
    }
  }
  void prepare(const ArrayView& mesh) {
    flush(pool.at(mesh.storage->slot));
    if (mesh.indices)
      flush(pool.at(mesh.indices->storage->slot));
  }
  const Buffer& buffer(size_t slot) const { return pool.at(slot).buffer; }
  size_t size() const { return allocations - releases; }

  // Only completed, unreferenced storage counts against the idle cache.
  void trim(const Allocation* reserved = nullptr) {
    IdleBudget budget;
    for (auto& a : pool) {
      const auto& ref = a.view.storage;
      if (&a == reserved || ref.use_count() != 1 || !jobs.ready(ref->access.bound))
        continue;
      if (!budget.keep(a.buffer.bytes)) release(a);
    }
  }
  void controlUpload(size_t bytes) { stats[size_t(ArrayRole::Control)].upload.add(bytes); }
  void imageCopy(size_t bytes) { stats[size_t(ArrayRole::Data)].copy.add(bytes); }
  void controlCopy(size_t bytes) { stats[size_t(ArrayRole::Control)].copy.add(bytes); }

  void report() const {
    std::cout << "storage=" << policy << " mapped_arrays=" << mapped
              << " device_arrays=" << size() - mapped
              << " pool_bytes=" << bytesHeld << " peak_pool_bytes=" << peak
              << " array_allocations=" << allocations << " array_reuses=" << reuses
              << " array_releases=" << releases << " zero_bytes=" << cleared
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
