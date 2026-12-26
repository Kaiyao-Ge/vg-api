#pragma once
// Array storage of the Vulkan target: reuse, transfers, and the bytes that the CPU knows. Frames decides when an
// array needs new storage. images.hpp stores the images.
#include "queue.hpp"
#include "schedule.hpp"
#include <iostream>

// The buffer has to go before its memory. Destruction does that, but move assignment frees the memory first.
// Replace a buffer that is in place with std::swap.
struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  size_t capacity = 0, bytes = 0;  // Addressable bytes and actual memory requirement.
};

// One allocation per live object. All aliases see the same pending writes.
// A fresh device allocation denotes zero until a command actually needs it.
// The CPU remembers one run of bytes per device array, so a loop over elements needs few transfers.
class ArrayStore {
  // Bound mapped temporaries independently of command-buffer batching.
  static constexpr size_t pendingLimit = 8;
  static constexpr size_t block = 65536;  // Vulkan updates at most this much with one command.
  static constexpr size_t submit = 8 * block, command = block / 4;  // The bytes that take as long as one of these.
  static constexpr size_t mostWhole = size_t(64) << 20;  // The CPU knows larger arrays in short runs only.
  using Usage = vk::BufferUsageFlagBits;
  using Factory = std::function<Buffer(size_t, vk::BufferUsageFlags, bool)>;
  struct Allocation {
    ArrayView view;
    Buffer buffer;
    std::byte* mapped = nullptr;
    bool zero = true;
    std::vector<std::byte> known{};  // The bytes from offset on, as this writer left them.
    size_t offset = 0;
    uint64_t writer = 0;
    size_t from = 0, to = 0;  // The part of them that the device lacks.
    size_t misses = 0;  // Reads outside since the GPU last wrote the array.
    size_t jumps = 0;  // Writes that did not follow the one before, since the GPU last used the array.
    bool dirty() const { return from < to; }
    bool knows(size_t begin, size_t end) const { return begin >= offset && end <= offset + known.size(); }
    size_t bytes() const { return size_t(view.count) * view.stride; }
    // After so many single transfers the whole array would have cost less. A write needs it down and up again.
    bool readWhole() const { return bytes() <= mostWhole && misses * submit >= bytes(); }
    bool writeWhole() const { return bytes() <= mostWhole && jumps * command >= 2 * (submit + bytes()); }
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
    if (n < 0 || size_t(n) > limit / stride)
      throw std::runtime_error("VG E0202  Array exceeds device storage buffer limit");
    // Mixed policies alternate by logical allocation, never by use or pool slot.
    // Large arrays that both use stay local, because CPU loops see them in long runs. Forced policies override this.
    const bool overwrite = use == ArrayUse::Overwrite;
    // On mapped-only devices, reserve a reusable mapped slot before trim().
    const bool local = policy == "auto" ? hasDeviceOnly && role != ArrayRole::Diagnostic &&
        (overwrite || use == ArrayUse::Gpu || (use == ArrayUse::Shared && size_t(n) * stride >= 65536)) : nextDevice;
    if (policy.starts_with("mixed"))
      nextDevice = !nextDevice;
    const size_t bytes = std::max(n, 1) * stride;  // Also for no elements.
    Allocation *best = nullptr, *grow = nullptr;
    size_t pending = 0;
    for (auto& a : pool) {
      if (a.view.storage.use_count() != 1 || (a.mapped == nullptr) != local)
        continue;
      auto prior = a.view.storage->access.lastUse;
      if (a.buffer.capacity < bytes) {
        // Growing frees the buffer, so even jobs that only bind it have to be complete.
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
    a.from = a.to = a.jumps = 0;
    forget(a);
  }
  static void forget(Allocation& a) {
    a.known.clear();
    a.misses = 0;
    a.writer = a.view.storage->access.writer;
  }

  void flush(Allocation& a) {
    if (a.mapped || (!a.zero && !a.dirty()))
      return;
    // Write alone doesn't prove full coverage. Initialize only the gaps
    // around the first patch. Later patches leave every other byte intact.
    transfer(a, AccessMode::Write, [&](vk::CommandBuffer cmd, size_t) {
      const auto dst = *a.buffer.buffer;
      const size_t patch = a.to - a.from;
      if (a.zero) {
        if (a.from)
          cmd.fillBuffer(dst, 0, a.from, 0);
        if (a.to < a.bytes())
          cmd.fillBuffer(dst, a.to, a.bytes() - a.to, 0);
        cleared += a.bytes() - patch;
      }
      // vkCmdUpdateBuffer takes its own copy during recording.
      for (size_t at = a.from; at < a.to; at += block)
        cmd.updateBuffer(dst, at, std::min(block, a.to - at), a.known.data() + (at - a.offset));
      if (patch)
        count(a.view).upload.add(patch);
    });
    a.zero = false;
    a.from = a.to = a.jumps = 0;
    a.writer = a.view.storage->access.writer;  // The CPU still knows these bytes.
  }

  // Every GPU write advances the writer and so ends what the CPU knows, even if it stores the same values.
  Allocation& current(const ArrayView& v) {
    auto& a = pool.at(v.storage->slot);
    if (a.writer != v.storage->access.writer)
      forget(a);
    return a;
  }

  void write(const ArrayView& v, size_t at, std::span<const std::byte> src) {
    auto& a = current(v);
    if (a.mapped) {
      jobs.wait(v.storage->access.lastUse);
      std::memcpy(a.mapped + at, src.data(), src.size());
      return;
    }
    if ((at | src.size()) % 4)
      throw std::runtime_error("Invalid array update size");
    while (src.size() > block) {
      write(v, at, src.first(block));
      at += block;
      src = src.subspan(block);
    }
    // One run is known and one part of it waits, both without gaps.
    const size_t end = at + src.size();
    const bool apart = !a.knows(at, at) || (!a.knows(at, end) && end - a.offset > block);
    if (a.dirty() && (apart || std::max(end, a.to) - std::min(at, a.from) > (a.writeWhole() ? mostWhole : block))) {
      const size_t jumps = a.jumps + (at != a.to);
      flush(a);
      a.jumps = jumps;
    }
    if (apart && a.writeWhole()) {
      learn(a, 0, a.bytes());
    } else if (apart) {
      a.known.clear();
      a.offset = at;
    }
    a.known.resize(std::max(a.known.size(), end - a.offset));
    std::memcpy(a.known.data() + (at - a.offset), src.data(), src.size());
    a.from = a.dirty() ? std::min(at, a.from) : at;
    a.to = std::max(end, a.to);
  }

  void read(const ArrayView& v, size_t at, std::span<std::byte> dst) {
    auto& a = current(v);
    if (v.role != ArrayRole::Diagnostic)
      hostReads += std::max(size_t(1), dst.size() / v.stride);
    if (a.mapped) {
      jobs.wait(v.storage->access.writer);
      std::memcpy(dst.data(), a.mapped + at, dst.size());
      return;
    }
    if (a.knows(at, at + dst.size())) {
      std::memcpy(dst.data(), a.known.data() + (at - a.offset), dst.size());
      return;
    }
    if (a.zero) {
      // No GPU producer yet. Overlay any partial host write on the initial zero.
      std::memset(dst.data(), 0, dst.size());
      auto from = std::max(at, a.from);
      auto to = std::min(at + dst.size(), a.to);
      if (from < to)
        std::memcpy(dst.data() + (from - at), a.known.data() + (from - a.offset), to - from);
      return;
    }
    flush(a);
    if (dst.size() >= block)
      return fetch(a, at, dst);
    // A single result costs its own bytes.
    const size_t size = a.readWhole() ? a.bytes() : a.misses ? std::min(block, a.bytes()) : dst.size();
    ++a.misses;
    learn(a, std::min(at - std::min(at, (size - dst.size()) / 2), a.bytes() - size), size);
    std::memcpy(dst.data(), a.known.data() + (at - a.offset), dst.size());
  }

  void learn(Allocation& a, size_t at, size_t size) {
    std::vector<std::byte> run(size);
    fetch(a, at, run);
    a.known = std::move(run);
    a.offset = at;
  }

  void fetch(Allocation& a, size_t at, std::span<std::byte> dst) {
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
    count(a.view).download.add(dst.size());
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
  // This can submit jobs of its own. Call it before Schedule::submit, which reads the histories that they change.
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
