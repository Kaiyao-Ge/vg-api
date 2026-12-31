#pragma once
// Array storage of the Vulkan target: reuse, transfers, and the CPU copies of array contents. Frames decides when an
// array needs new storage. images.hpp stores the images.
#include "queue.hpp"
#include "schedule.hpp"
#include <iostream>

// The buffer must be destroyed before its memory. The destructor does that, but move assignment frees the memory
// first. Use std::swap to replace an existing buffer.
struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  size_t capacity = 0, bytes = 0;  // Addressable bytes and actual memory requirement.
};

// One allocation per live object. All aliases see the same pending writes.
// An array gets memory when a launch first binds it or the CPU first writes an element. Its length needs none.
// A new device array counts as zero unless it is allocated with Overwrite. It is cleared only when a command needs it.
// The CPU keeps a copy of one contiguous range per device array, so a CPU loop over elements needs few transfers.
class ArrayStore {
  // If this many suitable mapped buffers are still in use by the GPU, an allocation waits for one of them.
  static constexpr size_t pendingLimit = 8;
  static constexpr size_t block = 65536;  // Vulkan updates at most this much with one command.
  static constexpr size_t submit = 8 * block, command = block / 4;  // One takes as long as copying these bytes.
  static constexpr size_t mostWhole = size_t(64) << 20;  // The CPU copies larger arrays only in short ranges.
  // While the program runs. A loop then finds the storage of its last round again.
  static constexpr IdleBudget running{size_t(64) << 20, 64};
  using Usage = vk::BufferUsageFlagBits;
  using Factory = std::function<Buffer(size_t, vk::BufferUsageFlags, bool, size_t)>;
  // A part of an array with its rows and columns exchanged. It is valid while the array has the same writer.
  struct Copy {
    Matrix part;
    ArrayView view{};
    uint64_t writer = 0;
    size_t reads = 0;  // The elements that launches have read since that writer.
    bool valid = false;
  };
  struct Allocation {
    ArrayView view;
    Buffer buffer;
    std::byte* mapped = nullptr;
    ArrayUse use = ArrayUse::Gpu;
    bool zero = true, layout = false;
    std::vector<std::byte> known{};  // CPU copy of the bytes from offset on, valid for this writer.
    size_t offset = 0;
    uint64_t writer = 0;
    size_t from = 0, to = 0;  // The part of known that the device does not have yet.
    size_t misses = 0;  // Reads outside known since the GPU last wrote the array.
    size_t jumps = 0;  // Nonconsecutive writes since the GPU last used the array.
    std::vector<Copy> copies{};
    bool dirty() const { return from < to; }
    bool knows(size_t begin, size_t end) const { return begin >= offset && end <= offset + known.size(); }
    size_t bytes() const { return size_t(view.count) * view.stride; }
    // True once the single transfers have cost as much as a transfer of the whole array. For writes, that is a
    // download and an upload.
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

  // A copy costs a launch, and one read and one write of each element. Measured on one discrete GPU, it pays off for
  // launches that together read this many elements, if neighbouring rows are not in the same 128 bytes.
  static constexpr size_t mostCopies = 64;
  size_t leastReads = hasDeviceOnly ? size_t(1) << 22 : 0, copyBudget = size_t(256) << 20;
  int leastTimes = 32, leastStep = 32;  // Each element is read this many times on average before a copy pays.
  size_t copiesMade = 0, copyReads = 0, copiedElements = 0, peakLayout = 0;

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
    // An array that never got memory leaves an entry that only the pool still holds.
    auto free = std::ranges::find_if(pool, [](const Allocation& a) {
      return !a.buffer.buffer && a.view.storage.use_count() <= 1;
    });
    if (free == pool.end())
      free = pool.emplace(free);
    *free = {};
    free->view = {std::make_shared<Storage>(size_t(free - pool.begin()), "array"), n, stride, role};
    free->use = use;
    free->zero = use != ArrayUse::Overwrite;
    return free->view;
  }

  // Gives the array memory: the smallest unused buffer that is large enough, or a new one.
  void provide(Allocation& a, size_t budget = SIZE_MAX) {
    if (a.buffer.buffer)
      return;
    // Mixed policies alternate between device and mapped memory with every allocation.
    // The auto policy keeps large shared arrays in device memory, because CPU loops access them in long ranges.
    const bool overwrite = a.use == ArrayUse::Overwrite;
    // A device without device-only memory uses mapped buffers from the start, so that trim() below spares a
    // reusable one.
    const bool local = policy == "auto" ? hasDeviceOnly && a.view.role != ArrayRole::Diagnostic &&
        (overwrite || a.use == ArrayUse::Gpu || (a.use == ArrayUse::Shared && a.bytes() >= 65536)) : nextDevice;
    if (policy.starts_with("mixed"))
      nextDevice = !nextDevice;
    const size_t bytes = std::max(a.view.count, 1) * a.view.stride;  // An empty array also needs a buffer.
    Allocation *best = nullptr, *grow = nullptr;
    size_t pending = 0;
    for (auto& b : pool) {
      if (!b.buffer.buffer || b.view.storage.use_count() != 1 || (b.mapped == nullptr) != local ||
          b.buffer.bytes > budget)
        continue;
      auto prior = b.view.storage->access.lastUse;
      if (b.buffer.capacity < bytes) {
        // Growing frees the buffer, so even jobs that only bind it have to be complete.
        if (jobs.ready(b.view.storage->access.bound) && (!grow || grow->buffer.capacity < b.buffer.capacity))
          grow = &b;
        continue;
      }
      // The GPU clears a device buffer after its previous users. The CPU clears a mapped buffer immediately, so its
      // previous users must be complete.
      if (b.mapped && !overwrite && !jobs.ready(prior)) {
        if (++pending < pendingLimit)
          continue;
        jobs.wait(prior);
      }
      if (!best || b.buffer.capacity < best->buffer.capacity)
        best = &b;
    }
    // Spare the chosen buffer when trimming. Buffers larger than the idle budget can then still alternate between
    // consecutive dispatches.
    trim(best ? best : grow);
    if (best) {
      ++reuses;
      std::swap(a.buffer, best->buffer);
      std::swap(a.mapped, best->mapped);
      a.view.storage->access = best->view.storage->access;  // The queue still waits for the previous users.
      *best = {};
    } else {
      size_t capacity = bytes, waiting = 0;
      for (const auto& b : pool)
        if (&b != grow && b.view.storage.use_count() == 1 && !jobs.ready(b.view.storage->access.bound))
          waiting += b.buffer.bytes;
      if (waiting > waitingBytes) {
        jobs.wait(jobs.issued);
        trim(grow);
      }
      if (grow) {
        // Spare capacity in a copy would count against the budget of other readers.
        if (!a.layout) capacity = std::max(bytes, std::min(limit, 2 * grow->buffer.capacity));
        release(*grow);
      }
      auto create = [&] {
        return make(capacity, Usage::eStorageBuffer | Usage::eIndirectBuffer | Usage::eIndexBuffer |
                              Usage::eTransferSrc | Usage::eTransferDst, local, budget);
      };
      Buffer storage;
      try {
        storage = create();
      } catch (const vk::OutOfDeviceMemoryError&) {
        if (a.layout) throw;  // Decline this copy without evicting the others.
        for (auto& b : pool)
          for (auto& copy : b.copies) copy.view = {}, copy.valid = false;
        jobs.wait(jobs.issued);
        trim(nullptr, {0, 0});
        storage = create();
      }
      if (!storage.buffer) {
        if (a.layout) return;
        if (policy != "auto" || !local)
          throw std::runtime_error("No compatible device memory for VG arrays");
        a.use = ArrayUse::Host;
        return provide(a);
      }
      if (!local) {
        a.mapped = static_cast<std::byte*>(dev.mapMemory(*storage.memory, 0, VK_WHOLE_SIZE));
        ++mapped;
      }
      std::swap(a.buffer, storage);
      ++allocations;
      bytesHeld += a.buffer.bytes;
      peak = std::max(peak, bytesHeld);
    }
    if (a.mapped && a.zero)
      std::memset(a.mapped, 0, bytes);
    forget(a);
  }

  uint64_t transfer(Allocation& a, AccessMode mode, auto&& record) {
    auto& history = a.view.storage->access;
    auto serial = jobs.submit(history.dependency(mode), record);
    history.record(mode, serial);
    ++transfers;
    return serial;
  }

  // Call this if every byte gets a new value. Discards the pending clear and the pending CPU writes.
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
    provide(a);
    if (a.mapped || (!a.zero && !a.dirty()))
      return;
    // The pending CPU writes need not cover the whole array. The first flush clears only the bytes outside them.
    // Later flushes leave all other bytes unchanged.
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
    a.writer = a.view.storage->access.writer;  // The CPU copy of these bytes stays valid.
  }

  // Every GPU write advances the writer. That invalidates the CPU copy, even if the write stores the same values.
  Allocation& current(const ArrayView& v) {
    auto& a = pool.at(v.backing()->slot);
    if (a.writer != v.backing()->access.writer)
      forget(a);
    return a;
  }

  void write(const ArrayView& v, size_t at, std::span<const std::byte> src) {
    auto& a = current(v);
    for (auto& copy : a.copies) copy.valid = false, copy.reads = 0;
    provide(a);
    if (a.mapped) {
      jobs.wait(v.backing()->access.lastUse);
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
    // known is one contiguous range, and the bytes that wait for an upload are one contiguous part of it.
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
      jobs.wait(v.backing()->access.writer);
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
    // The first read transfers only the requested bytes. Later reads transfer a larger range.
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
    // Every read waits for its copy, so one staging buffer suffices.
    if (scratchBytes < dst.size()) {
      auto next = make(dst.size(), Usage::eTransferDst, false, SIZE_MAX);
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
    auto& target = pool.at(dst.storage->slot);
    if (dst.slice()) flush(target);
    else {
      provide(target);
      replace(target);
    }
    schedule.submit({}, {{src, AccessMode::Read}, {dst, AccessMode::Write}}, {},
                    [&](uint64_t dependency, auto&&) {
      ++transfers;
      return jobs.submit(dependency, [&](vk::CommandBuffer cmd, size_t) {
        size_t bytes = size_t(dst.count) * dst.stride;
        cmd.copyBuffer(*buffer(src.storage->slot).buffer, *buffer(dst.storage->slot).buffer,
                       vk::BufferCopy{.srcOffset = src.offset() + offset, .dstOffset = dst.offset(), .size = bytes});
        count(dst).copy.add(bytes);
      });
    });
  }

  // Finds or allocates a copy. Everything that can fail happens before the launch that fills it.
  Turned turned(const ArrayView& v, Matrix part, int lanes, Arrays required) {
    part.at += v.base;  // The cache is per storage. The shader still gets its local rectangle.
    const size_t count = size_t(part.rows) * part.columns, slot = v.storage->slot;
    if (!leastReads || v.length || part.step < leastStep || count > limit / v.stride) return {};
    flush(pool.at(slot));
    auto log = [&](const char* action, const ArrayView& copy) {
      if (tracing())
        std::cerr << "VG layout action=" << action << " source=" << slot << " version=" << v.storage->access.writer
                  << " copy=" << (copy.storage ? int64_t(copy.storage->slot) : -1) << " base=" << part.at << " step="
                  << part.step << " rows=" << part.rows << " columns=" << part.columns << " lanes=" << lanes
                  << std::endl;
    };
    auto& copies = pool.at(slot).copies;
    size_t at = std::ranges::find(copies, part, &Copy::part) - copies.begin();
    if (at == mostCopies) {
      // A few one-off reads should not prevent a later reader from acquiring a copy.
      auto cold = std::ranges::min_element(copies, {}, [](const Copy& c) {
        return c.view.storage ? SIZE_MAX : c.reads;
      });
      if (cold->view.storage) return log("kept", {}), Turned();
      at = cold - copies.begin();
      *cold = {part};
    } else if (at == copies.size()) copies.push_back({part});
    auto& known = copies[at];
    // Reads count toward the cost of transposing this version only. The buffer can survive a write,
    // but its contents and the read count belong to the previous version.
    if (const auto writer = v.storage->access.writer; known.writer != writer)
      known.writer = writer, known.valid = false, known.reads = 0;
    known.reads += size_t(lanes) * part.columns;
    if (known.valid || known.reads >= std::max(leastReads, leastTimes * count)) {
      // The original launch must fit before a copy takes any memory. This can evict a cached
      // copy on OOM, so read its handle only afterwards. Leave pending writes for prepare.
      for (const auto& arg : required) {
        const auto& view = arg.view;
        if (view.image()) continue;
        provide(pool.at(view.storage->slot));
        if (view.length) provide(pool.at(view.length->storage->slot));
      }
      const bool stale = !known.valid;
      auto view = known.view;
      if (!view.storage) view = reserve(int(count), v.stride);
      if (view.storage) {
        auto& copy = pool.at(slot).copies[at];
        copy.view = view;
        copy.valid = true;
        ++copyReads;
        copiesMade += stale;
        copiedElements += stale ? count : 0;
        log(stale ? "made" : "reused", view);
        return {view, stale};
      }
    }
    log("kept", {});
    return {};
  }

  ArrayView reserve(int count, size_t stride) {
    // Count physical blocks still owned by a source or launch. An expired source may not have
    // reached trim yet. Its copies are eligible for reuse under the usual queue dependencies.
    for (auto& a : pool)
      if (a.view.storage.use_count() == 1) a.copies.clear();
    size_t held = 0;
    for (const auto& a : pool)
      if (a.layout && a.view.storage.use_count() > 1) held += a.buffer.bytes;
    if (size_t(count) * stride > copyBudget - held) return {};
    try {
      auto view = allocate(count, stride, ArrayRole::Data, ArrayUse::Overwrite);
      auto& a = pool.at(view.storage->slot);
      a.layout = true;
      provide(a, copyBudget - held);
      if (!a.buffer.buffer) return {};
      peakLayout = std::max(peakLayout, held + a.buffer.bytes);
      return view;
    } catch (const vk::SystemError& e) {
      if (e.code() != vk::Result::eErrorOutOfDeviceMemory && e.code() != vk::Result::eErrorOutOfHostMemory &&
          e.code() != vk::Result::eErrorMemoryMapFailed && e.code() != vk::Result::eErrorTooManyObjects) throw;
      return {};
    } catch (const std::bad_alloc&) {
      return {};
    }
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
    // These two are for comparisons and tests.
    const char* choice = std::getenv("VG_LAYOUT");
    if (choice && std::string_view(choice) == "off") leastReads = 0;
    if (choice && std::string_view(choice) == "force") leastReads = 1, leastTimes = 0, leastStep = 2;
    if (const char* bytes = std::getenv("VG_LAYOUT_BYTES"))
      copyBudget = std::min(copyBudget, size_t(std::strtoull(bytes, nullptr, 10)));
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
    frames.readBytes = [this](const auto& v, size_t offset, auto dst) { read(v, v.offset() + offset, dst); };
    frames.writeBytes = [this](const auto& v, size_t offset, auto src) { write(v, v.offset() + offset, src); };
    frames.turned = [this](const auto& v, const auto& part, int lanes, Arrays required) {
      return turned(v, part, lanes, required);
    };
    frames.copyValue = [this](auto src, auto dst, size_t offset) { snapshot(src.refresh(), dst.refresh(), offset); };
  }
  // This can submit jobs of its own. Call it before Schedule::submit, which reads the histories that they change.
  void prepare(Arrays args, const int* count) {
    for (const auto& arg : args) {
      const auto& v = arg.view;
      if (v.image())
        continue;
      auto& a = pool.at(v.storage->slot);
      provide(a);
      if (arg.access != AccessMode::Size) {
        // The old contents can be discarded only if no other parameter uses the same array.
        if (arg.writesEach && arg.access == AccessMode::Write && count && *count == v.count && !v.slice() &&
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
  void trim(const Allocation* reserved = nullptr, IdleBudget budget = running) {
    for (auto& a : pool) {
      const auto& ref = a.view.storage;
      if (ref.use_count() == 1) a.copies.clear();
      if (&a == reserved || !a.buffer.buffer || ref.use_count() != 1 || !jobs.ready(ref->access.bound))
        continue;
      if (!budget.keep(a.buffer.bytes)) release(a);
    }
  }
  void controlUpload(size_t bytes) { stats[size_t(ArrayRole::Control)].upload.add(bytes); }
  void imageCopy(size_t bytes) { stats[size_t(ArrayRole::Data)].copy.add(bytes); }
  void controlCopy(size_t bytes) { stats[size_t(ArrayRole::Control)].copy.add(bytes); }

  void report() const {
    std::cout << "storage=" << policy << " mapped_arrays=" << mapped
              << " device_arrays=" << size() - mapped << " device_only_memory=" << hasDeviceOnly
              << " pool_bytes=" << bytesHeld << " peak_pool_bytes=" << peak
              << " array_allocations=" << allocations << " array_reuses=" << reuses
              << " array_releases=" << releases << " zero_bytes=" << cleared
              << " transfer_submits=" << transfers << " staging_bytes=" << scratchBytes
              << " layout_copies=" << copiesMade << " layout_reads=" << copyReads
              << " layout_elements=" << copiedElements << " peak_layout_bytes=" << peakLayout;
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
