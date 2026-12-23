// CUDA Driver API only. Kernel compilation belongs to the build, not the application.
#include "backend.hpp"
#include "compute.hpp"
#include <cuda.h>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>

#ifdef VG_AOT
extern "C" const char vg_ptx[];
#endif

namespace vg {
namespace {
void verify(CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  throw std::runtime_error(std::string("CUDA: ") + (message ? message : "driver error"));
}

struct Context {
  CUdevice device{};
  CUcontext handle{};
  CUmodule kernels{};
  bool pushed{};
  ~Context() {
    if (kernels) cuModuleUnload(kernels);
    if (pushed) {
      CUcontext previous;
      cuCtxPopCurrent(&previous);
    }
    if (handle) cuDevicePrimaryCtxRelease(device);
  }
};

struct Allocation {
  CUdeviceptr ptr{};
  std::weak_ptr<Storage> owner;
  size_t bytes{};
  explicit Allocation(size_t n) : bytes(n) { verify(cuMemAlloc(&ptr, n)); }
  ~Allocation() { if (ptr) cuMemFree(ptr); }
};

struct Deferred : Buffer {
  std::vector<std::byte> host;
  bool overwrite = false;
};

CUdeviceptr pointer(const ArrayView& v) {
  return reinterpret_cast<CUdeviceptr>(address(v));
}
}  // namespace

void runCuda(Compute& f, const std::filesystem::path& path, const Options& options,
             const std::function<void(Frames&)>& program) {
  verify(cuInit(0));
  int devices;
  verify(cuDeviceGetCount(&devices));
  Context ctx;
  char name[256]{};
  for (int i = 0; i < devices; ++i) {
    verify(cuDeviceGet(&ctx.device, i));
    verify(cuDeviceGetName(name, sizeof(name), ctx.device));
    if (std::string_view(name).find(options.device) == std::string_view::npos) continue;
    verify(cuDevicePrimaryCtxRetain(&ctx.handle, ctx.device));
    verify(cuCtxPushCurrent(ctx.handle));
    ctx.pushed = true;
    break;
  }
  if (!ctx.handle) throw std::runtime_error("No matching CUDA device: " + options.device);
#ifdef VG_AOT
  (void)path;
  verify(cuModuleLoadData(&ctx.kernels, vg_ptx));
#else
  std::ifstream file(path / "kernels.ptx", std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open kernels.ptx");
  std::string ptx{std::istreambuf_iterator<char>(file), {}};
  verify(cuModuleLoadData(&ctx.kernels, ptx.c_str()));
#endif

  // Own the device allocations inside this context even if a session handle escapes.
  BufferPool<Allocation> pool;
  size_t uploads = 0, downloads = 0, sent = 0, received = 0;
  size_t copies = 0, copied = 0, cleared = 0;
  const bool trace = std::getenv("VG_TRACE") != nullptr;
  const bool summary = trace || std::getenv("VG_PROFILE") != nullptr;
  f.allocate = [&](int n, size_t stride, ArrayRole role, ArrayUse use) {
    if (n <= 0) throw std::invalid_argument("Expected a positive array length");
    auto owner = std::make_shared<Deferred>();
    owner->overwrite = use == ArrayUse::Overwrite;
    return ArrayView{std::move(owner), n, stride, role};
  };
  // The first device consumer binds the storage, including all aliases.
  // A host-only array never acquires a device address.
  f.materialize = [&](const ArrayView& v) {
    auto& owner = static_cast<Deferred&>(*v.storage);
    size_t bytes = size_t(v.count)*v.stride;
    const auto ptr = pool.acquire(v.storage, bytes).ptr;
    if (owner.host.empty()) {
      if (!owner.overwrite) {
        verify(cuMemsetD8(ptr, 0, bytes));
        cleared += bytes;
      }
    } else {
      verify(cuMemcpyHtoD(ptr, owner.host.data(), bytes));
      ++uploads;
      sent += bytes;
      std::vector<std::byte>().swap(owner.host);
    }
    owner.data = reinterpret_cast<std::byte*>(ptr);
  };
  f.readBytes = [&](const ArrayView& a, size_t offset, std::span<std::byte> dst) {
    if (!address(a)) {
      const auto& host = static_cast<Deferred&>(*a.storage).host;
      if (host.empty()) std::fill(dst.begin(), dst.end(), std::byte{});
      else std::memcpy(dst.data(), host.data()+offset, dst.size());
      return;
    }
    verify(cuMemcpyDtoH(dst.data(), pointer(a) + offset, dst.size()));
    ++downloads;
    received += dst.size();
  };
  f.writeBytes = [&](const ArrayView& a, size_t offset, std::span<const std::byte> src) {
    if (!address(a)) {
      auto& host = static_cast<Deferred&>(*a.storage).host;
      if (host.empty()) host.resize(size_t(a.count)*a.stride);
      std::memcpy(host.data()+offset, src.data(), src.size());
      return;
    }
    verify(cuMemcpyHtoD(pointer(a) + offset, src.data(), src.size()));
    ++uploads;
    sent += src.size();
  };
  f.copyValue = [&](ArrayView src, ArrayView dst, size_t offset) {
    auto& output = static_cast<Deferred&>(*dst.storage);
    size_t bytes = size_t(dst.count) * dst.stride;
    if (!address(src) && !address(dst)) {
      const auto& host = static_cast<Deferred&>(*src.storage).host;
      if (!host.empty()) output.host.assign(host.data()+offset, host.data()+offset+bytes);
      output.overwrite = false;  // Empty host storage still denotes zero.
      return;
    }
    output.overwrite = true;
    deviceAddress(f, src);
    deviceAddress(f, dst);
    verify(cuMemcpyDtoDAsync(pointer(dst), pointer(src)+offset, bytes, nullptr));
    ++copies;
    copied += bytes;
    if (trace) std::cerr << "VG device_copy bytes=" << bytes << '\n';
  };
  size_t launches = 0;
  std::map<int, CUfunction> functions;
  f.launchKernel = [&](int id, int lanes, void** args) {
    auto& fn = functions[id];
    if (!fn) verify(cuModuleGetFunction(&fn, ctx.kernels, ("kernel"+std::to_string(id)).c_str()));
    const unsigned block = std::min(lanes, 128);
    if (trace) std::cerr << "VG kernel=" << id << " lanes=" << lanes << '\n';
    verify(cuLaunchKernel(fn, 1+(lanes-1)/block, 1, 1, block, 1, 1, 0, nullptr, args, nullptr));
    ++launches;
  };
  const auto start = std::chrono::steady_clock::now();
  program(f);
  verify(cuStreamSynchronize(nullptr));
  f.check();
  const auto elapsed = std::chrono::steady_clock::now() - start;
  if (summary) std::cerr << "VG device_allocations=" << pool.allocations << " uploads=" << uploads
                       << " bytes=" << sent << " downloads=" << downloads << " bytes=" << received
                       << " copies=" << copies << " copy_bytes=" << copied << " zero_bytes=" << cleared
                       << " dispatches=" << launches << '\n';
  if (summary) std::cerr << "VG peak_pool_bytes=" << pool.peak << " program_us="
                         << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count() << '\n';
  if (options.report) std::cout << "CUDA: " << name << " kernels=" << launches << '\n';
}
}  // namespace vg
