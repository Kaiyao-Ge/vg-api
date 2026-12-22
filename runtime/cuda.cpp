// CUDA Driver API only. Kernel compilation belongs to the build, not the application.
#include "backend.hpp"
#include "compute.hpp"
#include <cuda.h>
#include <fstream>
#include <iostream>
#include <map>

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
  std::weak_ptr<Buffer> owner;
  size_t bytes{};
  ~Allocation() { if (ptr) cuMemFree(ptr); }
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
  std::ifstream file(path / "kernels.ptx", std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open kernels.ptx");
  std::string ptx{std::istreambuf_iterator<char>(file), {}};
  verify(cuModuleLoadData(&ctx.kernels, ptx.c_str()));

  // Own the device allocations inside this context even if a session handle escapes.
  std::vector<std::unique_ptr<Allocation>> pool;
  f.allocate = [&](int n, size_t stride, ArrayRole role, ArrayUse) {
    if (n <= 0) throw std::invalid_argument("Expected a positive array length");
    auto owner = std::make_shared<Buffer>();
    size_t bytes = size_t(n)*stride;
    Allocation* reuse = nullptr;
    for (auto& a : pool)
      if (a->owner.expired() && a->bytes >= bytes && (!reuse || a->bytes < reuse->bytes))
        reuse = a.get();
    if (!reuse) {
      std::erase_if(pool, [](const auto& a) { return a->owner.expired(); });
      reuse = pool.emplace_back(std::make_unique<Allocation>()).get();
      verify(cuMemAlloc(&reuse->ptr, bytes));
      reuse->bytes = bytes;
    }
    verify(cuMemsetD8(reuse->ptr, 0, bytes));
    reuse->owner = owner;
    owner->data = reinterpret_cast<std::byte*>(reuse->ptr);
    return ArrayView{owner, n, stride, role};
  };
  f.readBytes = [](const ArrayView& a, size_t offset, std::span<std::byte> dst) {
    verify(cuMemcpyDtoH(dst.data(), pointer(a) + offset, dst.size()));
  };
  f.writeBytes = [](const ArrayView& a, size_t offset, std::span<const std::byte> src) {
    verify(cuMemcpyHtoD(pointer(a) + offset, src.data(), src.size()));
  };
  size_t launches = 0;
  std::map<int, CUfunction> functions;
  f.launchKernel = [&](int id, int lanes, void** args) {
    auto& fn = functions[id];
    if (!fn) verify(cuModuleGetFunction(&fn, ctx.kernels, ("kernel"+std::to_string(id)).c_str()));
    const unsigned block = std::min(lanes, 128);
    verify(cuLaunchKernel(fn, 1+(lanes-1)/block, 1, 1, block, 1, 1, 0, nullptr, args, nullptr));
    ++launches;
  };
  program(f);
  verify(cuStreamSynchronize(nullptr));
  f.check();
  if (options.report) std::cout << "CUDA: " << name << " kernels=" << launches << '\n';
}
}  // namespace vg
