#include "llvm.hpp"

#include <stdexcept>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace vg {
namespace {
struct Library {
#ifdef _WIN32
  HMODULE handle;
  explicit Library(const std::filesystem::path& folder)
      : handle(LoadLibraryExW((absolute(folder) / "llvmlite.dll").c_str(), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
    if (!handle) throw std::runtime_error("Cannot load LLVM from " + folder.string());
  }
  void* find(const char* name) const { return reinterpret_cast<void*>(GetProcAddress(handle, name)); }
#else
  void* handle;
  explicit Library(const std::filesystem::path& folder)
      : handle(dlopen((folder / "libllvmlite.so").c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (!handle) throw std::runtime_error(std::string("Cannot load LLVM: ") + dlerror());
  }
  void* find(const char* name) const { return dlsym(handle, name); }
#endif

  // Every object of LLVM is a pointer here.
  template<class R = void*> R call(const char* name, auto... args) const {
    auto function = reinterpret_cast<R (*)(decltype(args)...)>(find(name));
    if (!function) throw std::runtime_error(std::string("LLVM has no ") + name);
    return function(args...);
  }
};
}

std::string objectFile(const std::string& text, const std::filesystem::path& folder) {
  static const Library llvm(folder);
  auto check = [](bool good, const char* message) {
    if (!good) throw std::runtime_error(std::string("LLVM: ") + (message ? message : "failed"));
  };
  llvm.call<int>("LLVMPY_InitializeNativeTarget");
  llvm.call<int>("LLVMPY_InitializeNativeAsmPrinter");
  const char* message = nullptr;
  const auto start = text.find("target triple = \"") + 17;
  const auto triple = text.substr(start, text.find('"', start) - start);
  auto target = llvm.call("LLVMPY_GetTargetFromTriple", triple.c_str(), &message);
  check(target, message);
  auto machine = llvm.call("LLVMPY_CreateTargetMachine", target, triple.c_str(), "", "", 2, "pic", "small", 0, 0, "");
  check(machine, "no such machine");
  auto module = llvm.call("LLVMPY_ParseAssembly", llvm.call("LLVMPY_GetGlobalContext"), text.c_str(), &message);
  check(module, message);
  check(!llvm.call<bool>("LLVMPY_VerifyModule", module, &message), message);
  auto options = llvm.call("LLVMPY_CreatePipelineTuningOptions");
  auto builder = llvm.call("LLVMPY_CreatePassBuilder", machine, options);
  auto passes = llvm.call("LLVMPY_buildPerModuleDefaultPipeline", builder, 2);
  llvm.call<void>("LLVMPY_RunNewModulePassManager", passes, module, builder);
  auto buffer = llvm.call("LLVMPY_TargetMachineEmitToMemory", machine, module, 1, &message);
  check(buffer, message);
  std::string data(llvm.call<const char*>("LLVMPY_GetBufferStart", buffer),
                   llvm.call<size_t>("LLVMPY_GetBufferSize", buffer));
  llvm.call<void>("LLVMPY_DisposeMemoryBuffer", buffer);
  llvm.call<void>("LLVMPY_DisposeNewModulePassManger", passes);
  llvm.call<void>("LLVMPY_DisposePassBuilder", builder);
  llvm.call<void>("LLVMPY_DisposePipelineTuningOptions", options);
  llvm.call<void>("LLVMPY_DisposeModule", module);
  llvm.call<void>("LLVMPY_DisposeTargetMachine", machine);
  return data;
}
}
