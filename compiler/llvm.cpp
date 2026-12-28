#include "llvm.hpp"

#include <memory>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace vg {
namespace {
using Object = std::unique_ptr<void, void (*)(void*)>;
using Message = std::unique_ptr<char, void (*)(char*)>;

struct Library {
#ifdef _WIN32
  HMODULE handle;
  explicit Library(const std::filesystem::path& folder)
      : handle(LoadLibraryExW((absolute(folder) / "LLVM-C.dll").c_str(), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
    if (!handle) throw std::runtime_error("Cannot load LLVM from " + folder.string());
  }
  void* find(const char* name) const { return reinterpret_cast<void*>(GetProcAddress(handle, name)); }
#else
  void* handle;
  explicit Library(const std::filesystem::path& folder)
      : handle(dlopen((folder / "libLLVM.so").c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (!handle) throw std::runtime_error(std::string("Cannot load LLVM: ") + dlerror());
  }
  void* find(const char* name) const { return dlsym(handle, name); }
#endif

  template<class F> F lookup(const char* name) const {
    auto function = reinterpret_cast<F>(find(name));
    if (!function) throw std::runtime_error(std::string("LLVM has no ") + name);
    return function;
  }

  // Every object of LLVM is a pointer here.
  template<class R = void*> R call(const char* name, auto... args) const {
    return lookup<R (*)(decltype(args)...)>(name)(args...);
  }

  Object create(const char* name, const char* dispose, auto... args) const {
    auto release = lookup<void (*)(void*)>(dispose);
    return {call(name, args...), release};
  }
};
}

std::string objectFile(const std::string& text, const std::filesystem::path& folder) {
  static const Library llvm = [&] {
    Library library(folder);
    library.call<void>("LLVMInitializeX86TargetInfo");
    library.call<void>("LLVMInitializeX86Target");
    library.call<void>("LLVMInitializeX86TargetMC");
    library.call<void>("LLVMInitializeX86AsmPrinter");
    return library;
  }();
  auto dispose = llvm.lookup<void (*)(char*)>("LLVMDisposeMessage");
  char* message = nullptr;
  auto check = [&](int failed) {
    // Verification returns an allocated string even on success.
    Message diagnostic(std::exchange(message, nullptr), dispose);
    if (failed) throw std::runtime_error(std::string("LLVM: ") + (diagnostic ? diagnostic.get() : "failed"));
  };
  auto context = llvm.create("LLVMContextCreate", "LLVMContextDispose");
  auto input = llvm.create("LLVMCreateMemoryBufferWithMemoryRange", "LLVMDisposeMemoryBuffer",
                           text.c_str(), text.size(), "<string>", 1);
  auto disposeModule = llvm.lookup<void (*)(void*)>("LLVMDisposeModule");
  void* parsed = nullptr;
  int parseError = llvm.call<int>("LLVMParseIRInContext2", context.get(), input.get(), &parsed, &message);
  Object module(parsed, disposeModule);
  check(parseError);
  constexpr int returnStatus = 2;
  check(llvm.call<int>("LLVMVerifyModule", module.get(), returnStatus, &message));

  auto triple = llvm.call<const char*>("LLVMGetTarget", module.get());
  void* target = nullptr;
  check(llvm.call<int>("LLVMGetTargetFromTriple", triple, &target, &message));
  constexpr int defaultLevel = 2, pic = 2, smallModel = 3;
  auto machine = llvm.create("LLVMCreateTargetMachine", "LLVMDisposeTargetMachine",
                             target, triple, "", "", defaultLevel, pic, smallModel);
  if (!machine) throw std::runtime_error("LLVM: no such machine");

  // LLVMRunPasses owns the pass builder and its instrumentation callbacks for this run.
  auto options = llvm.create("LLVMCreatePassBuilderOptions", "LLVMDisposePassBuilderOptions");
  auto getError = llvm.lookup<char* (*)(void*)>("LLVMGetErrorMessage");
  auto release = llvm.lookup<void (*)(char*)>("LLVMDisposeErrorMessage");
  if (auto error = llvm.call("LLVMRunPasses", module.get(), "default<O2>", machine.get(), options.get())) {
    Message diagnostic(getError(error), release);
    throw std::runtime_error(std::string("LLVM: ") + diagnostic.get());
  }

  // LLVM creates the output buffer even if emission fails.
  constexpr int object = 1;
  void* output = nullptr;
  int emitError = llvm.call<int>("LLVMTargetMachineEmitToMemoryBuffer", machine.get(), module.get(),
                                 object, &message, &output);
  Object buffer(output, input.get_deleter());
  check(emitError);
  return {llvm.call<const char*>("LLVMGetBufferStart", buffer.get()),
          llvm.call<size_t>("LLVMGetBufferSize", buffer.get())};
}
}
