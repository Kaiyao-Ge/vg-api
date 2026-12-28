#include "llvm.hpp"

#include <memory>
#include <stdexcept>
#include <utility>
#include "../runtime/platform.hpp"

// tests/llvm.cpp also builds this file directly with g++ on Linux x86-64.
#ifndef VG_HOST_TRIPLE
#define VG_HOST_TRIPLE "x86_64-unknown-linux-gnu"
#define VG_LLVM_BACKEND "X86"
#endif

namespace vg {
namespace {
using Object = std::unique_ptr<void, void (*)(void*)>;
using Message = std::unique_ptr<char, void (*)(char*)>;

#ifdef _WIN32
constexpr auto llvmName = "LLVM-C.dll";
#elif defined(__APPLE__)
constexpr auto llvmName = "libLLVM.dylib";
#else
constexpr auto llvmName = "libLLVM.so";
#endif

struct LLVM : Library {
  explicit LLVM(const std::filesystem::path& folder) : Library(folder / llvmName) {
    for (auto part : {"TargetInfo", "Target", "TargetMC", "AsmPrinter"})
      call<void>((std::string("LLVMInitialize" VG_LLVM_BACKEND) + part).c_str());
  }

  template<class F> F lookup(const char* name) const { return reinterpret_cast<F>(require(name)); }

  // Every object of LLVM is a pointer here.
  template<class R = void*> R call(const char* name, auto... args) const {
    return lookup<R (*)(decltype(args)...)>(name)(args...);
  }

  Object create(const char* name, const char* dispose, auto... args) const {
    auto release = lookup<void (*)(void*)>(dispose);
    return {call(name, args...), release};
  }

  Object machine(const char* triple) const {
    void* target = nullptr;
    char* message = nullptr;
    if (call<int>("LLVMGetTargetFromTriple", triple, &target, &message)) {
      Message diagnostic(message, lookup<void (*)(char*)>("LLVMDisposeMessage"));
      throw std::runtime_error(std::string("LLVM: ") + diagnostic.get());
    }
    constexpr int defaultLevel = 2, pic = 2, smallModel = 3;
    auto machine = create("LLVMCreateTargetMachine", "LLVMDisposeTargetMachine",
                          target, triple, "", "", defaultLevel, pic, smallModel);
    if (!machine) throw std::runtime_error("LLVM: no such machine");
    return machine;
  }
};

const LLVM& backend(const std::filesystem::path& folder) {
  static const LLVM llvm(folder);
  return llvm;
}
}

std::string hostTriple() { return VG_HOST_TRIPLE; }

std::string hostLayout() {
  static const auto layout = [] {
    const auto& llvm = backend(executable().parent_path() / "llvm");
    auto machine = llvm.machine(VG_HOST_TRIPLE);
    auto data = llvm.create("LLVMCreateTargetDataLayout", "LLVMDisposeTargetData", machine.get());
    Message text(llvm.call<char*>("LLVMCopyStringRepOfTargetData", data.get()),
                 llvm.lookup<void (*)(char*)>("LLVMDisposeMessage"));
    return std::string(text.get());
  }();
  return layout;
}

std::string objectFile(const std::string& text, const std::filesystem::path& folder) {
  const auto& llvm = backend(folder);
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

  auto machine = llvm.machine(llvm.call<const char*>("LLVMGetTarget", module.get()));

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
