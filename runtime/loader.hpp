#pragma once
// Map one relocatable x86-64 object from the VG compiler: COFF on Windows, ELF elsewhere.
// No page is writable and executable at the same time.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <elf.h>
#include <sys/mman.h>
extern "C" void __register_frame(void*);
extern "C" void __deregister_frame(void*);
#endif

namespace vg {
class ObjectCode {
  std::map<std::string, char*> symbols;
  std::map<std::string, char*> stubs;
  std::vector<void*> tables;  // How to unwind the stack through this code.
  char *base = nullptr, *next = nullptr;
  size_t bytes = 0;

  static constexpr size_t page = 4096;
  static size_t up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

  char* reserve() {
#ifdef _WIN32
    auto p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) throw std::bad_alloc();
#else
    auto p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
#endif
    return static_cast<char*>(p);
  }
  void seal(size_t code) {
#ifdef _WIN32
    DWORD old;
    if (!VirtualProtect(base, code, PAGE_EXECUTE_READ, &old)) throw std::runtime_error("Cannot protect code");
#else
    if (mprotect(base, code, PROT_READ | PROT_EXEC)) throw std::runtime_error("Cannot protect code");
#endif
  }
  // Calls go through a stub, because a function of the runtime can be out of reach of a 32-bit displacement.
  // The address inside the stub also serves as its GOT slot.
  char* stub(const std::string& name, const auto& find) {
    auto& at = stubs[name];
    if (at) return at;
    void* target = find(name);
    if (!target) throw std::runtime_error("This program needs " + name + ", which its launcher does not have. They come "
                                             "from different VG versions. Build it again.");
    at = next;
    next += 16;
    std::memcpy(at, "\xff\x25\0\0\0\0", 6);
    std::memcpy(at + 6, &target, 8);
    return at;
  }
  static void add32(char* at, int64_t value) {
    int32_t old;
    std::memcpy(&old, at, 4);
    value += old;
    if (value != int32_t(value)) throw std::runtime_error("Relocation out of range");
    old = int32_t(value);
    std::memcpy(at, &old, 4);
  }

  ObjectCode() = default;  // Delegating to it makes the destructor run if the other one throws.

public:
  // check runs when the symbols are known, before find looks up any external function.
  ObjectCode(std::vector<char>& file, const auto& check, const auto& find) : ObjectCode() {
    auto within = [&](size_t end) {
      if (end > file.size()) throw std::runtime_error("The application code is damaged. Build it again.");
    };
    auto at = [&]<class T>(size_t offset, T*) { return reinterpret_cast<T*>(file.data() + offset); };
#ifdef _WIN32
    auto head = at(0, (IMAGE_FILE_HEADER*)nullptr);
    if (file.size() < sizeof(*head) || head->Machine != IMAGE_FILE_MACHINE_AMD64)
      throw std::runtime_error("The application code does not match this launcher");
    // The names of the symbols are the end of the file.
    const auto names = head->PointerToSymbolTable + head->NumberOfSymbols * sizeof(IMAGE_SYMBOL);
    within(names + 4);
    within(names + *at(names, (DWORD*)nullptr));
    auto sections = at(sizeof(*head), (IMAGE_SECTION_HEADER*)nullptr);
    auto table = at(head->PointerToSymbolTable, (IMAGE_SYMBOL*)nullptr);
    auto strings = at(names, (char*)nullptr);
    const int count = head->NumberOfSections;
    auto loaded = [&](int i) {
      constexpr auto skip = IMAGE_SCN_LNK_REMOVE | IMAGE_SCN_LNK_INFO | IMAGE_SCN_MEM_DISCARDABLE;
      return !(sections[i].Characteristics & skip);
    };
    auto code = [&](int i) { return (sections[i].Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0; };
    auto size = [&](int i) { return size_t(sections[i].SizeOfRawData); };
    auto align = [&](int i) {
      const auto power = sections[i].Characteristics >> 20 & 15;
      return size_t(1) << (power ? power - 1 : 4);
    };
    size_t undefined = 0;
    for (DWORD i = 0; i < head->NumberOfSymbols; i += 1 + table[i].NumberOfAuxSymbols)
      undefined += !table[i].SectionNumber;
#else
    auto head = at(0, (Elf64_Ehdr*)nullptr);
    if (file.size() < sizeof(*head) || std::memcmp(head->e_ident, ELFMAG, 4) || head->e_machine != EM_X86_64)
      throw std::runtime_error("The application code does not match this launcher");
    within(head->e_shoff + head->e_shnum * sizeof(Elf64_Shdr));  // The end of the file.
    auto sections = at(head->e_shoff, (Elf64_Shdr*)nullptr);
    const int count = head->e_shnum;
    auto loaded = [&](int i) { return (sections[i].sh_flags & SHF_ALLOC) != 0; };
    auto code = [&](int i) { return (sections[i].sh_flags & SHF_EXECINSTR) != 0; };
    auto size = [&](int i) { return size_t(sections[i].sh_size); };
    auto align = [&](int i) { return std::max<size_t>(sections[i].sh_addralign, 1); };
    int symtab = 0;
    while (sections[symtab].sh_type != SHT_SYMTAB) ++symtab;
    auto table = at(sections[symtab].sh_offset, (Elf64_Sym*)nullptr);
    auto strings = at(sections[sections[symtab].sh_link].sh_offset, (char*)nullptr);
    const size_t symbolCount = sections[symtab].sh_size / sizeof(*table), undefined = symbolCount;
#endif
    // Code and stubs first, then data on fresh pages.
    std::vector<size_t> where(count);
    size_t end = 0, sealed = 0, stubsAt = 0;
    for (bool executable : {true, false}) {
      for (int i = 0; i < count; ++i)
        if (loaded(i) && code(i) == executable) {
          where[i] = end = up(end, align(i));
          end += size(i) + 8;  // Zeros end an ELF frame table.
        }
      if (executable) {
        stubsAt = up(end, 16);
        end = sealed = up(stubsAt + 16 * undefined, page);
      }
    }
    bytes = up(end + 1, page);
    base = reserve();
    next = base + stubsAt;
#ifdef _WIN32
    for (int i = 0; i < count; ++i)
      if (loaded(i) && sections[i].PointerToRawData)
        std::memcpy(base + where[i], file.data() + sections[i].PointerToRawData, size(i));
    auto name = [&](const IMAGE_SYMBOL& s) {
      const auto text = reinterpret_cast<const char*>(s.N.ShortName);
      return s.N.Name.Short ? std::string(text, strnlen(text, 8)) : std::string(strings + s.N.Name.Long);
    };
    for (DWORD i = 0; i < head->NumberOfSymbols; i += 1 + table[i].NumberOfAuxSymbols)
      if (table[i].SectionNumber > 0 && table[i].StorageClass == IMAGE_SYM_CLASS_EXTERNAL)
        symbols[name(table[i])] = base + where[table[i].SectionNumber - 1] + table[i].Value;
    check(*this);
    for (int i = 0; i < count; ++i) {
      if (!loaded(i)) continue;
      if (sections[i].Characteristics & IMAGE_SCN_LNK_NRELOC_OVFL) throw std::runtime_error("Too many relocations");
      auto r = file.data() + sections[i].PointerToRelocations;
      for (int k = 0; k < sections[i].NumberOfRelocations; ++k, r += 10) {
        DWORD offset, symbol;
        WORD type;
        std::memcpy(&offset, r, 4);
        std::memcpy(&symbol, r + 4, 4);
        std::memcpy(&type, r + 8, 2);
        const auto& s = table[symbol];
        auto value = s.SectionNumber > 0 ? base + where[s.SectionNumber - 1] + s.Value : stub(name(s), find);
        auto spot = base + where[i] + offset;
        if (type == IMAGE_REL_AMD64_ADDR64) {
          int64_t old;
          std::memcpy(&old, spot, 8);
          old += reinterpret_cast<int64_t>(value);
          std::memcpy(spot, &old, 8);
        } else if (type == IMAGE_REL_AMD64_ADDR32NB)
          add32(spot, value - base);
        else if (type >= IMAGE_REL_AMD64_REL32 && type <= IMAGE_REL_AMD64_REL32_5)
          add32(spot, value - (spot + 4 + (type - IMAGE_REL_AMD64_REL32)));
        else
          throw std::runtime_error("Unknown relocation " + std::to_string(type));
      }
    }
    seal(sealed);
    for (int i = 0; i < count; ++i)
      if (!std::memcmp(sections[i].Name, ".pdata", 6) && size(i)) {
        tables.push_back(base + where[i]);
        RtlAddFunctionTable(static_cast<PRUNTIME_FUNCTION>(tables.back()),
                            DWORD(size(i) / sizeof(RUNTIME_FUNCTION)), reinterpret_cast<DWORD64>(base));
      }
#else
    for (int i = 0; i < count; ++i)
      if (loaded(i) && sections[i].sh_type != SHT_NOBITS)
        std::memcpy(base + where[i], file.data() + sections[i].sh_offset, size(i));
    for (size_t i = 0; i < symbolCount; ++i)
      if (table[i].st_shndx && table[i].st_shndx < SHN_LORESERVE && ELF64_ST_BIND(table[i].st_info) == STB_GLOBAL)
        symbols[strings + table[i].st_name] = base + where[table[i].st_shndx] + table[i].st_value;
    check(*this);
    for (int i = 0; i < count; ++i) {
      if (sections[i].sh_type != SHT_RELA || !loaded(sections[i].sh_info)) continue;
      auto r = at(sections[i].sh_offset, (Elf64_Rela*)nullptr);
      for (size_t k = 0; k < sections[i].sh_size / sizeof(*r); ++k) {
        const auto& s = table[ELF64_R_SYM(r[k].r_info)];
        auto value = s.st_shndx ? base + where[s.st_shndx] + s.st_value : stub(strings + s.st_name, find);
        auto spot = base + where[sections[i].sh_info] + r[k].r_offset;
        const auto type = ELF64_R_TYPE(r[k].r_info);
        if (type == R_X86_64_64) {
          value += r[k].r_addend;
          std::memcpy(spot, &value, 8);
        } else if (type == R_X86_64_PC32 || type == R_X86_64_PLT32)
          add32(spot, value + r[k].r_addend - spot);
        else if (type == R_X86_64_GOTPCREL || type == R_X86_64_GOTPCRELX || type == R_X86_64_REX_GOTPCRELX)
          add32(spot, value + 6 + r[k].r_addend - spot);
        else
          throw std::runtime_error("Unknown relocation " + std::to_string(type));
      }
    }
    seal(sealed);
    auto names = at(sections[head->e_shstrndx].sh_offset, (char*)nullptr);
    for (int i = 0; i < count; ++i)
      if (!std::strcmp(names + sections[i].sh_name, ".eh_frame")) {
        tables.push_back(base + where[i]);
        __register_frame(tables.back());
      }
#endif
  }
  ObjectCode(const ObjectCode&) = delete;
  ~ObjectCode() {
#ifdef _WIN32
    for (auto* table : tables) RtlDeleteFunctionTable(static_cast<PRUNTIME_FUNCTION>(table));
    VirtualFree(base, 0, MEM_RELEASE);
#else
    for (auto* table : tables) __deregister_frame(table);
    munmap(base, bytes);
#endif
  }
  template<class T> T get(const char* name) const {
    auto it = symbols.find(name);
    if (it == symbols.end()) throw std::runtime_error(std::string("Missing application symbol ") + name);
    return reinterpret_cast<T>(it->second);
  }
};
}  // namespace vg
