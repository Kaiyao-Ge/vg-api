# Run with cmake -P before configuring VG. CMake reuses downloads that match their hashes.
cmake_minimum_required(VERSION 3.25)
set(llvm_version 22.1.8)
set(llvm_dir "${CMAKE_CURRENT_LIST_DIR}/../build/llvm/${llvm_version}")
set(mold mold-3.1.0-x86_64-linux)
if(NOT CMAKE_SCRIPT_MODE_FILE)
  return()
endif()
file(MAKE_DIRECTORY "${llvm_dir}")

if(CMAKE_HOST_WIN32)
  set(package libllvm.runtime.win-x64)
  file(DOWNLOAD
    "https://api.nuget.org/v3-flatcontainer/${package}/${llvm_version}/${package}.${llvm_version}.nupkg"
    "${llvm_dir}/windows.zip" TLS_VERIFY ON
    EXPECTED_HASH SHA256=f20e6e2650fae840e2fee44ed234513de4a1c424c57929fb262a286567982864)
  file(ARCHIVE_EXTRACT INPUT "${llvm_dir}/windows.zip" DESTINATION "${llvm_dir}"
    PATTERNS runtimes/win-x64/native/LLVM-C.dll LICENSE.TXT)
  # Chromium's build of LLD uses the static CRT. Both LLVM tools use the license above.
  file(DOWNLOAD
    "https://commondatastorage.googleapis.com/chromium-browser-clang/Win/clang-llvmorg-24-init-22876-g87a9299d-6.tar.xz"
    "${llvm_dir}/chromium.tar.xz" TLS_VERIFY ON
    EXPECTED_HASH SHA256=ff478090b3ba86c5a82b7b8d43add8007627b2b451d412f63b6e05234d131c74)
  file(ARCHIVE_EXTRACT INPUT "${llvm_dir}/chromium.tar.xz" DESTINATION "${llvm_dir}" PATTERNS bin/lld-link.exe)
else()
  # Link a private LLVM on the build host. This also keeps the Linux baseline at Ubuntu 18.04.
  if(CMAKE_HOST_APPLE)
    set(platform macosx_14_0_arm64)
    set(wheel_path e9/7a/e7e731d2f53977793f60433a7ddacb5e7b1fa0d32df928729501e93401aa)
    set(wheel_hash 6173e37544a409ab6f66d1125017a4832d01d06d6f137fd5f77c1e075be8a871)
  else()
    file(DOWNLOAD "https://github.com/rui314/mold/releases/download/v3.1.0/${mold}.tar.gz"
      "${llvm_dir}/${mold}.tar.gz" TLS_VERIFY ON
      EXPECTED_HASH SHA256=9254744b9abdc64614d3a1fdd9b651344f5e41d2519e1a17dc41ff65a37bd76d)
    file(ARCHIVE_EXTRACT INPUT "${llvm_dir}/${mold}.tar.gz" DESTINATION "${llvm_dir}"
      PATTERNS "${mold}/bin/mold" "${mold}/share/doc/mold/LICENSE")
    set(platform manylinux_2_24_x86_64.manylinux_2_28_x86_64)
    set(wheel_path 4f/72/33255d53cddad9d6f51a1ee445f1726dfd11f9c9a9b200f9e249f6c3e771)
    set(wheel_hash 72d4272b711c2358f0941080915dc45f2ba30c73564cc43d11c7cefd32e1e523)
  endif()
  set(wheel xtc_llvm_dev-${llvm_version}.2-py3-none-${platform}.whl)
  file(DOWNLOAD "https://files.pythonhosted.org/packages/${wheel_path}/${wheel}"
    "${llvm_dir}/${wheel}" TLS_VERIFY ON EXPECTED_HASH SHA256=${wheel_hash})
  file(ARCHIVE_EXTRACT INPUT "${llvm_dir}/${wheel}" DESTINATION "${llvm_dir}" PATTERNS "llvm/lib/libLLVM*.a")
  file(DOWNLOAD "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-${llvm_version}/llvm/LICENSE.TXT"
    "${llvm_dir}/LICENSE.TXT" TLS_VERIFY ON
    EXPECTED_HASH SHA256=8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee)
endif()
