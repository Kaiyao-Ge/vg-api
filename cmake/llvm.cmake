# Run with cmake -P before configuring VG. CMake reuses downloads that match their hashes.
cmake_minimum_required(VERSION 3.25)
set(llvm_version 22.1.8)
set(llvm_dir "${CMAKE_CURRENT_LIST_DIR}/../build/llvm/${llvm_version}")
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
else()
  # Link the static libraries on the build host so the release can target Ubuntu 18.04.
  set(wheel xtc_llvm_dev-${llvm_version}.2-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl)
  file(DOWNLOAD
    "https://files.pythonhosted.org/packages/4f/72/33255d53cddad9d6f51a1ee445f1726dfd11f9c9a9b200f9e249f6c3e771/${wheel}"
    "${llvm_dir}/${wheel}" TLS_VERIFY ON
    EXPECTED_HASH SHA256=72d4272b711c2358f0941080915dc45f2ba30c73564cc43d11c7cefd32e1e523)
  file(ARCHIVE_EXTRACT INPUT "${llvm_dir}/${wheel}" DESTINATION "${llvm_dir}" PATTERNS "llvm/lib/libLLVM*.a")
  file(DOWNLOAD "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-${llvm_version}/llvm/LICENSE.TXT"
    "${llvm_dir}/LICENSE.TXT" TLS_VERIFY ON
    EXPECTED_HASH SHA256=8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee)
endif()
