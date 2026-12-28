cmake_minimum_required(VERSION 3.25)
project(vg VERSION 0.1.1 LANGUAGES CXX)
set(VG_TARGET "vulkan" CACHE STRING "Where the gpu functions of a C++ project run (vulkan or native)")

function(vg_options target)
  target_compile_features(${target} PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /utf-8)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(MINGW)
    target_link_options(${target} PRIVATE -static)
  endif()
endfunction()

# One runtime for each place where gpu functions can run.
add_library(vg_native OBJECT EXCLUDE_FROM_ALL runtime/compute.cpp)
target_compile_definitions(vg_native PUBLIC VG_COMPUTE)
set(runtimes native)
# The headers are enough. The launcher loads Vulkan when it opens a device.
find_path(Vulkan_INCLUDE_DIR vulkan/vulkan.hpp HINTS "$ENV{VULKAN_SDK}/Include")
if(Vulkan_INCLUDE_DIR)
  add_library(vg_vulkan OBJECT EXCLUDE_FROM_ALL runtime/render.cpp)
  target_include_directories(vg_vulkan SYSTEM PUBLIC "${Vulkan_INCLUDE_DIR}")
  target_link_libraries(vg_vulkan PUBLIC ${CMAKE_DL_LIBS})
  list(APPEND runtimes vulkan)
endif()
foreach(target ${runtimes})
  target_sources(vg_${target} PRIVATE runtime/aot.cpp runtime/native.cpp)
  target_include_directories(vg_${target} PUBLIC runtime)
  target_compile_features(vg_${target} PUBLIC cxx_std_20)
  vg_options(vg_${target})
endforeach()

# An external C++ executable owns main(). Only the selected VG functions are public.
function(vg_add_module target source)
  set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  find_program(VG_COMPILER vg PATHS "${root}/build/vg" NO_DEFAULT_PATH REQUIRED)
  if(NOT TARGET vg_${VG_TARGET})
    message(FATAL_ERROR "VG_TARGET is native, or vulkan if its SDK is installed")
  endif()
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${target}.vg")
  get_filename_component(source "${source}" ABSOLUTE)
  set(outputs "${out}/vg_module.hpp" "${out}/vg_native.h" "${out}/app.o")
  if(VG_TARGET STREQUAL "vulkan")
    list(APPEND outputs "${out}/plan.txt" "${out}/globals.bin" "${out}/meshes.bin")
  endif()
  add_custom_command(OUTPUT ${outputs}
    COMMAND "${VG_COMPILER}" module "${source}" --target "${VG_TARGET}" --export ${ARGN} --out "${out}"
    DEPENDS "${source}" "${VG_COMPILER}" DEPFILE "${out}/module.d" VERBATIM)
  target_sources(${target} PRIVATE "${out}/vg_module.hpp")
  target_include_directories(${target} PRIVATE "${out}")
  target_link_libraries(${target} PRIVATE vg_${VG_TARGET})
  if(MINGW)
    target_link_options(${target} PRIVATE -static)
  endif()
endfunction()

if(NOT PROJECT_IS_TOP_LEVEL)
  return()
endif()

# The compiler, the launchers and the samples. `cmake --build FOLDER --target install` puts them into build/vg.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set_property(CACHE CMAKE_INSTALL_PREFIX PROPERTY VALUE "${PROJECT_SOURCE_DIR}/build")
endif()
file(GLOB sources CONFIGURE_DEPENDS compiler/*.cpp)
list(REMOVE_ITEM sources "${PROJECT_SOURCE_DIR}/compiler/main.cpp")
add_library(compiler STATIC ${sources})
target_compile_definitions(compiler PUBLIC _GLIBCXX_ASSERTIONS PRIVATE VG_VERSION="${PROJECT_VERSION}")
find_package(Threads REQUIRED)
target_link_libraries(compiler PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
add_executable(vg compiler/main.cpp)
target_link_libraries(vg PRIVATE compiler)
vg_options(compiler)
vg_options(vg)
if(MINGW)
  target_link_options(vg PRIVATE -municode)
endif()
install(TARGETS vg DESTINATION vg)

include(cmake/llvm.cmake)
if(WIN32)
  set(llvm_input "${llvm_dir}/runtimes/win-x64/native/LLVM-C.dll")
else()
  set(llvm_input "${llvm_dir}/llvm/lib/libLLVMPasses.a")
endif()
if(NOT EXISTS "${llvm_input}" OR NOT EXISTS "${llvm_dir}/LICENSE.TXT")
  message(FATAL_ERROR "LLVM is missing: cmake -P cmake/llvm.cmake")
endif()
if(WIN32)
  set(llvm "${CMAKE_CURRENT_BINARY_DIR}/llvm/LLVM-C.dll")
  add_custom_command(OUTPUT "${llvm}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/llvm"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${llvm_input}" "${llvm}"
    DEPENDS "${llvm_input}" VERBATIM)
else()
  # Pull in the C API and the x86 backend without linking the compiler itself to LLVM.
  file(GLOB archives "${llvm_dir}/llvm/lib/libLLVM*.a")
  set(llvm "${CMAKE_CURRENT_BINARY_DIR}/llvm/libLLVM.so")
  add_custom_command(OUTPUT "${llvm}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/llvm"
    COMMAND "${CMAKE_CXX_COMPILER}" -shared -s -static-libstdc++ -static-libgcc -Wl,--no-undefined
      -Wl,-u,LLVMInitializeX86TargetInfo,-u,LLVMInitializeX86Target,-u,LLVMInitializeX86TargetMC,-u,LLVMInitializeX86AsmPrinter
      -Wl,-u,LLVMContextCreate,-u,LLVMGetErrorMessage,-u,LLVMVerifyModule,-u,LLVMParseIRInContext2
      -Wl,-u,LLVMRunPasses,-u,LLVMCreateTargetMachine
      -Wl,--start-group ${archives} -Wl,--end-group -ldl -lpthread -lm -lrt -o "${llvm}"
    DEPENDS ${archives} VERBATIM)
endif()
add_custom_target(llvm_library DEPENDS "${llvm}")
add_dependencies(compiler llvm_library)
install(FILES "${llvm}" DESTINATION vg/llvm)

if(MINGW)
  get_filename_component(bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
  list(APPEND CMAKE_PREFIX_PATH "${bin}/..")
endif()
find_package(PNG REQUIRED)
# The launchers check their C++ functions against the declarations in lib/.
set(services "${CMAKE_CURRENT_BINARY_DIR}/services.vg")
file(GLOB service_inputs CONFIGURE_DEPENDS lib/*.vg)
set(service_files "${services}/vg_native.h" "${services}/vg_native.def")
add_custom_command(OUTPUT ${service_files}
  COMMAND vg emit "${PROJECT_SOURCE_DIR}/runtime/app/services.vg" --abi --out "${services}"
  DEPENDS vg runtime/app/services.vg ${service_inputs} VERBATIM)
add_custom_target(vg_services DEPENDS ${service_files})
function(add_launcher target runtime)
  add_executable(${target} ${ARGN} runtime/app/launcher.cpp lib/system.cpp lib/input.cpp lib/image.cpp)
  add_dependencies(${target} vg_services)
  target_include_directories(${target} PRIVATE "${services}")
  target_link_libraries(${target} PRIVATE vg_${runtime} PNG::PNG ${CMAKE_DL_LIBS})
  vg_options(${target})
endfunction()
# One launcher for each target runs every program that the compiler writes as an object file.
foreach(target ${runtimes})
  add_launcher(${target} ${target} runtime/app/main.cpp)
  if(MINGW)
    target_link_options(${target} PRIVATE -municode)
  endif()
endforeach()
if(WIN32)
  # Some MinGW .a files are import libraries even under -static. Bundle
  # their transitive DLLs, leaving the libraries of the system to Windows.
  install(TARGETS ${runtimes}
    RUNTIME_DEPENDENCIES
      PRE_INCLUDE_REGEXES "^([Ll]ib)?[Pp][Nn][Gg]" "^([Ll]ib)?[Zz](lib|[-0-9.])"
      PRE_EXCLUDE_REGEXES ".*"
      DIRECTORIES "${bin}"
    RUNTIME DESTINATION vg/launchers)
else()
  install(TARGETS ${runtimes} DESTINATION vg/launchers)
endif()

if(TARGET vulkan)
  # Bake the sample once. The renderer has no dependency on its geometry or vertex type.
  find_path(GLM_INCLUDE_DIR glm/glm.hpp HINTS "$ENV{VULKAN_SDK}/Include" REQUIRED)
  add_executable(make_courtyard assets/courtyard.cpp)
  target_include_directories(make_courtyard SYSTEM PRIVATE "${GLM_INCLUDE_DIR}")
  target_include_directories(make_courtyard PRIVATE runtime)
  vg_options(make_courtyard)
  add_custom_command(OUTPUT courtyard.bin COMMAND make_courtyard courtyard.bin DEPENDS make_courtyard VERBATIM)
  add_custom_target(samples ALL DEPENDS courtyard.bin)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/courtyard.bin" DESTINATION vg/samples)
endif()

# tests/tools.py starts these beside the programs that they stand for, so that they find the same files.
add_executable(serve_compiler EXCLUDE_FROM_ALL tests/serve/compile.cpp)
target_link_libraries(serve_compiler PRIVATE compiler)
vg_options(serve_compiler)
set_target_properties(serve_compiler PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_INSTALL_PREFIX}/vg")
add_custom_target(serve DEPENDS serve_compiler)
if(TARGET vulkan)
  add_launcher(serve_vulkan vulkan EXCLUDE_FROM_ALL tests/serve/run.cpp)
  set_target_properties(serve_vulkan PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_INSTALL_PREFIX}/vg/launchers")
  add_dependencies(serve serve_vulkan)
endif()

# The C++ programs of the tests link the runtimes above. Their modules come from the compiler of this build.
set(VG_COMPILER "$<TARGET_FILE:vg>")
add_subdirectory(tests/hosts EXCLUDE_FROM_ALL)

# Everything that a user needs: cmake --install FOLDER --prefix dist --component package, after the same without it.
install(DIRECTORY lib DESTINATION vg COMPONENT package EXCLUDE_FROM_ALL)
install(DIRECTORY examples docs assets DESTINATION vg COMPONENT package EXCLUDE_FROM_ALL
  PATTERN "*.cpp" EXCLUDE PATTERN CMakeLists.txt EXCLUDE PATTERN site EXCLUDE)
install(FILES README.md README.zh-CN.md LICENSE DESTINATION vg COMPONENT package EXCLUDE_FROM_ALL)
install(FILES runtime/extern.c DESTINATION vg/runtime COMPONENT package EXCLUDE_FROM_ALL)
install(FILES "${llvm_dir}/LICENSE.TXT" DESTINATION vg/llvm/licenses COMPONENT package EXCLUDE_FROM_ALL)

# The documentation as pages with a search field, in build/docs.
find_program(DOXYGEN doxygen)
find_package(Python3 COMPONENTS Interpreter)
if(DOXYGEN AND Python3_FOUND)
  add_custom_target(docs COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/docs/site/build.py" "${DOXYGEN}" VERBATIM)
endif()
