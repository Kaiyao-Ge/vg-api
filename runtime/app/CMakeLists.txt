cmake_minimum_required(VERSION 3.25)
project(vg_application LANGUAGES C CXX)
add_subdirectory(../.. vg EXCLUDE_FROM_ALL)
add_executable(application main.cpp ${VG_NATIVE_SOURCES})
target_link_libraries(application PRIVATE vg_runtime)
target_include_directories(application PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
if(VG_TARGET STREQUAL "vulkan")
  target_include_directories(application SYSTEM PRIVATE "${GLM_INCLUDE_DIR}")
endif()
if(MINGW)
  get_filename_component(bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
  list(APPEND CMAKE_PREFIX_PATH "${bin}/..")
  target_link_options(application PRIVATE -municode -static)
endif()
if(VG_PNG)
  find_package(PNG REQUIRED)
  target_link_libraries(application PRIVATE PNG::PNG)
  target_compile_definitions(application PRIVATE VG_PNG)
endif()
if(WIN32 AND VG_PNG)
  # Some MinGW .a files are import libraries even under -static. Bundle
  # their transitive DLLs, leaving the system loader and drivers to Windows.
  install(TARGETS application
    RUNTIME_DEPENDENCIES
      PRE_INCLUDE_REGEXES "^([Ll]ib)?[Pp][Nn][Gg]" "^([Ll]ib)?[Zz](lib|[0-9.])"
      PRE_EXCLUDE_REGEXES ".*"
      DIRECTORIES "${bin}"
    RUNTIME DESTINATION .)
endif()
if(MSVC)
  target_compile_options(application PRIVATE /W4 /utf-8)
else()
  target_compile_options(application PRIVATE -Wall -Wextra -Wpedantic)
endif()
