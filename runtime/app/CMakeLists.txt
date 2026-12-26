cmake_minimum_required(VERSION 3.25)
project(vg_application LANGUAGES C CXX)
add_subdirectory(../.. vg EXCLUDE_FROM_ALL)
if(MINGW)
  get_filename_component(bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
  list(APPEND CMAKE_PREFIX_PATH "${bin}/..")
endif()
# One launcher per target runs every program that the compiler writes as an object file.
add_executable(application main.cpp ../../lib/system.cpp ../../lib/input.cpp ../../lib/image.cpp)
target_link_libraries(application PRIVATE vg_runtime)
target_include_directories(application PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(application PRIVATE ${CMAKE_DL_LIBS})
if(MINGW)
  target_link_options(application PRIVATE -municode -static)
endif()
find_package(PNG REQUIRED)
target_link_libraries(application PRIVATE PNG::PNG)
if(WIN32)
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
