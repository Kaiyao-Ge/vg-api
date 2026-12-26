cmake_minimum_required(VERSION 3.25)
project(vg_compiler LANGUAGES CXX)
# A library until the compiler can replace the one in Python.
file(GLOB sources CONFIGURE_DEPENDS *.cpp)
add_library(compiler STATIC ${sources})
target_compile_features(compiler PUBLIC cxx_std_20)
target_compile_options(compiler PUBLIC -Wall -Wextra -Wpedantic)
target_compile_definitions(compiler PUBLIC _GLIBCXX_ASSERTIONS)
# Compares this compiler with the records of tests/corpus.py.
add_executable(port ../tests/port.cpp)
target_link_libraries(port PRIVATE compiler)
