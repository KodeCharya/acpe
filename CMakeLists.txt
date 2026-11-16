cmake_minimum_required(VERSION 3.20)
project(acpe VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ACPE_SANITIZE "Build with ASan/UBSan" OFF)
option(ACPE_NATIVE "Compile baseline with -march=native (NOT default; changes baseline)" OFF)

set(ACPE_BUILD_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")
if(ACPE_NATIVE)
  set(ACPE_BUILD_FLAGS "${ACPE_BUILD_FLAGS} -march=native")
endif()

if(ACPE_SANITIZE)
  add_compile_options(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
  set(ACPE_BUILD_FLAGS "${ACPE_BUILD_FLAGS} -fsanitize=address,undefined")
else()
  add_compile_options(-O3 -DNDEBUG -fno-math-errno)
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter)

if(ACPE_NATIVE)
  add_compile_options(-march=native)
endif()

configure_file(cmake/acpe_build_config.h.in ${CMAKE_BINARY_DIR}/acpe_build_config.h @ONLY)

add_library(acpe STATIC
  src/common.cpp
  src/hardware.cpp
  src/threadpool.cpp
  src/kernels/matmul.cpp
  src/kernels/reduce.cpp
  src/kernels/transpose.cpp
  src/kernels/sort.cpp
  src/kernels/conv.cpp
  src/kernels/stencil.cpp
  src/kernels/copy.cpp
  src/kernels/registry.cpp
  src/bench/harness.cpp
  src/adaptive/model.cpp
  src/adaptive/selector.cpp
)
find_package(Threads REQUIRED)
target_include_directories(acpe PUBLIC src ${CMAKE_BINARY_DIR})
target_link_libraries(acpe PUBLIC Threads::Threads)

add_executable(acpe_bench src/tools/acpe_bench.cpp)
target_link_libraries(acpe_bench PRIVATE acpe)

add_executable(acpe_tests tests/test_kernels.cpp)
target_link_libraries(acpe_tests PRIVATE acpe)

add_executable(acpe_selector_tests tests/test_selector.cpp)
target_link_libraries(acpe_selector_tests PRIVATE acpe)

enable_testing()
add_test(NAME kernels COMMAND acpe_tests)
add_test(NAME selector COMMAND acpe_selector_tests)
