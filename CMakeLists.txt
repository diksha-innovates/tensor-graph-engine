cmake_minimum_required(VERSION 3.20)
project(tensor_graph_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

option(TGE_BUILD_TESTS "Build the GoogleTest unit-test suite" ON)
option(TGE_BUILD_BENCHMARKS "Build the benchmark executables" ON)
option(ENABLE_ASAN "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(ENABLE_TSAN "Build with ThreadSanitizer" OFF)

add_library(tge_warnings INTERFACE)
target_compile_options(tge_warnings INTERFACE -Wall -Wextra -Wpedantic -Werror)

add_library(tge_sanitizers INTERFACE)
if(ENABLE_ASAN AND ENABLE_TSAN)
  message(FATAL_ERROR "ENABLE_ASAN and ENABLE_TSAN are mutually exclusive")
endif()
if(ENABLE_ASAN)
  target_compile_options(tge_sanitizers INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(tge_sanitizers INTERFACE -fsanitize=address,undefined)
endif()
if(ENABLE_TSAN)
  target_compile_options(tge_sanitizers INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(tge_sanitizers INTERFACE -fsanitize=thread)
endif()

include(FetchContent)
FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
)
FetchContent_MakeAvailable(json)

add_library(tge_core STATIC
  src/tensor.cpp
  src/ops.cpp
  src/matmul.cpp
  src/graph.cpp
  src/tensor_json.cpp
)
target_include_directories(tge_core PUBLIC include)
target_link_libraries(tge_core PUBLIC nlohmann_json::nlohmann_json)
target_link_libraries(tge_core PRIVATE tge_warnings tge_sanitizers)
target_link_libraries(tge_core PUBLIC tge_sanitizers)

add_executable(graph_runner src/main.cpp)
target_link_libraries(graph_runner PRIVATE tge_core tge_warnings)

if(TGE_BUILD_TESTS)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
  )
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(tge_tests
    tests/unit/test_tensor.cpp
    tests/unit/test_ops.cpp
    tests/unit/test_matmul.cpp
    tests/unit/test_graph.cpp
    tests/unit/test_numpy_reference.cpp
  )
  target_link_libraries(tge_tests PRIVATE tge_core gtest gtest_main tge_warnings)
  target_compile_definitions(tge_tests PRIVATE TGE_TESTDATA_DIR="${CMAKE_SOURCE_DIR}/testdata")
  include(GoogleTest)
  gtest_discover_tests(tge_tests)
endif()

if(TGE_BUILD_BENCHMARKS)
  add_executable(bench_ops benchmarks/bench_ops.cpp)
  target_link_libraries(bench_ops PRIVATE tge_core tge_warnings)

  add_executable(bench_matmul benchmarks/bench_matmul.cpp)
  target_link_libraries(bench_matmul PRIVATE tge_core tge_warnings)
endif()
