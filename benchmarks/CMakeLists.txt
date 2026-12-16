project(highmap_benchmarks)

include(FetchContent)

FetchContent_Declare(
  benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.8.3
)

# disable benchmark's own tests
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(benchmark)

file(GLOB TEST_SOURCES src/*.cpp)

add_executable(${PROJECT_NAME} ${TEST_SOURCES})

target_link_libraries(${PROJECT_NAME}
  PRIVATE
    benchmark::benchmark
    highmap
)

# Fresh-process working-memory probe; reads Linux /proc/self/status for RSS.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(highmap_tiled_memory tiled_heightmap_memory.cpp)
  target_link_libraries(highmap_tiled_memory PRIVATE highmap)
endif()
