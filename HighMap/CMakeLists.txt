cmake_minimum_required(VERSION 3.22)

project(
  highmap
  VERSION 0.0.1
  LANGUAGES CXX
  DESCRIPTION
    "C++ library to generate two-dimensional terrain heightmaps for software rendering or video games."
)

file(GLOB_RECURSE SOURCES ${PROJECT_SOURCE_DIR}/src/*.cpp)

if(NOT HIGHMAP_ENABLE_OPENCV)
  list(FILTER SOURCES EXCLUDE REGEX
       ".*/(opencv_wrapper|opencv_writer|stream_images|stream_bundle)\\.cpp$")
endif()

if(NOT HIGHMAP_ENABLE_LIGHTUSD)
  list(FILTER SOURCES EXCLUDE REGEX ".*/export_usd\\.cpp$")
endif()

add_library(${PROJECT_NAME} STATIC ${SOURCES})

# Canonical shared-edge decisions and finite-input validation require strict
# floating-point semantics even in the library's fast-math release builds.
set(TILED_HEIGHTMAP_SOURCES
    src/geometry/tiled_heightmap/tiled_heightmap.cpp
    src/geometry/tiled_heightmap/heightmap.cpp
    src/geometry/tiled_heightmap/triangulator.cpp)
if(MSVC)
  set_source_files_properties(${TILED_HEIGHTMAP_SOURCES}
                              PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(${TILED_HEIGHTMAP_SOURCES}
                              PROPERTIES COMPILE_OPTIONS "-fno-fast-math")
endif()
find_package(Threads REQUIRED)
target_link_libraries(${PROJECT_NAME} PUBLIC Threads::Threads)

if(HIGHMAP_ENABLE_TRACY)
  find_package(Tracy CONFIG REQUIRED)
  # Public because the tile dispatcher is instantiated by library consumers.
  target_link_libraries(${PROJECT_NAME} PUBLIC Tracy::TracyClient)
  target_compile_definitions(${PROJECT_NAME} PUBLIC HIGHMAP_ENABLE_TRACY)
endif()

target_include_directories(
  ${PROJECT_NAME}
  PUBLIC ${PROJECT_SOURCE_DIR}/include
  PRIVATE ${PROJECT_SOURCE_DIR}/include/internal)

set_target_properties(${PROJECT_NAME} PROPERTIES VERSION ${PROJECT_VERSION})

target_compile_definitions(
  ${PROJECT_NAME} INTERFACE GLM_FORCE_SWIZZLE GLM_FORCE_INLINE
                            GLM_ENABLE_EXPERIMENTAL _USE_MATH_DEFINES)

target_link_libraries(
  ${PROJECT_NAME}
  PUBLIC
    assimp::assimp
    delaunator::delaunator
    glm::glm
    GSL::gsl
    GSL::gslcblas
    dkm::dkm
    hmm::hmm
    libnpy::libnpy
    nanoflann::nanoflann
    mixbox
    NoiseLib
    terrain-descriptors
    OpenMP::OpenMP_CXX
    $<$<BOOL:${HIGHMAP_ENABLE_OPENCV}>:${OpenCV_LIBS}>
    point_sampler
    clwrapper
    ${OpenCL_LIBRARIES}
    $<$<BOOL:${HIGHMAP_ENABLE_LIGHTUSD}>:lightusd_static>
    OpenEXR::OpenEXR
    TIFF::TIFF
    nlohmann_json::nlohmann_json
    $<IF:$<TARGET_EXISTS:zstd::libzstd_shared>,zstd::libzstd_shared,zstd::libzstd_static>
  PRIVATE nn-c::nn-c)

if(HIGHMAP_ENABLE_PCH)
  message(STATUS "Precompiled Headers (PCH) enabled for target ${PROJECT_NAME}")
  target_precompile_headers(
    ${PROJECT_NAME}
    PRIVATE
    <vector>
    <string>
    <memory>
    <cmath>
    <algorithm>
    <functional>
    <map>
    <unordered_map>
    <iostream>
    <glm/glm.hpp>)
endif()

# Keep serialized-coordinate checks and the mesher's finite-value validation
# valid even when the rest of HighMap is built with fast-math.
set(STREAM_SOURCES
    src/export/stream_asset.cpp src/export/stream_images.cpp
    src/export/streaming/tiled_mesh.cpp src/export/streaming/heightmap.cpp
    src/export/streaming/triangulator.cpp)
if(MSVC)
  set_source_files_properties(${STREAM_SOURCES} PROPERTIES COMPILE_OPTIONS
                                                           /fp:precise)
  set_source_files_properties(
      src/scatter/scatter_field.cpp
      src/terrain_tri_mesh/terrain_tri_mesh.cpp
      src/world/flora/grow_forest_competition_voronoi.cpp
      src/world/flora/grow_forest_soft_core.cpp
      src/world/rocks/rock_field.cpp
      src/world/rocks/rock_simulation.cpp
      PROPERTIES COMPILE_OPTIONS /fp:precise)
else()
  set_source_files_properties(${STREAM_SOURCES} PROPERTIES COMPILE_OPTIONS
                                                           -fno-fast-math)
  set_source_files_properties(
      src/scatter/scatter_field.cpp
      src/terrain_tri_mesh/terrain_tri_mesh.cpp
      src/world/flora/grow_forest_competition_voronoi.cpp
      src/world/flora/grow_forest_soft_core.cpp
      src/world/rocks/rock_field.cpp
      src/world/rocks/rock_simulation.cpp
      PROPERTIES COMPILE_OPTIONS -fno-fast-math)
endif()
if(HIGHMAP_ENABLE_OPENCV)
  find_package(PNG REQUIRED)
  target_link_libraries(highmap PUBLIC PNG::PNG)
endif()

if(HIGHMAP_USE_PATCHED_ASSIMP)
  target_compile_definitions(highmap PRIVATE HIGHMAP_ASSIMP_INPLACE_EXPORT)
endif()
