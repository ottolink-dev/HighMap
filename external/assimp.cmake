# ExportInPlace and compact vertex joining are carried as a local source patch
# until available in an upstream Assimp release. System Assimp remains available
# for packagers that cannot carry the patch (without these savings).
option(HIGHMAP_USE_PATCHED_ASSIMP
       "Build pinned Assimp with export memory fixes" ON)
if(NOT HIGHMAP_USE_PATCHED_ASSIMP)
  find_package(assimp REQUIRED)
  return()
endif()

include(FetchContent)
find_package(Git REQUIRED)
FetchContent_Declare(
  highmap_assimp
  URL https://codeload.github.com/assimp/assimp/tar.gz/392a658f9c271be965271f45e7521a1b80ea4392
  URL_HASH
    SHA256=448f007b0fd0be3dedd106269e5eb10f6a9a6385836bf53ac3a02c7cc29bc1f1
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
# Populate explicitly so offline source overrides receive the same checked patch
# as downloaded sources. All source copies must be writable.
FetchContent_GetProperties(highmap_assimp)
if(NOT highmap_assimp_POPULATED)
  if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
  endif()
  FetchContent_Populate(highmap_assimp)
endif()
set(_patch "${CMAKE_CURRENT_LIST_DIR}/patches/assimp-6.0.5-export-memory.patch")
# A fetched tarball has no .git. Prevent git apply from discovering HighMap's
# parent repository and silently treating all Assimp paths as out of scope.
get_filename_component(_assimp_parent "${highmap_assimp_SOURCE_DIR}" DIRECTORY)
set(_git_apply
    "${CMAKE_COMMAND}"
    -E
    env
    "GIT_CEILING_DIRECTORIES=${_assimp_parent}"
    "${GIT_EXECUTABLE}"
    apply
    --ignore-whitespace)

execute_process(
  COMMAND ${_git_apply} --reverse --check "${_patch}"
  WORKING_DIRECTORY "${highmap_assimp_SOURCE_DIR}"
  RESULT_VARIABLE _already
  OUTPUT_QUIET ERROR_QUIET)
if(NOT _already EQUAL 0)
  execute_process(
    COMMAND ${_git_apply} --check "${_patch}"
    WORKING_DIRECTORY "${highmap_assimp_SOURCE_DIR}"
    RESULT_VARIABLE _check
    ERROR_VARIABLE _error)
  if(NOT _check EQUAL 0)
    message(FATAL_ERROR "Pinned Assimp export patch does not apply: ${_error}")
  endif()
  execute_process(
    COMMAND ${_git_apply} "${_patch}"
    WORKING_DIRECTORY "${highmap_assimp_SOURCE_DIR}"
    RESULT_VARIABLE _apply)
  if(NOT _apply EQUAL 0)
    message(FATAL_ERROR "Failed to apply Assimp export patch")
  endif()
endif()

# Scope Assimp's options locally so they do not change its parent's libraries.
function(highmap_add_assimp)
  set(BUILD_SHARED_LIBS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(ASSIMP_BUILD_TESTS
      OFF
      CACHE BOOL "" FORCE)
  set(ASSIMP_BUILD_ASSIMP_TOOLS
      OFF
      CACHE BOOL "" FORCE)
  set(ASSIMP_INSTALL
      OFF
      CACHE BOOL "" FORCE)
  set(ASSIMP_WARNINGS_AS_ERRORS
      OFF
      CACHE BOOL "" FORCE)
  set(ASSIMP_BUILD_ZLIB
      ON
      CACHE BOOL "" FORCE)
  set(ASSIMP_BUILD_MINIZIP ON)
  add_subdirectory("${highmap_assimp_SOURCE_DIR}"
                   "${highmap_assimp_BINARY_DIR}")
  set_target_properties(assimp PROPERTIES POSITION_INDEPENDENT_CODE ON)
  # HighMap's directory-wide fast-math flags must not reach Assimp: its
  # serializers rely on IEEE finite/NaN checks (including RapidJSON writers).
  if(MSVC)
    target_compile_options(assimp PRIVATE /fp:precise)
  else()
    target_compile_options(assimp PRIVATE -fno-fast-math)
  endif()
endfunction()
highmap_add_assimp()
