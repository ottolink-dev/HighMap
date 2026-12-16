project(highmap_tests)

include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/heads/main.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_MakeAvailable(googletest)

file(GLOB TEST_SOURCES src/*.cpp)

add_executable(${PROJECT_NAME} ${TEST_SOURCES})

if(MSVC)
  set_source_files_properties(src/test_tiled_heightmap.cpp
                              PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(src/test_tiled_heightmap.cpp
                              PROPERTIES COMPILE_OPTIONS "-fno-fast-math")
endif()

target_link_libraries(${PROJECT_NAME}
  PRIVATE
    GTest::gtest
    GTest::gtest_main
    highmap
)
