add_executable(export_memory_probe probe.cpp)
target_link_libraries(export_memory_probe PRIVATE highmap)
# Snapshot comparisons must retain IEEE finite/NaN behavior.
if(MSVC)
  target_compile_options(export_memory_probe PRIVATE /fp:precise)
else()
  target_compile_options(export_memory_probe PRIVATE -fno-fast-math)
endif()
