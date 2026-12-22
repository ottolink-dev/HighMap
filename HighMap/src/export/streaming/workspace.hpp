#pragma once
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
namespace hmap::streaming_detail
{
struct Workspace
{
  std::filesystem::path path;
  explicit Workspace(const std::filesystem::path &parent)
  {
    std::random_device random;
    for (unsigned attempt = 0; attempt < 64; ++attempt)
    {
      auto candidate = parent / (".highmap-stream-" + std::to_string(random()) +
                                 "-" + std::to_string(random()));
      std::error_code error;
      if (std::filesystem::create_directory(candidate, error))
      {
        path = candidate;
        return;
      }
      if (error && error != std::errc::file_exists)
        throw std::filesystem::filesystem_error("create export workspace",
                                                candidate,
                                                error);
    }
    throw std::runtime_error("cannot create unique export workspace");
  }
  Workspace(const Workspace &) = delete;
  Workspace &operator=(const Workspace &) = delete;
  ~Workspace()
  {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};
inline void publish(const std::filesystem::path &from,
                    const std::filesystem::path &to)
{
#ifdef _WIN32
  if (!MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING))
    throw std::filesystem::filesystem_error(
        "publish export",
        from,
        to,
        std::error_code(GetLastError(), std::system_category()));
#else
  std::filesystem::rename(from, to);
#endif
}
} // namespace hmap::streaming_detail
