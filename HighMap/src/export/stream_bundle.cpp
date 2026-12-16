#include "highmap/export/stream_asset.hpp"
#include "streaming/workspace.hpp"
#include <vector>
namespace hmap
{
StreamExportStats export_asset_streamed_bundle(const VirtualArray          &elevation,
                                               const std::filesystem::path &output_glb,
                                               const VirtualTexture        *color,
                                               const VirtualTexture        *detail,
                                               const StreamAssetOptions    &options,
                                               float                        detail_scale,
                                               NormalMapBlendingMethod      blend)
{
  namespace fs = std::filesystem;
  const auto                  output = fs::absolute(output_glb);
  streaming_detail::Workspace workspace(output.parent_path());
  auto                        normal = output.stem().string() + "_nmap.png",
       texture = output.stem().string() + ".png";
  auto settings = options;
  settings.texture_filename.clear();
  settings.normal_filename = (workspace.path / normal).string();
  std::vector<fs::path> files;
  if (color)
  {
    settings.texture_filename = (workspace.path / texture).string();
    write_stream_color_png(*color,
                           workspace.path / texture,
                           options.flip_x,
                           options.flip_y);
    files.emplace_back(texture);
  }
  write_stream_normal_png(elevation,
                          workspace.path / normal,
                          options.flip_x,
                          options.flip_y,
                          detail,
                          detail_scale,
                          blend);
  files.emplace_back(normal);
  const auto stats = export_asset_streamed(elevation,
                                           workspace.path / output.filename(),
                                           settings);
  files.push_back(
      output.filename()); // Publish mesh last, after the images it references.
  struct Entry
  {
    fs::path name, backup;
    bool     published = false, backed_up = false;
  };
  std::vector<Entry> journal;
  journal.reserve(files.size());
  try
  {
    for (const auto &name : files)
    {
      journal.push_back(
          {name, workspace.path / ("backup-" + std::to_string(journal.size()))});
      auto      &entry = journal.back();
      const auto destination = output.parent_path() / name;
      if (fs::exists(destination))
      {
        if (!fs::is_regular_file(destination))
          throw std::runtime_error("export destination is not a regular file");
        fs::rename(destination, entry.backup);
        entry.backed_up = true;
      }
      streaming_detail::publish(workspace.path / name, destination);
      entry.published = true;
    }
  }
  catch (...)
  {
    // Preserve backups if restoration itself fails (e.g. filesystem loss).
    bool restored = true;
    for (auto it = journal.rbegin(); it != journal.rend(); ++it)
    {
      std::error_code error;
      if (it->published)
        fs::remove(output.parent_path() / it->name, error);
      if (it->backed_up)
      {
        fs::rename(it->backup, output.parent_path() / it->name, error);
        if (error)
          restored = false;
      }
    }
    if (!restored)
    {
      const auto recovery = workspace.path;
      workspace.path.clear();
      throw std::runtime_error("export publication failed; originals retained in " +
                               recovery.string());
    }
    throw;
  }
  return stats;
}
} // namespace hmap
