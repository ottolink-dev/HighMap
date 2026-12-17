#include <filesystem>
#include <fstream>
#include <iostream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <nlohmann/json.hpp>
std::filesystem::path image_file(const std::filesystem::path &directory,
                                 bool                         normal)
{
  std::filesystem::path result;
  for (const auto &entry : std::filesystem::directory_iterator(directory))
  {
    const auto &p = entry.path();
    if (p.extension() == ".png" &&
        p.filename().string().ends_with("_nmap.png") == normal)
    {
      if (!result.empty())
        throw std::runtime_error("ambiguous PNGs in " + directory.string());
      result = p;
    }
  }
  if (result.empty())
    throw std::runtime_error("missing PNG in " + directory.string());
  return result;
}
int main(int argc, char **argv)
try
{
  if (argc != 4)
    throw std::invalid_argument(
        "usage: compare_images REFERENCE_DIR STREAM_DIR OUTPUT_JSON");
  nlohmann::json result;
  bool           passed = true;
  for (const auto name : {"color", "normal"})
  {
    const auto a = cv::imread(
        image_file(argv[1], std::string(name) == "normal").string(),
        cv::IMREAD_UNCHANGED);
    const auto b = cv::imread(
        image_file(argv[2], std::string(name) == "normal").string(),
        cv::IMREAD_UNCHANGED);
    if (a.empty() || b.empty() || a.type() != CV_16UC4 ||
        b.type() != a.type() || a.size() != b.size())
      throw std::runtime_error("invalid image shape/type");
    std::uint64_t                different_channels = 0, different_pixels = 0;
    int                          maximum = 0;
    std::uint64_t                sum = 0;
    std::array<std::uint64_t, 4> by_channel{};
    for (int y = 0; y < a.rows; ++y)
    {
      const auto *aa = a.ptr<std::uint16_t>(y);
      const auto *bb = b.ptr<std::uint16_t>(y);
      for (int x = 0; x < a.cols; ++x)
      {
        bool differs = false;
        for (int c = 0; c < 4; ++c)
        {
          const int error = std::abs(int(aa[4 * x + c]) - int(bb[4 * x + c]));
          if (error)
          {
            ++different_channels;
            ++by_channel[c];
            differs = true;
          }
          maximum = std::max(maximum, error);
          sum += error;
        }
        different_pixels += differs;
      }
    }
    const int  allowance = std::string(name) == "color" ? 0 : 1;
    const bool ok = maximum <= allowance;
    passed &= ok;
    result[name] = {{"width", a.cols},
                    {"height", a.rows},
                    {"channels", std::uint64_t(a.rows) * a.cols * 4},
                    {"different_channels", different_channels},
                    {"different_pixels", different_pixels},
                    {"max_channel_error", maximum},
                    {"sum_absolute_channel_error", sum},
                    {"different_by_decoded_bgra_channel", by_channel},
                    {"pixel_exact", different_channels == 0},
                    {"allowed_channel_error", allowance},
                    {"passed", ok}};
  }
  result["passed"] = passed;
  result["reference_directory"] = std::filesystem::absolute(argv[1]).string();
  result["stream_directory"] = std::filesystem::absolute(argv[2]).string();
  std::ofstream(argv[3]) << result.dump(2) << '\n';
  std::cout << result.dump() << '\n';
  return passed ? 0 : 1;
}
catch (const std::exception &e)
{
  std::cerr << e.what() << '\n';
  return 2;
}
