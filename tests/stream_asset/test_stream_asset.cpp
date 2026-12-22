#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "highmap/export/stream_asset.hpp"
#include "highmap/gradient.hpp"
#include "highmap/transform.hpp"
#include "highmap/virtual_array/virtual_texture.hpp"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
namespace fs = std::filesystem;
void check(bool ok, const std::string &message)
{
  if (!ok) throw std::runtime_error(message);
}
std::string contents(const fs::path &path)
{
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
void verify_surface(const fs::path                 &file,
                    const hmap::Array              &height,
                    const hmap::StreamAssetOptions &o)
{
  Assimp::Importer importer;
  const auto      *scene = importer.ReadFile(file.string(), 0);
  check(scene && scene->mNumMeshes == 1, "invalid GLB scene");
  const auto  &m = *scene->mMeshes[0];
  const int    w = height.shape.x, h = height.shape.y;
  const double ex = o.fit_boundaries ? 1. : 1. - 1. / w,
               ey = o.fit_boundaries ? 1. : 1. - 1. / h;
  struct Point
  {
    double x, y, z;
  };
  std::vector<Point>                      p;
  std::map<std::pair<int, int>, unsigned> unique;
  for (unsigned i = 0; i < m.mNumVertices; ++i)
  {
    const auto v = m.mVertices[i];
    p.push_back({v.z / ex * (w - 1),
                 (ey - v.x) / ey * (h - 1),
                 v.y / o.elevation_scale});
    const auto &q = p.back();
    const int   x = std::lround(q.x), y = std::lround(q.y);
    check(unique.emplace(std::make_pair(x, y), i).second,
          "duplicate vertex at a shared seam");
    check(x >= 0 && x < w && y >= 0 && y < h, "vertex outside domain");
  }
  std::vector<bool>                                 covered(std::size_t(w) * h);
  std::map<std::pair<unsigned, unsigned>, unsigned> edges;
  double                                            worst = 0;
  for (unsigned i = 0; i < m.mNumFaces; ++i)
  {
    const auto &f = m.mFaces[i];
    check(f.mNumIndices == 3, "non-triangle");
    const auto a = p.at(f.mIndices[0]), b = p.at(f.mIndices[1]),
               c = p.at(f.mIndices[2]);
    for (int e = 0; e < 3; ++e)
      ++edges[std::minmax(f.mIndices[e], f.mIndices[(e + 1) % 3])];
    const double d = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
    check(d != 0, "degenerate triangle");
    const int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x})))),
              x1 = std::min(w - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
    const int y0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y})))),
              y1 = std::min(h - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x)
      {
        const double wa = ((b.y - c.y) * (x - c.x) + (c.x - b.x) * (y - c.y)) /
                          d;
        const double wb = ((c.y - a.y) * (x - c.x) + (a.x - c.x) * (y - c.y)) /
                          d,
                     wc = 1 - wa - wb;
        if (wa < -1e-10 || wb < -1e-10 || wc < -1e-10) continue;
        covered[std::size_t(y) * w + x] = true;
        const double expected = height(o.flip_x ? w - 1 - x : x,
                                       o.flip_y ? h - 1 - y : y);
        worst = std::max(worst,
                         std::abs(wa * a.z + wb * b.z + wc * c.z - expected));
      }
  }
  for (const auto &[edge, n] : edges)
  {
    const auto a = p[edge.first], b = p[edge.second];
    const int  ax = std::lround(a.x), ay = std::lround(a.y),
              bx = std::lround(b.x), by = std::lround(b.y);
    const bool outer = (ax == 0 && bx == 0) || (ay == 0 && by == 0) ||
                       (ax == w - 1 && bx == w - 1) ||
                       (ay == h - 1 && by == h - 1);
    check(n == (outer ? 1u : 2u), "non-welded or nonmanifold seam");
  }
  check(std::all_of(covered.begin(), covered.end(), [](bool b) { return b; }),
        "uncovered source sample");
  check(worst <= o.epsilon + 2e-6, "serialized height error exceeded");
}
int main()
{
  const auto root = fs::temp_directory_path() /
                    ("highmap-stream-tests-" +
                     std::to_string(std::random_device{}()));
  fs::create_directory(root);
  unsigned passed = 0, failed = 0;
  auto     test = [&](const std::string &name, auto fn)
  {
    try
    {
      fn();
      ++passed;
      std::cout << "PASS " << name << '\n';
    }
    catch (const std::exception &e)
    {
      ++failed;
      std::cerr << "FAIL " << name << ": " << e.what() << '\n';
    }
  };
  const hmap::ComputeMode cm{hmap::VA_SEQUENTIAL, true, 1};
  for (auto shape : {glm::ivec2(73, 49),
                     glm::ivec2(49, 73),
                     glm::ivec2(2, 2),
                     glm::ivec2(129, 131)})
    for (bool fit : {false, true})
      for (bool fx : {false, true})
        for (bool fy : {false, true})
        {
          const auto name = std::to_string(shape.x) + "x" +
                            std::to_string(shape.y) + std::to_string(fit) +
                            std::to_string(fx) + std::to_string(fy);
          test(name,
               [&]
               {
                 hmap::Array a(shape);
                 for (int y = 0; y < shape.y; ++y)
                   for (int x = 0; x < shape.x; ++x)
                     a(x, y) = float(.4 + .2 * std::sin(x * .31 + y * .19));
                 hmap::VirtualArray va(shape,
                                       {16, 13},
                                       2,
                                       hmap::VA_DISK_LRU_STREAM);
                 va.from_array(a, cm);
                 va.trim_storage();
                 hmap::StreamAssetOptions o;
                 o.tile_cells = 32;
                 o.fit_boundaries = fit;
                 o.flip_x = fx;
                 o.flip_y = fy;
                 o.elevation_scale = .375f;
                 const auto stats = hmap::export_asset_streamed(
                     va,
                     root / (name + ".glb"),
                     o);
                 check(stats.peak_pinned_source_tiles <= 4, "source pin bound");
                 verify_surface(root / (name + ".glb"), a, o);
                 va.trim_storage();
                 check(va.live_tile_count() == 0, "leaked source pin");
               });
        }
  for (bool fx : {false, true})
    for (bool fy : {false, true})
      for (auto blend : {hmap::NMAP_LINEAR,
                         hmap::NMAP_DERIVATIVE,
                         hmap::NMAP_UDN,
                         hmap::NMAP_UNITY,
                         hmap::NMAP_WHITEOUT})
      {
        const auto name = "images" + std::to_string(fx) + std::to_string(fy) +
                          std::to_string(int(blend));
        test(name,
             [&]
             {
               glm::ivec2    shape(137, 271);
               hmap::Array   a(shape);
               hmap::Texture color(shape, 4), detail(shape, 4);
               for (int y = 0; y < shape.y; ++y)
                 for (int x = 0; x < shape.x; ++x)
                 {
                   a(x, y) = float(.4 + .1 * std::sin(x * .31 + y * .19));
                   color(x, y, 0) = float(x) / shape.x;
                   color(x, y, 1) = float(y) / shape.y;
                   color(x, y, 2) = a(x, y);
                   color(x, y, 3) = 1;
                   detail(x, y, 0) = .5f + .08f * std::sin(x * .11f + y * .07f);
                   detail(x, y, 1) = .5f + .08f * std::cos(x * .13f - y * .09f);
                   detail(x, y, 2) = 1;
                   detail(x, y, 3) = 1;
                 }
               hmap::VirtualArray va(shape,
                                     {16, 13},
                                     2,
                                     hmap::VA_DISK_LRU_STREAM);
               va.from_array(a, cm);
               hmap::VirtualTexture vc(shape,
                                       {16, 13},
                                       2,
                                       4,
                                       hmap::VA_DISK_LRU_STREAM),
                   vd(shape, {16, 13}, 2, 4, hmap::VA_DISK_LRU_STREAM);
               vc.from_arrays({&color[0], &color[1], &color[2], &color[3]}, cm);
               vd.from_arrays({&detail[0], &detail[1], &detail[2], &detail[3]},
                              cm);
               hmap::write_stream_color_png(vc, root / "color.png", fx, fy);
               hmap::write_stream_normal_png(va,
                                             root / "normal.png",
                                             fx,
                                             fy,
                                             &vd,
                                             .7f,
                                             blend);
               if (fx)
               {
                 hmap::flip_lr(a);
                 hmap::flip_lr(color);
                 hmap::flip_lr(detail);
               }
               if (fy)
               {
                 hmap::flip_ud(a);
                 hmap::flip_ud(color);
                 hmap::flip_ud(detail);
               }
               color.to_png((root / "ref-color.png").string(), CV_16U);
               auto normal = hmap::mix_normal_map(hmap::normal_map(a),
                                                  detail,
                                                  .7f,
                                                  blend);
               normal.to_png((root / "ref-normal.png").string(), CV_16U);
               for (auto kind : {"color", "normal"})
               {
                 auto actual = cv::imread(
                     (root / (std::string(kind) + ".png")).string(),
                     cv::IMREAD_UNCHANGED);
                 auto expected = cv::imread(
                     (root / (std::string("ref-") + kind + ".png")).string(),
                     cv::IMREAD_UNCHANGED);
                 check(actual.size() == expected.size() &&
                           actual.type() == expected.type(),
                       "image dimensions/type");
                 check(cv::norm(actual, expected, cv::NORM_INF) <=
                           (std::string(kind) == "color" ? 0 : 1),
                       "decoded image difference");
               }
             });
      }
  test("bundle rollback",
       [&]
       {
         auto dir = root / "rollback";
         fs::create_directory(dir);
         fs::create_directory(dir / "asset.glb");
         std::ofstream(dir / "asset_nmap.png") << "original-normal";
         hmap::Array        a({33, 33}, .5f);
         hmap::VirtualArray va({33, 33}, {16, 16}, 0, hmap::VA_DISK_LRU_STREAM);
         va.from_array(a, cm);
         bool caught = false;
         try
         {
           hmap::export_asset_streamed_bundle(va,
                                              dir / "asset.glb",
                                              nullptr,
                                              nullptr);
         }
         catch (...)
         {
           caught = true;
         }
         check(caught, "directory destination accepted");
         check(contents(dir / "asset_nmap.png") == "original-normal",
               "normal not restored");
         for (const auto &p : fs::directory_iterator(dir))
           check(p.path().filename() == "asset.glb" ||
                     p.path().filename() == "asset_nmap.png",
                 "temporary files leaked");
       });
  test("failed mesh preserves output",
       [&]
       {
         hmap::Array a({33, 33}, .5f);
         a(32, 32) = 2;
         hmap::VirtualArray va({33, 33}, {16, 16}, 0, hmap::VA_DISK_LRU_STREAM);
         va.from_array(a, cm);
         std::ofstream(root / "preserve.glb") << "original";
         bool caught = false;
         try
         {
           hmap::export_asset_streamed(va, root / "preserve.glb");
         }
         catch (...)
         {
           caught = true;
         }
         check(caught && contents(root / "preserve.glb") == "original",
               "failed export replaced output");
         va.trim_storage();
         check(va.live_tile_count() == 0, "failure leaked pins");
       });
  std::cout << passed << " passed, " << failed << " failed; artifacts: " << root
            << '\n';
  if (!failed) fs::remove_all(root);
  return failed ? 1 : 0;
}
