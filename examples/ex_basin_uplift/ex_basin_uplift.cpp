#include <cstdint>
#include <iostream>

#include "highmap.hpp"

static hmap::Array colorize_ids(const hmap::Array &ids, std::uint32_t seed)
{
  hmap::Array out(ids.shape);

  for (size_t i = 0; i < ids.vector.size(); ++i)
  {
    const uint32_t id = static_cast<uint32_t>(ids.vector[i]);
    out.vector[i] = hmap::hash01(id, seed);
  }

  return out;
}

int main(void)
{
  const glm::ivec2    shape = {256, 256};
  const glm::vec2     kw = {4.f, 4.f};
  const std::uint32_t seed = 1;

  // --- Base terrain and optional warp noise for scarps

  hmap::Array z0 = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  hmap::remap(z0);

  const float warp_amp = 0.015f;
  hmap::Array dx = warp_amp * hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                              shape,
                                              2.f * kw,
                                              seed + 10u);
  hmap::Array dy = warp_amp * hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                              shape,
                                              2.f * kw,
                                              seed + 20u);

  // --- 1. Ridge-aligned basin uplift (+z)

  hmap::Array uplift_ridge;
  hmap::Array ids_ridge;

  const hmap::Array z_ridge = hmap::basin_uplift(z0,
                                                 0.14f,
                                                 seed,
                                                 8,
                                                 4,
                                                 0.f,
                                                 0.25f,
                                                 false,
                                                 false,
                                                 nullptr,
                                                 nullptr,
                                                 &uplift_ridge,
                                                 &ids_ridge);

  // --- 2. Tilted fault blocks + warped scarps (+z)

  hmap::Array uplift_tilted;
  hmap::Array ids_tilted;

  const hmap::Array z_tilted = hmap::basin_uplift(z0,
                                                  0.14f,
                                                  seed,
                                                  8,
                                                  3,
                                                  0.08f,
                                                  0.25f,
                                                  false,
                                                  false,
                                                  &dx,
                                                  &dy,
                                                  &uplift_tilted,
                                                  &ids_tilted);

  // --- 3. Valley-aligned basin uplift (-z)

  hmap::Array uplift_valley;
  hmap::Array ids_valley;

  const hmap::Array z_valley = hmap::basin_uplift(z0,
                                                  0.14f,
                                                  seed,
                                                  8,
                                                  3,
                                                  0.08f,
                                                  0.25f,
                                                  true,
                                                  false,
                                                  &dx,
                                                  &dy,
                                                  &uplift_valley,
                                                  &ids_valley);

  // --- Summary stats

  std::cout << "ridge  basins: " << (int(ids_ridge.max()) + 1) << ", uplift=["
            << uplift_ridge.min() << ", " << uplift_ridge.max() << "]\n";
  std::cout << "tilted basins: " << (int(ids_tilted.max()) + 1) << ", uplift=["
            << uplift_tilted.min() << ", " << uplift_tilted.max() << "]\n";
  std::cout << "valley basins: " << (int(ids_valley.max()) + 1) << ", uplift=["
            << uplift_valley.min() << ", " << uplift_valley.max() << "]\n";

  // --- Export comparison banners

  hmap::export_banner_png("ex_basin_uplift.png",
                          {z0, z_ridge, z_tilted, z_valley},
                          hmap::Cmap::TERRAIN,
                          true);

  hmap::export_banner_png("ex_basin_uplift_ids.png",
                          {colorize_ids(ids_ridge, seed + 303u),
                           colorize_ids(ids_tilted, seed + 303u),
                           colorize_ids(ids_valley, seed + 303u)},
                          hmap::Cmap::NIPY_SPECTRAL,
                          false);

  hmap::export_banner_png("ex_basin_uplift_field.png",
                          {uplift_ridge, uplift_tilted, uplift_valley},
                          hmap::Cmap::SEISMIC,
                          false);

  return 0;
}
