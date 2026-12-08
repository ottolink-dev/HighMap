#include "highmap.hpp"

int main(void)
{
  const glm::ivec2 shape = {256, 256};
  const glm::vec2  kw = {4.f, 4.f};
  const int        seed = 2;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CUBIC_PULSE, 1.f);
  hmap::remap(z);

  // default parameters
  hmap::Array snow_depth = hmap::snowpack(z);

  // light powder and a strong wind blowing toward the west, without melt
  hmap::SnowpackParams params;
  params.density = 0.2f;
  params.wind_strength = 1.f;
  params.wind_angle = 180.f;
  params.melt_strength = 0.f;

  hmap::Array wind;
  hmap::Array snow_depth_wind = hmap::snowpack(z,
                                               params,
                                               nullptr, // depth_map
                                               nullptr, // melting_map
                                               nullptr, // coverage
                                               &wind);

  z.dump("z.png");
  snow_depth.dump("snow_depth.png");
  (z + snow_depth).dump("z_snow.png");

  // each panel normalized: the snow is a few hundredths of the relief
  hmap::export_banner_png("ex_snowpack.png",
                          {z, snow_depth, snow_depth_wind, wind},
                          hmap::Cmap::JET,
                          false, // hillshading
                          true); // normalize_arrays

  return 0;
}
