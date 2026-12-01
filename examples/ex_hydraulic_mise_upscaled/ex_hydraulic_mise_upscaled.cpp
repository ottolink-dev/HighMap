#include <cmath>
#include <iostream>

#include "highmap.hpp"

int main(void)
{
  glm::ivec2 shape = {512, 512};
  glm::vec2  kw = {3.f, 3.f};
  int        seed = 42;

  // --- Initial heightmap generation

  hmap::Array z0 = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  hmap::remap(z0);

  hmap::Array z_std = z0;
  hmap::Array z_up1 = z0;
  hmap::Array z_up2 = z0;

  // --- Mise erosion solver configuration

  hmap::MiseParams params;
  params.strength = 0.6f;
  params.area_exp = 0.45f;
  params.talus = 3.2f;
  params.debris = 200.f;
  params.deposition_rate = 1.f;
  params.base_res = 128;
  params.seed = seed;

  // standard hydraulic_mise (up to 512)
  hmap::hydraulic_mise(z_std, params);

  // super-octave hydraulic_mise (+1 octave -> 1024, +2 octaves -> 2048)
  hmap::hydraulic_mise_upscaled(z_up1, params, 1, 0.75f);
  hmap::hydraulic_mise_upscaled(z_up2, params, 2, 0.75f);

  // --- Quantitative high-frequency detail check

  auto rms_laplacian = [](const hmap::Array &a)
  {
    double sum = 0.0;
    size_t cnt = 0;
    for (int j = 1; j < a.shape.y - 1; ++j)
      for (int i = 1; i < a.shape.x - 1; ++i)
      {
        double lap = 4.0 * a(i, j) - a(i - 1, j) - a(i + 1, j) - a(i, j - 1) -
                     a(i, j + 1);
        sum += lap * lap;
        ++cnt;
      }
    return std::sqrt(sum / static_cast<double>(cnt));
  };

  std::cout << "original z range:     [" << z0.min() << ", " << z0.max()
            << "] | lap RMS: " << rms_laplacian(z0) << "\n";
  std::cout << "standard (1x) range:  [" << z_std.min() << ", " << z_std.max()
            << "] | lap RMS: " << rms_laplacian(z_std) << "\n";
  std::cout << "upscaled (2x) range:  [" << z_up1.min() << ", " << z_up1.max()
            << "] | lap RMS: " << rms_laplacian(z_up1) << "\n";
  std::cout << "upscaled (4x) range:  [" << z_up2.min() << ", " << z_up2.max()
            << "] | lap RMS: " << rms_laplacian(z_up2) << "\n";

  hmap::export_banner_png("ex_hydraulic_mise_upscaled.png",
                          {z0, z_std, z_up1, z_up2},
                          hmap::Cmap::TERRAIN,
                          true);

  return 0;
}
