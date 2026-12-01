#include <cmath>
#include <iostream>

#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {512, 512};
  glm::vec2  kw = {3.f, 3.f};
  int        seed = 42;

  // --- Initial heightmap generation

  hmap::Array z0 = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  hmap::remap(z0);

  hmap::Array z_std = z0;
  hmap::Array z_up1 = z0;
  hmap::Array z_up2 = z0;

  int nparticles = 80000;

  // standard hydraulic_particle at base resolution (512)
  hmap::gpu::hydraulic_particle(z_std,
                                nparticles,
                                seed,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                10.f,
                                0.05f,
                                0.05f,
                                0.01f,
                                1.f,
                                0.001f,
                                0.001f,
                                2.f,
                                0.1f,
                                2);

  // super-octave hydraulic_particle (+1 octave -> 1024, +2 octaves -> 2048)
  hmap::gpu::hydraulic_particle_upscaled(z_up1, nparticles, seed, 1, 0.75f);
  hmap::gpu::hydraulic_particle_upscaled(z_up2, nparticles, seed, 2, 0.75f);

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

  hmap::export_banner_png("ex_hydraulic_particle_upscaled.png",
                          {z0, z_std, z_up1, z_up2},
                          hmap::Cmap::TERRAIN,
                          true);

  return 0;
}
