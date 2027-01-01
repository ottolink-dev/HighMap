#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {2.f, 2.f};
  int        seed = 1;

  // --- base usage

  float       amp = 0.2f;
  hmap::Array z1 = hmap::gpu::gavoronoise(shape, kw, seed, 0.f, amp);

  float       angle = 45.f;
  float       angle_spread_ratio = 0.f;
  float       ridge_sharpening = 0.5f;
  hmap::Array z2 = hmap::gpu::gavoronoise(shape,
                                          kw,
                                          seed,
                                          angle,
                                          amp,
                                          angle_spread_ratio,
                                          /* kw_multiplier */ {4.f, 4.f},
                                          /* slope_strength */ 1.f,
                                          /* branch_strength */ 2.f,
                                          /* z_cut_min */ 0.2f,
                                          /* z_cut_max */ 1.f,
                                          /* octaves */ 8,
                                          /* persistence */ 0.4f,
                                          /* lacunarity */ 2.f,
                                          ridge_sharpening);

  // --- with input base noise

  int         octaves = 2;
  hmap::Array base = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                     shape,
                                     kw,
                                     ++seed,
                                     octaves);

  // base amplitude amplitude expected to be in [-1, 1] (approx.)
  hmap::remap(base, -1.f, 1.f);
  hmap::Array z3 = hmap::gpu::gavoronoise(base, kw, seed, amp);

  // --- local angle

  hmap::Array field = hmap::noise(hmap::NoiseType::PERLIN, shape, kw, seed);
  hmap::Array array_angle = hmap::gradient_angle(field) * 180.f / 3.14159f;

  angle_spread_ratio = 0.f;
  hmap::Array z4 = hmap::gpu::gavoronoise(shape,
                                          {4.f, 4.f},
                                          seed,
                                          array_angle,
                                          amp,
                                          angle_spread_ratio);

  hmap::export_banner_png("ex_gavoronoise.png",
                          {z1, z2, z3, z4},
                          hmap::Cmap::TERRAIN,
                          true,
                          true);
}
