#include "highmap.hpp"

int main(void)
{
  glm::ivec2 shape = {256, 256};

  float         radius = 0.35f;
  float         rim_exp = 1.2f;
  float         slope_exp = 1.8f;
  float         crater_depth = 0.2f;
  float         crater_width = 0.1f;
  float         k_smoothing = 0.05f;
  std::uint32_t seed = 1;
  float         theta_kw = 2.f;
  float         noise_r_amp = 0.2f;
  float         noise_r_exp = 2.f;
  int           octaves = 4;

  // without azimuthal noise
  hmap::Array z1 = hmap::volcano(shape,
                                 radius,
                                 rim_exp,
                                 slope_exp,
                                 crater_depth,
                                 crater_width,
                                 k_smoothing,
                                 seed,
                                 theta_kw,
                                 0.f,
                                 noise_r_exp,
                                 octaves);

  // with azimuthal periodic fbm simplex noise
  hmap::Array z2 = hmap::volcano(shape,
                                 radius,
                                 rim_exp,
                                 slope_exp,
                                 crater_depth,
                                 crater_width,
                                 k_smoothing,
                                 seed,
                                 theta_kw,
                                 noise_r_amp,
                                 noise_r_exp,
                                 octaves);

  // without inner cone depth
  hmap::Array z3 = hmap::volcano(shape,
                                 radius,
                                 rim_exp,
                                 slope_exp,
                                 0.f,
                                 crater_width,
                                 k_smoothing,
                                 seed,
                                 theta_kw,
                                 noise_r_amp,
                                 noise_r_exp,
                                 octaves);

  // with elevation noise (p_noise_z)
  glm::vec2   res = {4.f, 4.f};
  hmap::Array noise_z = hmap::noise_fbm(hmap::NoiseType::SIMPLEX2,
                                        shape,
                                        res,
                                        seed);
  hmap::remap(noise_z, 0.f, 0.4f);

  hmap::Array volcano_mask;
  hmap::Array z4 = hmap::volcano(shape,
                                 radius,
                                 rim_exp,
                                 slope_exp,
                                 crater_depth,
                                 crater_width,
                                 k_smoothing,
                                 seed,
                                 theta_kw,
                                 noise_r_amp,
                                 noise_r_exp,
                                 octaves,
                                 /* breach_angle */ 30.f,
                                 /* breach_width */ 0.35f,
                                 /* breach_depth */ 0.15f,
                                 /* dome_height */ 0.f,
                                 /* dome_width */ 0.03f,
                                 /* crater_offset */ {0.f, 0.f},
                                 &noise_z,
                                 {0.5f, 0.5f},
                                 &volcano_mask);

  hmap::export_banner_png("ex_volcano.png",
                          {z1, z2, z3, z4, volcano_mask},
                          hmap::Cmap::TERRAIN,
                          true);
}
