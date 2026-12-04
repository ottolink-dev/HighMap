#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 2;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  // z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CUBIC_PULSE, 1.f);
  hmap::remap(z);

  hmap::Array u;
  hmap::Array v;
  hmap::Array shelter;

  hmap::Array speed = hmap::gpu::wind_simulation(
      z,
      25.f,           // angle
      1.f,            // speed
      0.25f,          // layer_depth
      0.05f,          // min_depth_ratio
      0.f,            // lid_following
      16,             // lid_smoothing_ir
      true,           // enable_lee_separation
      0.5f / shape.x, // separation_talus
      64.f,           // max_separation_dist
      32,             // separation_smooth_ir
      0.1f,           // wake_decay
      0.9f,           // slope_deflection
      1.f / shape.x,  // slope_deflection_talus
      0.5f / shape.x, // thermal_slope_wind
      3,              // v_cycles
      nullptr,
      &u,
      &v,
      &shelter);

  // Colorize 2D wind velocity field (u, v)
  hmap::Texture wind_tex = hmap::colorize_vec2(u, v);
  wind_tex.to_png("ex_wind_simulation_vec2.png");

  // Line Integral Convolution (LIC) visualization of wind streamlines & speed
  hmap::Texture wind_lic = hmap::colorize_lic(u,
                                              v,
                                              16.f,
                                              0.5f,
                                              0.65f,
                                              hmap::Cmap::JET,
                                              false,
                                              1,
                                              nullptr,
                                              &z);
  wind_lic.to_png("ex_wind_simulation_lic.png");

  // Flow accumulation along wind velocity field (log scale for visualization)
  hmap::Array facc = hmap::gpu::flow_accumulation_from_velocity_field(u,
                                                                      v,
                                                                      200);
  facc = hmap::log10(facc + 1e-6f);
  hmap::remap(facc);

  hmap::Array speed_vis = speed;
  hmap::remap(speed_vis);

  hmap::export_banner_png("ex_wind_simulation.png",
                          {z, speed_vis, shelter, facc},
                          hmap::Cmap::JET);
}
