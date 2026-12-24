#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 2;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  kw,
                                  seed,
                                  8,
                                  0.7f);
  z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CUBIC_PULSE, 1.f);
  hmap::remap(z);

  auto map =
      hmap::disk(shape, 0.05f, 32.f, nullptr, nullptr, nullptr, {0.5f, 0.45f});

  float amount = 1e-1f;
  int   iterations = 1000;
  float dt = -1.f;
  float dry_out_ratio = 0.f;
  float viscosity = 1.f;
  float power = 1.5f;
  float evap_rate = 0.f;
  bool  outflow_boundaries = false;
  float yield_stress = 0.f;
  float friction_slope = 0.f;
  float solidification_rate = 0.f;
  float inflow_ratio = 0.f;

  hmap::Array water_depth = hmap::gpu::flow_simulation_viscous(
      z,
      amount,
      map,
      iterations,
      dt,
      dry_out_ratio,
      viscosity,
      power,
      evap_rate,
      outflow_boundaries,
      yield_stress,
      friction_slope,
      solidification_rate,
      inflow_ratio);

  z.dump("z.png");
  water_depth.dump("depth.png");

  hmap::export_banner_png("ex_flow_simulation_viscous.png",
                          {z, z + water_depth, water_depth},
                          hmap::Cmap::JET);
}
