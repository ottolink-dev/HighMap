#include <cmath>

#include "highmap.hpp"

#include <gtest/gtest.h>

using namespace hmap;

namespace
{

float compute_discrete_residual_rms(const Array &phi,
                                    const Array &rhs,
                                    const Array &weight)
{
  const int   nx = phi.shape.x;
  const int   ny = phi.shape.y;
  const float inv_dx2 = static_cast<float>(nx * nx);
  const float inv_dy2 = static_cast<float>(nx * nx);

  float  rhs_mean = rhs.mean();
  double sum_sq = 0.0;

  auto harm = [](float a, float b)
  {
    float d = a + b;
    return d > 1e-12f ? (2.f * a * b) / d : 0.f;
  };

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float wc = weight(i, j);
      float pc = phi(i, j);
      float lap = 0.f;

      if (i < nx - 1)
        lap += harm(wc, weight(i + 1, j)) * inv_dx2 * (phi(i + 1, j) - pc);
      if (i > 0)
        lap += harm(wc, weight(i - 1, j)) * inv_dx2 * (phi(i - 1, j) - pc);
      if (j < ny - 1)
        lap += harm(wc, weight(i, j + 1)) * inv_dy2 * (phi(i, j + 1) - pc);
      if (j > 0)
        lap += harm(wc, weight(i, j - 1)) * inv_dy2 * (phi(i, j - 1) - pc);

      float r = (rhs(i, j) - rhs_mean) - lap;
      sum_sq += static_cast<double>(r) * static_cast<double>(r);
    }

  return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(nx * ny)));
}

} // namespace

TEST(WindSimulation, VariablePoissonMultigridConvergesRapidly)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};

  // Strongly varying positive weight (ratio > 20x) and multi-scale RHS
  Array z = noise_fbm(NoiseType::PERLIN, shape, {3.f, 3.f}, 123);
  remap(z, 0.05f, 1.0f);

  Array rhs = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 456);
  rhs -= rhs.mean();

  Array phi(shape, 0.f);
  float res_init = compute_discrete_residual_rms(phi, rhs, z);

  gpu::solve_poisson_variable(rhs, z, phi, 4, 2, 2, 1.2f);

  float res_final = compute_discrete_residual_rms(phi, rhs, z);

  EXPECT_LT(res_final, 1e-3f * res_init);
  EXPECT_NEAR(phi.mean(), 0.f, 1e-4f);
}

TEST(WindSimulation, FlowAccumulationFromVelocityFieldCflStable)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};

  // Large velocity magnitude (|u| + |v| = 14 >> 2) that previously blew up CFL
  Array u(shape, 8.f);
  Array v(shape, 6.f);

  Array facc = gpu::flow_accumulation_from_velocity_field(u, v, 150);

  EXPECT_EQ(facc.shape, shape);
  EXPECT_GE(facc.min(), 0.f);
  EXPECT_TRUE(std::isfinite(facc.max()));

  // Steady-state accumulation across a 64x64 domain cannot exceed O(nx + ny)
  EXPECT_LT(facc.max(), 200.f);

  // Downwind corner accumulates more than upwind corner
  EXPECT_GT(facc(60, 60), facc(4, 4));
}

TEST(WindSimulation, Wind3D_FlatTerrainUniform)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  Array u, v, w;
  Array speed = gpu::wind_simulation_3d(z,
                                        30.f,
                                        2.f,
                                        6,
                                        0.5f,
                                        0.3f,
                                        0.5f,
                                        0.75f,
                                        3,
                                        nullptr,
                                        &u,
                                        &v,
                                        &w);

  EXPECT_EQ(speed.shape, shape);
  EXPECT_GT(speed.mean(), 0.f);
  EXPECT_NEAR(speed.max() - speed.min(), 0.f, 1e-4f);
  EXPECT_NEAR(w.max(), 0.f, 1e-4f);
  EXPECT_NEAR(w.min(), 0.f, 1e-4f);
}

TEST(WindSimulation, Wind3D_PeakSplittingAndUplift)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z = gaussian_pulse(shape, 0.14f);
  remap(z, 0.f, 1.f);

  Array u_low, v_low, w_low;
  gpu::wind_simulation_3d(z,
                          0.f,
                          1.f,
                          6,
                          0.5f,
                          0.1f, // low stability -> strong lateral splitting
                          0.5f, // blocking
                          0.75f,
                          3,
                          nullptr,
                          &u_low,
                          &v_low,
                          &w_low);

  // Upstream flanks deflect laterally around the peak
  int ic = shape.x / 2;
  int jc = shape.y / 2;
  EXPECT_GT(v_low(ic - 8, jc + 8), 0.01f);
  EXPECT_LT(v_low(ic - 8, jc - 8), -0.01f);

  // Windward slope produces positive vertical uplift w > 0
  EXPECT_GT(w_low(ic - 8, jc), 0.05f);
  // Leeward slope produces negative subsidence w < 0
  EXPECT_LT(w_low(ic + 8, jc), -0.05f);
}
