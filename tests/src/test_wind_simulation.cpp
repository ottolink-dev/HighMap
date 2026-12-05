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

TEST(WindSimulation, FlatTerrainPreservesUniformWind)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  const float angle = 30.f;
  const float ref_speed = 2.5f;

  Array u;
  Array v;
  Array shelter;

  Array speed = gpu::wind_simulation(z,
                                     angle,
                                     ref_speed,
                                     0.25f,
                                     0.05f,
                                     0.5f,
                                     64,
                                     true,
                                     12.f,
                                     64.f,
                                     3,
                                     0.05f,
                                     0.5f,
                                     1.5f,
                                     0.f,
                                     3,
                                     nullptr,
                                     &u,
                                     &v,
                                     &shelter);

  const float expected_u = ref_speed * std::cos(30.f * float(M_PI) / 180.f);
  const float expected_v = ref_speed * std::sin(30.f * float(M_PI) / 180.f);

  EXPECT_NEAR(speed.mean(), ref_speed, 1e-3f);
  EXPECT_NEAR(speed.max() - speed.min(), 0.f, 1e-3f);
  EXPECT_NEAR(u.mean(), expected_u, 1e-3f);
  EXPECT_NEAR(v.mean(), expected_v, 1e-3f);
  EXPECT_NEAR(shelter.max(), 0.f, 1e-5f);
}

TEST(WindSimulation, IsolatedPeakDeflectsAndAcceleratesWithLeeWake)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  Array            z = gaussian_pulse(shape, 0.12f);
  remap(z, 0.f, 1.f);

  // 1. Pure potential flow (no lee separation): symmetric windward/leeward
  // speed
  Array u_pot;
  Array v_pot;
  Array speed_pot = gpu::wind_simulation(z,
                                         0.f,
                                         1.f,
                                         0.3f,
                                         0.05f,
                                         0.f,
                                         64,
                                         false,
                                         12.f,
                                         64.f,
                                         3,
                                         0.05f,
                                         0.f,
                                         1.5f,
                                         0.f,
                                         3,
                                         nullptr,
                                         &u_pot,
                                         &v_pot);

  // Crest accelerates above ambient wind speed due to compressed layer H
  int ic = shape.x / 2;
  int jc = shape.y / 2;
  EXPECT_GT(speed_pot(ic, jc), 1.05f);

  // Lateral deflection: upstream-north flank deflects +y, upstream-south -y
  EXPECT_GT(v_pot(ic - 14, jc + 14), 0.02f);
  EXPECT_LT(v_pot(ic - 14, jc - 14), -0.02f);

  // Without lee separation, windward and leeward speeds are nearly symmetric
  float windward_pot = speed_pot(ic - 12, jc);
  float leeward_pot = speed_pot(ic + 12, jc);
  EXPECT_NEAR(windward_pot, leeward_pot, 0.05f);

  // 2. With lee separation enabled: strong leeward shelter wake
  Array shelter;
  Array speed_sep = gpu::wind_simulation(z,
                                         0.f,
                                         1.f,
                                         0.3f,
                                         0.05f,
                                         0.f,
                                         64,
                                         true,
                                         0.002f,
                                         64.f,
                                         3,
                                         0.08f,
                                         0.f,
                                         1.5f,
                                         0.f,
                                         3,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         &shelter);

  float windward_sep = speed_sep(ic - 12, jc);
  float leeward_sep = speed_sep(ic + 12, jc);

  EXPECT_LT(leeward_sep, 0.65f * windward_sep);
  EXPECT_GT(shelter(ic + 12, jc), 0.3f);
  EXPECT_LT(shelter(ic - 12, jc), 0.05f);
}

TEST(WindSimulation, MountainPassVenturiFunneling)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  Array            z(shape, 0.f);

  // North-South wall at x = 64 with a narrow pass around y = 64
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float dx = (float(i) - 64.f) / 8.f;
      float wall = std::exp(-dx * dx);

      float dy = (float(j) - 64.f) / 10.f;
      float gap = 1.f - 0.85f * std::exp(-dy * dy);

      z(i, j) = wall * gap;
    }

  Array speed = gpu::wind_simulation(z,
                                     0.f,
                                     1.f,
                                     0.15f,
                                     0.05f,
                                     0.f, // Rigid lid forces flow through pass
                                     64,
                                     false);

  // Speed inside the low-elevation gap should exceed upstream ambient wind
  float speed_pass = speed(64, 64);
  float speed_upstream = speed(10, 64);

  EXPECT_GT(speed_pass, 1.15f * speed_upstream);
}

TEST(WindSimulation, RoughnessPatchDeflectsWind)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);
  Array            roughness = gaussian_pulse(shape, 0.15f);
  remap(roughness, 0.f, 0.85f);

  Array v;
  Array speed = gpu::wind_simulation(z,
                                     0.f,
                                     1.f,
                                     0.25f,
                                     0.05f,
                                     0.5f,
                                     64,
                                     true,
                                     12.f,
                                     64.f,
                                     3,
                                     0.05f,
                                     0.5f,
                                     1.5f,
                                     0.f,
                                     3,
                                     &roughness,
                                     nullptr,
                                     &v);

  // Speed drops inside dense canopy patch and deflects laterally around it
  EXPECT_LT(speed(32, 32), 0.5f);
  EXPECT_GT(v(24, 38), 0.01f);
  EXPECT_LT(v(24, 26), -0.01f);
}

TEST(WindSimulation, NonPowerOfTwoShapeAndMassConservation)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {160, 96};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {3.f, 2.f}, 99);
  remap(z, 0.f, 0.8f);

  const float angle = 35.f;
  const float ref_speed = 1.5f;
  const float layer_depth = 0.25f;

  Array u;
  Array v;
  Array speed = gpu::wind_simulation(z,
                                     angle,
                                     ref_speed,
                                     layer_depth,
                                     0.05f,
                                     0.f,
                                     64,
                                     false,
                                     12.f,
                                     64.f,
                                     3,
                                     0.05f,
                                     0.f,
                                     1.5f,
                                     0.f,
                                     4,
                                     nullptr,
                                     &u,
                                     &v);

  EXPECT_EQ(speed.shape, shape);
  EXPECT_EQ(u.shape, shape);
  EXPECT_EQ(v.shape, shape);
  EXPECT_GT(speed.min(), 0.f);

  // Check depth-integrated divergence div(H * u) in interior vs initial div(H *
  // u0)
  const float z_top = z.max() + layer_depth;
  const float rad = angle * float(M_PI) / 180.f;
  const float u0 = ref_speed * std::cos(rad);
  const float v0 = ref_speed * std::sin(rad);

  double div_init_sq = 0.0;
  double div_proj_sq = 0.0;
  int    count = 0;

  for (int j = 2; j < shape.y - 2; ++j)
    for (int i = 2; i < shape.x - 2; ++i)
    {
      float h_xp = z_top - z(i + 1, j);
      float h_xm = z_top - z(i - 1, j);
      float h_yp = z_top - z(i, j + 1);
      float h_ym = z_top - z(i, j - 1);

      float div0 = 0.5f * ((h_xp - h_xm) * u0 + (h_yp - h_ym) * v0);
      float div1 = 0.5f * ((h_xp * u(i + 1, j) - h_xm * u(i - 1, j)) +
                           (h_yp * v(i, j + 1) - h_ym * v(i, j - 1)));

      div_init_sq += double(div0) * double(div0);
      div_proj_sq += double(div1) * double(div1);
      count++;
    }

  double rms_init = std::sqrt(div_init_sq / count);
  double rms_proj = std::sqrt(div_proj_sq / count);

  EXPECT_LT(rms_proj, 0.15 * rms_init);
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

TEST(WindSimulation, SlopeDeflectionChannelsAlongRidge)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};

  // Diagonal ramp rising toward (+x, +y): contour tangent points along (-1, +1)
  Array z(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      z(i, j) = (static_cast<float>(i) + static_cast<float>(j)) / 64.f;

  Array u_no_def;
  Array v_no_def;
  gpu::wind_simulation(z,
                       0.f,
                       1.f,
                       0.25f,
                       0.05f,
                       1.f,
                       4,
                       false,
                       12.f,
                       64.f,
                       3,
                       0.05f,
                       0.f,
                       1.5f,
                       0.f,
                       3,
                       nullptr,
                       &u_no_def,
                       &v_no_def);

  Array u_def;
  Array v_def;
  gpu::wind_simulation(z,
                       0.f,
                       1.f,
                       0.25f,
                       0.05f,
                       1.f,
                       4,
                       false,
                       12.f,
                       64.f,
                       3,
                       0.05f,
                       0.9f,
                       0.01f,
                       0.f,
                       3,
                       nullptr,
                       &u_def,
                       &v_def);

  // With slope_deflection, wind channels along the diagonal contour (+x, -y),
  // producing a stronger -y component than without deflection
  EXPECT_LT(v_def(32, 32), v_no_def(32, 32) - 0.1f);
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
