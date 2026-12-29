#include <cmath>
#include <iostream>
#include <string>

#include "highmap.hpp"

static hmap::Array log_flow_accumulation(const hmap::Array &z)
{
  hmap::Array facc = hmap::flow_accumulation_d8(z);

  for (float &v : facc.vector)
    v = std::log1p(v);

  return facc;
}

static void print_drainage_stats(const std::string &label, const hmap::Array &z)
{
  const auto        sinks = hmap::find_flow_sinks(z);
  const hmap::Array lengths = hmap::path_length_to_outlet(z);

  int trapped = 0;

  for (int j = 0; j < z.shape.y; ++j)
  {
    for (int i = 0; i < z.shape.x; ++i)
    {
      if (lengths(i, j) < 1.f) ++trapped;
    }
  }

  std::cout << label << ": sinks=" << sinks.size() << ", trapped=" << trapped
            << '\n';
}

int main(void)
{
  const glm::ivec2 shape = {256, 256};
  const glm::vec2  res = {4.f, 4.f};
  const int        seed = 0;

  hmap::Array z0 = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, res, seed);
  hmap::remap(z0);

  hmap::Array noise_r = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                        shape,
                                        {8.f, 8.f},
                                        seed + 1);
  hmap::remap(noise_r, -0.6f, 0.6f);

  const float riverbed_talus = 0.01f / float(shape.x);

  // --- Compare priority-flood flow-fixing modes

  const hmap::Array z_fill = hmap::flow_fixing_priority_flood(z0,
                                                              riverbed_talus,
                                                              0.f,
                                                              true,
                                                              false);

  const hmap::Array z_carve_fifo =
      hmap::flow_fixing_priority_flood(z0, riverbed_talus, 1.f, false, false);

  const hmap::Array z_carve_minheap =
      hmap::flow_fixing_priority_flood(z0, riverbed_talus, 1.f, true, false);

  const hmap::Array z_hybrid = hmap::flow_fixing_priority_flood(z0,
                                                                riverbed_talus,
                                                                0.5f,
                                                                true,
                                                                false);

  const hmap::Array z_banks = hmap::flow_fixing_priority_flood(z0,
                                                               riverbed_talus,
                                                               1.f,
                                                               true,
                                                               true,
                                                               0.05f,
                                                               0.02f);

  const hmap::Array z_banks_noise = hmap::flow_fixing_priority_flood(
      z0,
      riverbed_talus,
      1.f,
      true,
      true,
      0.05f,
      0.02f,
      &noise_r);

  const hmap::Array z_banks_wide = hmap::flow_fixing_priority_flood(
      z0,
      riverbed_talus,
      1.f,
      true,
      true,
      0.05f,
      0.02f,
      &noise_r,
      nullptr,
      8.f,
      0.5f);

  // --- Verify unbroken flow paths

  print_drainage_stats("z0 (input)", z0);
  print_drainage_stats("z_fill", z_fill);
  print_drainage_stats("z_carve_fifo", z_carve_fifo);
  print_drainage_stats("z_carve_minheap", z_carve_minheap);
  print_drainage_stats("z_hybrid", z_hybrid);
  print_drainage_stats("z_banks", z_banks);
  print_drainage_stats("z_banks_noise", z_banks_noise);
  print_drainage_stats("z_banks_wide", z_banks_wide);

  // --- Export comparison banners

  hmap::export_banner_png("ex_flow_fixing_priority_flood.png",
                          {z0,
                           z_fill,
                           z_carve_fifo,
                           z_carve_minheap,
                           z_hybrid,
                           z_banks,
                           z_banks_noise,
                           z_banks_wide},
                          hmap::Cmap::TERRAIN,
                          true);

  hmap::Array diff_fill = hmap::abs(z_fill - z0);
  hmap::Array diff_carve_fifo = hmap::abs(z_carve_fifo - z0);
  hmap::Array diff_carve_minheap = hmap::abs(z_carve_minheap - z0);
  hmap::Array diff_hybrid = hmap::abs(z_hybrid - z0);
  hmap::Array diff_banks = hmap::abs(z_banks - z0);
  hmap::Array diff_banks_noise = hmap::abs(z_banks_noise - z0);
  hmap::Array diff_banks_wide = hmap::abs(z_banks_wide - z0);

  hmap::export_banner_png("ex_flow_fixing_priority_flood_diff.png",
                          {diff_fill,
                           diff_carve_fifo,
                           diff_carve_minheap,
                           diff_hybrid,
                           diff_banks,
                           diff_banks_noise,
                           diff_banks_wide},
                          hmap::Cmap::INFERNO,
                          false);

  const hmap::Array facc0 = log_flow_accumulation(z0);
  const hmap::Array facc_fill = log_flow_accumulation(z_fill);
  const hmap::Array facc_carve_fifo = log_flow_accumulation(z_carve_fifo);
  const hmap::Array facc_carve_minheap = log_flow_accumulation(z_carve_minheap);
  const hmap::Array facc_hybrid = log_flow_accumulation(z_hybrid);
  const hmap::Array facc_banks = log_flow_accumulation(z_banks);
  const hmap::Array facc_banks_noise = log_flow_accumulation(z_banks_noise);
  const hmap::Array facc_banks_wide = log_flow_accumulation(z_banks_wide);

  hmap::export_banner_png("ex_flow_fixing_priority_flood_facc.png",
                          {facc0,
                           facc_fill,
                           facc_carve_fifo,
                           facc_carve_minheap,
                           facc_hybrid,
                           facc_banks,
                           facc_banks_noise,
                           facc_banks_wide},
                          hmap::Cmap::JET,
                          false);
}
