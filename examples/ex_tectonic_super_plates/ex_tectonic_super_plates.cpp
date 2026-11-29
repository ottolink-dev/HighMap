#include "highmap.hpp"

int main(void)
{
  glm::ivec2 shape = {512, 512};
  shape = {1024, 1024};

  int   plate_count = 8;
  uint  seed = 1;
  float continental_ratio = 0.4f;
  int   smoothing_passes = 3;
  float relief_amp = 1.f;
  float boundary_width = 0.01f;

  hmap::Array land;
  hmap::Array ranges;
  hmap::Array faults;
  hmap::Array sp_id;

  hmap::Array z = hmap::tectonic_super_plates(shape,
                                              plate_count,
                                              seed,
                                              continental_ratio,
                                              smoothing_passes,
                                              relief_amp,
                                              boundary_width,
                                              nullptr,
                                              nullptr,
                                              &land,
                                              &ranges,
                                              &faults,
                                              &sp_id);

  z.dump();

  hmap::export_banner_png("ex_tectonic_super_plates.png",
                          {z, land, ranges, faults, sp_id},
                          hmap::Cmap::TERRAIN,
                          true,
                          true);

  return 0;
}
