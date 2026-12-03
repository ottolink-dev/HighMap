#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  const glm::ivec2 shape = {256, 256};
  const glm::vec2  kw = {4.f, 4.f};
  const int        seed = 1;

  // Base terrain + unwanted localized feature (gaussian pulse)
  hmap::Array z_base = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                       shape,
                                       kw,
                                       seed);
  hmap::Array feature = 0.8f * hmap::gaussian_pulse(shape, 0.1f);
  hmap::Array z = z_base + feature;

  // Removal mask covering the unwanted feature + a region extending to the
  // domain borders
  hmap::Array mask = hmap::gaussian_pulse(shape, 0.14f);

  hmap::Array border_mask = hmap::gaussian_pulse(shape,
                                                 0.14f,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 {0.92f, 0.5f});
  mask = hmap::maximum(mask, border_mask);
  hmap::make_binary(mask, 0.15f);
  mask = 1.f - mask;

  // Zero out the masked region so reconstruction uses no data from inside
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask(i, j) > 0.f) z(i, j) = 0.f;

  // 1. Smooth harmonic reconstruction (detail_amplitude = 0)
  hmap::Array z_smooth = z;
  hmap::gpu::fill_masked_holes(z_smooth, mask, 500, 1e-5f, 0.f, 0.f);

  // 2. Harmonic + gradient-patch detail reconstruction (monolithic)
  hmap::Array z_detailed = z;
  hmap::gpu::fill_masked_holes(z_detailed, mask, 500, 1e-5f, 0.f, 1.f, 32, 0);

  // 2. Tiled VirtualArray execution
  hmap::VirtualArray va_z(shape, {128, 128}, 8, hmap::StorageMode::VA_RAM);
  hmap::VirtualArray va_mask(shape, {128, 128}, 8, hmap::StorageMode::VA_RAM);
  hmap::ComputeMode  cm{.mode = hmap::ForEachMode::VA_DISTRIBUTED};

  va_z.from_array(z, cm);
  va_mask.from_array(mask, cm);

  hmap::for_each_tile(
      {&va_mask},
      {&va_z},
      [](const std::vector<const hmap::Array *> &inputs,
         const std::vector<hmap::Array *>       &outputs,
         const hmap::UvTile                     &region,
         hmap::ICommunicator                    &comm)
      {
        hmap::gpu::fill_masked_holes(*outputs[0],
                                     *inputs[0],
                                     500,
                                     1e-5f,
                                     0.f,
                                     1.f,
                                     32,
                                     0,
                                     1,
                                     region,
                                     comm);
      },
      cm);
  hmap::Array z_tiled = va_z.to_array(cm);

  hmap::export_banner_png("ex_feature_removal.png",
                          {z, mask, z_smooth, z_detailed, z_tiled},
                          hmap::Cmap::TERRAIN,
                          true);

  // --- Inverted mask (preserved islands, mask touching all borders)

  hmap::Array mask_inv = 1.f - mask;
  hmap::Array z_inv = z_base + feature;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask_inv(i, j) > 0.f) z_inv(i, j) = 0.f;

  hmap::Array z_inv_smooth = z_inv;
  hmap::gpu::fill_masked_holes(z_inv_smooth, mask_inv, 500, 1e-5f, 0.f, 0.f);

  hmap::Array z_inv_detailed = z_inv;
  hmap::gpu::fill_masked_holes(z_inv_detailed,
                               mask_inv,
                               500,
                               1e-5f,
                               0.f,
                               1.f,
                               32,
                               0);

  hmap::export_banner_png("ex_feature_removal_inverse.png",
                          {z_inv, mask_inv, z_inv_smooth, z_inv_detailed},
                          hmap::Cmap::TERRAIN,
                          true);

  // --- Center rectangle useful domain, outer mask touching all borders

  hmap::Array mask_rect(shape, 1.f);

  for (int j = shape.y / 4; j < 3 * shape.y / 4; ++j)
    for (int i = shape.x / 4; i < 3 * shape.x / 4; ++i)
      mask_rect(i, j) = 0.f;

  hmap::Array z_rect = z_base + feature;
  hmap::remap(z_rect);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask_rect(i, j) > 0.f) z_rect(i, j) = 0.f;

  hmap::Array z_rect_smooth = z_rect;
  hmap::gpu::fill_masked_holes(z_rect_smooth, mask_rect, 500, 1e-5f, 0.f, 0.f);

  hmap::Array z_rect_detailed = z_rect;
  hmap::gpu::fill_masked_holes(z_rect_detailed,
                               mask_rect,
                               500,
                               1e-5f,
                               0.f,
                               1.f,
                               32,
                               0);

  hmap::export_banner_png("ex_feature_removal_center.png",
                          {z_rect, mask_rect, z_rect_smooth, z_rect_detailed},
                          hmap::Cmap::TERRAIN,
                          true);

  return 0;
}
