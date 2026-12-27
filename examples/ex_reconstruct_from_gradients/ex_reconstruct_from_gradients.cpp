#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {3.f, 3.f};
  int        seed = 1;

  // 1. Source terrain and its gradients
  hmap::Array z_ref = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      kw,
                                      ++seed);
  hmap::remap(z_ref);

  hmap::Array gx = hmap::gradient_x(z_ref);
  hmap::Array gy = hmap::gradient_y(z_ref);

  // 2. Round-trip reconstruction with Dirichlet outer boundary
  hmap::Array z_roundtrip = hmap::gpu::reconstruct_from_gradients(gx,
                                                                  gy,
                                                                  &z_ref,
                                                                  nullptr,
                                                                  nullptr,
                                                                  1.f,
                                                                  1.f,
                                                                  true);

  // 3. Authoring with smooth feathered elevation constraints (ridge + valley)
  //    and a feathered flat-gradient band along the first half of the ridge
  hmap::Array elev(shape, 0.f);
  hmap::Array elev_mask(shape, 0.f);
  hmap::Array grad_mask(shape, 1.f);

  // target elevation must cover the full support of the feathered ridge mask
  for (int j = shape.y / 2; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      elev(i, j) = 1.f;

  const int line_half_width = 2;
  const int flat_half_width = 16;

  for (int i = 32; i < 224; ++i)
  {
    for (int dj = -line_half_width; dj <= line_half_width; ++dj)
    {
      elev_mask(i, 192 + dj) = 1.f;
      elev_mask(i, 64 + dj) = 1.f;
    }

    // impose a flat (zero) gradient on the first half of the ridge line
    if (i < 128)
    {
      for (int dj = -flat_half_width; dj <= flat_half_width; ++dj)
        grad_mask(i, 192 + dj) = 0.f;
    }
  }

  // feather masks so transitions stay C2-smooth (no 1-pixel Dirichlet crease
  // and no step-edge seam in div(grad_mask * g))
  hmap::gpu::smooth_cpulse(elev_mask, 32);
  hmap::remap(elev_mask, 0.f, 0.85f);

  hmap::gpu::smooth_cpulse(grad_mask, 16);

  const float elevation_stiffness = 0.05f;

  hmap::Array z_authored = hmap::gpu::reconstruct_from_gradients(
      gx,
      gy,
      &elev,
      &elev_mask,
      &grad_mask,
      1.f,
      elevation_stiffness);

  // 4. Seamless multigrid Poisson blend
  hmap::Array z_detail = 0.5f * hmap::noise_fbm(hmap::NoiseType::WORLEY,
                                                shape,
                                                2.f * kw,
                                                ++seed);
  hmap::Array z_blend = hmap::gpu::blend_poisson_multigrid(z_ref, z_detail);

  hmap::remap(z_roundtrip);
  hmap::remap(z_authored);
  hmap::remap(z_blend);

  hmap::export_banner_png("ex_reconstruct_from_gradients.png",
                          {z_ref, z_roundtrip, z_authored, z_blend},
                          hmap::Cmap::TERRAIN,
                          true);
}
