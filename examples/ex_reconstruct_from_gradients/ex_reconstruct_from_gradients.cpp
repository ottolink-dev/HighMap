#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {3.f, 3.f};
  int        seed = 1;
  const int  mask_smooth_ir = 6;

  // 1. Source terrain and its gradients
  hmap::Array z_ref = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      kw,
                                      ++seed);
  hmap::remap(z_ref);

  hmap::Array gx = hmap::gradient_x(z_ref);
  hmap::Array gy = hmap::gradient_y(z_ref);

  // 2. Authoring with smooth feathered elevation constraints (ridge + valley)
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

  // 4. Circular elevation constraint using a closed Path (1 on the perimeter,
  //    0 outside at some distance)
  hmap::Path  circle_path;
  const int   n_circle = 64;
  const float cx = 0.5f;
  const float cy = 0.5f;
  const float radius = 0.24f;

  for (int k = 0; k < n_circle; ++k)
  {
    float angle = 2.f * M_PI * static_cast<float>(k) /
                  static_cast<float>(n_circle);
    circle_path.push_back(hmap::Point(cx + radius * std::cos(angle),
                                      cy + radius * std::sin(angle),
                                      1.f));
  }
  circle_path.set_closed(true);

  hmap::Array circle_elev(shape, 0.f);
  hmap::Array circle_mask_high(shape, 0.f);
  hmap::Array circle_mask_low(shape, 0.f);

  circle_path.to_array_mask(circle_mask_high, hmap::BBox2D::unit(), false);
  hmap::gpu::smooth_cpulse(circle_mask_high, mask_smooth_ir);
  hmap::remap(circle_mask_high, 0.f, 0.8f);

  // impose zero elevation outside the circle at a given distance
  const float outer_radius = 0.42f;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      if (circle_mask_high(i, j) > 0.f) circle_elev(i, j) = 1.f;

      float x = static_cast<float>(i) / static_cast<float>(shape.x - 1);
      float y = static_cast<float>(j) / static_cast<float>(shape.y - 1);
      float r = std::hypot(x - cx, y - cy);

      if (r >= outer_radius) circle_mask_low(i, j) = 1.f;
    }

  hmap::gpu::smooth_cpulse(circle_mask_low, mask_smooth_ir);
  hmap::remap(circle_mask_low, 0.f, 0.5f);

  hmap::Array circle_mask(shape, 0.f);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      circle_mask(i, j) = std::clamp(circle_mask_high(i, j) +
                                         circle_mask_low(i, j),
                                     0.f,
                                     1.f);

  hmap::Array z_circle = hmap::gpu::reconstruct_from_gradients(gx,
                                                               gy,
                                                               &circle_elev,
                                                               &circle_mask,
                                                               nullptr,
                                                               1.f,
                                                               0.05f);

  // 5. Ridge-only constraint with an area of influence (no base gradients)
  hmap::Path ridge_path;
  ridge_path.push_back(hmap::Point(0.15f, 0.25f, 0.6f));
  ridge_path.push_back(hmap::Point(0.35f, 0.45f, 0.9f));
  ridge_path.push_back(hmap::Point(0.55f, 0.52f, 1.0f));
  ridge_path.push_back(hmap::Point(0.75f, 0.68f, 0.85f));
  ridge_path.push_back(hmap::Point(0.88f, 0.80f, 0.5f));

  hmap::Array ridge_dist = hmap::path_sdf_to_array(ridge_path, shape);
  hmap::Array ridge_elev(shape, 0.f);
  hmap::Array ridge_mask(shape, 0.f);

  const float ridge_width = 0.015f;
  const float influence_radius = 0.22f;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float d = std::abs(ridge_dist(i, j));

      // soft falloff over the area of influence
      if (d < influence_radius)
      {
        float t = 1.f - d / influence_radius;
        ridge_mask(i, j) = t * t * (3.f - 2.f * t);
      }

      if (d < ridge_width)
      {
        float x = static_cast<float>(i) / static_cast<float>(shape.x - 1);
        float y = static_cast<float>(j) / static_cast<float>(shape.y - 1);

        // interpolate target elevation from the closest segment of ridge_path
        float best_d2 = std::numeric_limits<float>::max();
        float best_v = 0.f;

        for (size_t k = 0; k + 1 < ridge_path.size(); ++k)
        {
          const hmap::Point &p0 = ridge_path[k];
          const hmap::Point &p1 = ridge_path[k + 1];

          float dx = p1.x - p0.x;
          float dy = p1.y - p0.y;
          float seg_len2 = dx * dx + dy * dy;
          float u = (seg_len2 > 0.f)
                        ? std::clamp(((x - p0.x) * dx + (y - p0.y) * dy) /
                                         seg_len2,
                                     0.f,
                                     1.f)
                        : 0.f;

          float px = p0.x + u * dx;
          float py = p0.y + u * dy;
          float d2 = (x - px) * (x - px) + (y - py) * (y - py);

          if (d2 < best_d2)
          {
            best_d2 = d2;
            best_v = p0.v + u * (p1.v - p0.v);
          }
        }

        ridge_elev(i, j) = best_v;
      }
    }

  hmap::gpu::smooth_cpulse(ridge_elev, 8);
  hmap::remap(ridge_elev, 0.f, 1.f);
  hmap::remap(ridge_mask, 0.f, 0.85f);

  // 6. Local gradient-only constraint around the ridge Path (no elevation)
  hmap::Array local_grad_mask(shape, 0.f);

  const float local_grad_radius = 0.22f;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float d = std::abs(ridge_dist(i, j));

      if (d < local_grad_radius)
      {
        float t = d / local_grad_radius;
        local_grad_mask(i, j) = t * t * (3.f - 2.f * t);
      }
    }

  hmap::Array z_grad_local = hmap::gpu::reconstruct_from_gradients(
      gx,
      gy,
      nullptr,
      nullptr,
      &local_grad_mask,
      1.f);

  // 7. Mixed gradient and elevation constraints using the ridge Path
  hmap::Array mix_grad_mask(shape, 1.f);

  const float mix_influence = 0.14f;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float d = std::abs(ridge_dist(i, j));

      if (d < mix_influence)
      {
        float t = d / mix_influence;
        mix_grad_mask(i, j) = t * t * (3.f - 2.f * t);
      }
    }

  hmap::Array z_mixed = hmap::gpu::reconstruct_from_gradients(gx,
                                                              gy,
                                                              &ridge_elev,
                                                              &ridge_mask,
                                                              &mix_grad_mask,
                                                              1.f,
                                                              0.08f);

  hmap::remap(z_authored);
  hmap::remap(z_circle);
  hmap::remap(z_grad_local);
  hmap::remap(z_mixed);

  hmap::export_banner_png("ex_reconstruct_from_gradients.png",
                          {z_ref, z_authored, z_circle, z_grad_local, z_mixed},
                          hmap::Cmap::TERRAIN,
                          true);
}
