/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/carving.hpp"
#include "highmap/filters.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/profiles.hpp"

namespace hmap
{

namespace
{

enum CellState : uint8_t
{
  STATE_FAR = 0,
  STATE_TRIAL = 1,
  STATE_FROZEN = 2
};

inline float smoothstep_01(float edge0, float edge1, float x)
{
  if (edge1 <= edge0) return x >= edge1 ? 1.f : 0.f;

  const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline float solve_eikonal_1d(float t, float h, float slowness)
{
  return t + h * slowness;
}

// upwind directional term (1st or 2nd order) along one grid axis
inline bool get_upwind_axis(const std::vector<float>     &cost,
                            const std::vector<CellState> &state,
                            int                           pw,
                            int                           ph,
                            int                           li,
                            int                           lj,
                            int                           step_i,
                            int                           step_j,
                            float                         h,
                            float                        &out_coeff_a,
                            float                        &out_coeff_t,
                            float                        &out_t_min)
{
  auto pick_side =
      [&](int s, float &best_t, float &best_a, float &best_t1) -> bool
  {
    const int i1 = li + s * step_i;
    const int j1 = lj + s * step_j;

    if (i1 < 0 || i1 >= pw || j1 < 0 || j1 >= ph) return false;

    const int idx1 = j1 * pw + i1;

    if (state[idx1] != STATE_FROZEN) return false;

    const float t1 = cost[idx1];
    best_t1 = t1;

    // check 2nd-order backward difference when monotone
    const int i2 = li + 2 * s * step_i;
    const int j2 = lj + 2 * s * step_j;

    if (i2 >= 0 && i2 < pw && j2 >= 0 && j2 < ph)
    {
      const int idx2 = j2 * pw + i2;

      if (state[idx2] == STATE_FROZEN)
      {
        const float t2 = cost[idx2];

        if (t2 <= t1)
        {
          // (3*T - 4*T1 + T2) / (2*h) = (3/(2*h)) * (T - (4*T1 - T2)/3)
          best_a = 1.5f / h;
          best_t = (4.f * t1 - t2) / 3.f;
          return true;
        }
      }
    }

    best_a = 1.f / h;
    best_t = t1;
    return true;
  };

  float      t_pos = 0.f;
  float      a_pos = 0.f;
  float      t1_pos = 0.f;
  const bool has_pos = pick_side(1, t_pos, a_pos, t1_pos);

  float      t_neg = 0.f;
  float      a_neg = 0.f;
  float      t1_neg = 0.f;
  const bool has_neg = pick_side(-1, t_neg, a_neg, t1_neg);

  if (!has_pos && !has_neg) return false;

  if (has_pos && has_neg)
  {
    if (t1_pos <= t1_neg)
    {
      out_coeff_a = a_pos;
      out_coeff_t = t_pos;
      out_t_min = t1_pos;
    }
    else
    {
      out_coeff_a = a_neg;
      out_coeff_t = t_neg;
      out_t_min = t1_neg;
    }
    return true;
  }

  if (has_pos)
  {
    out_coeff_a = a_pos;
    out_coeff_t = t_pos;
    out_t_min = t1_pos;
  }
  else
  {
    out_coeff_a = a_neg;
    out_coeff_t = t_neg;
    out_t_min = t1_neg;
  }

  return true;
}

inline float solve_stencil(bool  has_u,
                           float au,
                           float tu,
                           float hu,
                           float t_umin,
                           bool  has_v,
                           float av,
                           float tv,
                           float hv,
                           float t_vmin,
                           float slowness)
{
  const float inf = std::numeric_limits<float>::max();

  if (has_u && has_v)
  {
    const float a = au * au + av * av;
    const float b = -2.f * (au * au * tu + av * av * tv);
    const float c = au * au * tu * tu + av * av * tv * tv - slowness * slowness;
    const float disc = b * b - 4.f * a * c;

    if (disc >= 0.f)
    {
      const float t = (-b + std::sqrt(disc)) / (2.f * a);

      if (t > std::max(tu, tv)) return t;
    }

    return std::min(solve_eikonal_1d(t_umin, hu, slowness),
                    solve_eikonal_1d(t_vmin, hv, slowness));
  }

  if (has_u) return solve_eikonal_1d(t_umin, hu, slowness);
  if (has_v) return solve_eikonal_1d(t_vmin, hv, slowness);

  return inf;
}

inline float compute_msfm_update(const std::vector<float>     &cost,
                                 const std::vector<CellState> &state,
                                 int                           pw,
                                 int                           ph,
                                 int                           li,
                                 int                           lj,
                                 float                         hx,
                                 float                         hy,
                                 float                         slowness,
                                 bool                          use_diagonal)
{
  // --- Axial stencil (0 / 90 deg)

  float      ax = 0.f, tx = 0.f, txmin = 0.f;
  const bool has_x =
      get_upwind_axis(cost, state, pw, ph, li, lj, 1, 0, hx, ax, tx, txmin);

  float      ay = 0.f, ty = 0.f, tymin = 0.f;
  const bool has_y =
      get_upwind_axis(cost, state, pw, ph, li, lj, 0, 1, hy, ay, ty, tymin);

  float best = solve_stencil(has_x,
                             ax,
                             tx,
                             hx,
                             txmin,
                             has_y,
                             ay,
                             ty,
                             hy,
                             tymin,
                             slowness);

  // --- Diagonal stencil (45 deg rotated, when cells are nearly square)

  if (use_diagonal)
  {
    const float hd = std::hypot(hx, hy);

    float      ad1 = 0.f, td1 = 0.f, td1min = 0.f;
    const bool has_d1 = get_upwind_axis(cost,
                                        state,
                                        pw,
                                        ph,
                                        li,
                                        lj,
                                        1,
                                        1,
                                        hd,
                                        ad1,
                                        td1,
                                        td1min);

    float      ad2 = 0.f, td2 = 0.f, td2min = 0.f;
    const bool has_d2 = get_upwind_axis(cost,
                                        state,
                                        pw,
                                        ph,
                                        li,
                                        lj,
                                        1,
                                        -1,
                                        hd,
                                        ad2,
                                        td2,
                                        td2min);

    const float t_diag = solve_stencil(has_d1,
                                       ad1,
                                       td1,
                                       hd,
                                       td1min,
                                       has_d2,
                                       ad2,
                                       td2,
                                       hd,
                                       td2min,
                                       slowness);

    best = std::min(best, t_diag);
  }

  return best;
}

} // namespace

void flatten_around_points_terrain_aware(Array                    &z,
                                         const std::vector<float> &xp,
                                         const std::vector<float> &yp,
                                         const std::vector<float> &zp,
                                         const std::vector<float> &radius,
                                         float                     slope_weight,
                                         float         uphill_weight,
                                         float         max_height_above,
                                         float         terrain_follow,
                                         float         strength,
                                         RadialProfile radial_profile,
                                         float         profile_param,
                                         Array        *p_mask,
                                         const UvRect &uv_rect)
{
  if (!validate_non_empty(z)) return;
  if (!validate_non_empty(xp)) return;
  if (!validate_non_empty(yp)) return;
  if (!validate_non_empty(zp)) return;
  if (!validate_non_empty(radius)) return;

  if (xp.size() != yp.size() || xp.size() != zp.size() ||
      xp.size() != radius.size())
    return;

  if (strength <= 0.f) return;

  const int nx = z.shape.x;
  const int ny = z.shape.y;

  // cell size in uv_rect units (guard against single-cell axes)
  const float dx = nx > 1 ? (uv_rect.u_max - uv_rect.u_min) / float(nx - 1)
                          : 1.f;
  const float dy = ny > 1 ? (uv_rect.v_max - uv_rect.v_min) / float(ny - 1)
                          : 1.f;
  const float hx = std::abs(dx);
  const float hy = std::abs(dy);
  const float h_min = std::min(hx, hy);
  const float h_max = std::max(hx, hy);
  const bool  use_diagonal = (h_max / h_min) < 1.05f;

  auto profile_fct = get_radial_profile_function(radial_profile, profile_param);

  const float max_radius = *std::max_element(radius.begin(), radius.end());
  const float max_r_px = max_radius / h_min;

  // lightly smoothed terrain for isotropic slope estimation
  Array     z_cost = z;
  const int ir_cost = std::max(0, int(std::round(0.05f * max_r_px)));
  if (ir_cost > 0) smooth_cpulse(z_cost, ir_cost);

  // rotationally isotropic physical slope magnitude via Scharr kernel
  Array gx(z.shape);
  Array gy(z.shape);
  gradient_norm_scharr(z_cost, &gx, &gy);

  Array slope_mag(z.shape);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      slope_mag(i, j) = std::hypot(gx(i, j) / hx, gy(i, j) / hy);

  // smoothed terrain (large-scale trend), only needed when terrain_follow != 0
  Array z_smooth;
  if (terrain_follow != 0.f)
  {
    const int ir = std::max(1, int(max_r_px / 2.f));
    z_smooth = z;
    smooth_cpulse(z_smooth, ir);
  }

  // per-cell accumulators
  Array weight_sum(z.shape, 0.f);
  Array z_weighted_sum(z.shape, 0.f);
  Array one_minus_w(z.shape, 1.f);

  const float inf = std::numeric_limits<float>::max();

  using Node = std::pair<float, int>; // (cost, local linear index)

  // 8-connected neighbor offsets for MSFM front propagation
  const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  const int dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};

  for (size_t k = 0; k < xp.size(); ++k)
  {
    const float r = radius[k];

    if (r <= 0.f) continue;

    // continuous seed coordinates in grid space
    const float fx = (xp[k] - uv_rect.u_min) / dx;
    const float fy = (yp[k] - uv_rect.v_min) / dy;

    if (fx < -0.5f || fx > float(nx - 1) + 0.5f || fy < -0.5f ||
        fy > float(ny - 1) + 0.5f)
      continue;

    const float fx_clamped = std::clamp(fx, 0.f, float(nx - 1));
    const float fy_clamped = std::clamp(fy, 0.f, float(ny - 1));

    const int si0 = std::min(int(std::floor(fx_clamped)), std::max(0, nx - 2));
    const int sj0 = std::min(int(std::floor(fy_clamped)), std::max(0, ny - 2));
    const float su = fx_clamped - float(si0);
    const float sv = fy_clamped - float(sj0);

    const float z_seed_smooth = terrain_follow != 0.f
                                    ? z_smooth.get_value_bilinear_at(si0,
                                                                     sj0,
                                                                     su,
                                                                     sv)
                                    : 0.f;

    const bool  has_height_limit = max_height_above >= 0.f;
    const float z_limit = has_height_limit ? zp[k] + max_height_above : inf;
    const float dh = has_height_limit ? std::max(0.15f * r, 1e-4f) : 0.f;

    // extended geometric bound so blocked directions can redistribute area
    constexpr float max_extent_factor = 2.5f;
    const float     r_max = max_extent_factor * r;

    // local patch bounds covering the seed's extended Euclidean radius +
    // padding
    const int r_px = std::max(1, int(std::ceil(r / h_min)));
    const int ir_smooth = std::clamp(int(std::round(0.03f * float(r_px))),
                                     0,
                                     4);
    const int pad = ir_smooth + 2;

    const int i_min = std::max(0,
                               int(std::floor(fx_clamped - r_max / hx)) - pad);
    const int i_max = std::min(nx - 1,
                               int(std::ceil(fx_clamped + r_max / hx)) + pad);
    const int j_min = std::max(0,
                               int(std::floor(fy_clamped - r_max / hy)) - pad);
    const int j_max = std::min(ny - 1,
                               int(std::ceil(fy_clamped + r_max / hy)) + pad);

    const int pw = i_max - i_min + 1;
    const int ph = j_max - j_min + 1;
    const int psize = pw * ph;

    // in-bounds target cell count corresponding to the isotropic disk of radius
    // r
    float target_area = 0.f;
    for (int lj = 0; lj < ph; ++lj)
    {
      const int   gj = j_min + lj;
      const float ey = uv_rect.v_min + float(gj) * dy - yp[k];

      for (int li = 0; li < pw; ++li)
      {
        const int   gi = i_min + li;
        const float ex = uv_rect.u_min + float(gi) * dx - xp[k];

        if (ex * ex + ey * ey <= r * r) target_area += 1.f;
      }
    }

    std::vector<float>     cost(psize, inf);
    std::vector<CellState> state(psize, STATE_FAR);
    std::vector<float>     slowness(psize, 1.f);
    std::vector<float>     height_gate(psize, 1.f);

    // precompute isotropic scalar slowness over the local patch
    for (int lj = 0; lj < ph; ++lj)
    {
      const int gj = j_min + lj;

      for (int li = 0; li < pw; ++li)
      {
        const int   gi = i_min + li;
        const float zc = z_cost(gi, gj);
        const float slope = slope_mag(gi, gj);
        const float climb = std::max(0.f, zc - zp[k]) / r;

        float f = 1.f + slope_weight * slope + uphill_weight * climb;

        if (has_height_limit)
        {
          // smooth barrier ramp as terrain approaches z_limit
          const float ramp = smoothstep_01(z_limit - dh, z_limit, zc);
          f += 20.f * ramp;
          height_gate[lj * pw + li] = 1.f - ramp;
        }

        slowness[lj * pw + li] = f;
      }
    }

    // bilinear seed slowness for symmetric sub-pixel initialization
    auto sample_patch_bilinear = [&](const std::vector<float> &field) -> float
    {
      const float lfx = std::clamp(fx_clamped - float(i_min),
                                   0.f,
                                   float(pw - 1));
      const float lfy = std::clamp(fy_clamped - float(j_min),
                                   0.f,
                                   float(ph - 1));
      const int   li0 = std::min(int(std::floor(lfx)), std::max(0, pw - 2));
      const int   lj0 = std::min(int(std::floor(lfy)), std::max(0, ph - 2));
      const float lu = lfx - float(li0);
      const float lv = lfy - float(lj0);

      const int li1 = std::min(li0 + 1, pw - 1);
      const int lj1 = std::min(lj0 + 1, ph - 1);

      const float f00 = field[lj0 * pw + li0];
      const float f10 = field[lj0 * pw + li1];
      const float f01 = field[lj1 * pw + li0];
      const float f11 = field[lj1 * pw + li1];

      return (1.f - lu) * (1.f - lv) * f00 + lu * (1.f - lv) * f10 +
             (1.f - lu) * lv * f01 + lu * lv * f11;
    };

    const float f_seed = sample_patch_bilinear(slowness);

    // --- Sub-pixel 2x2 seed initialization

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> queue;

    const int i_seed_end = std::min(si0 + 1, nx - 1);
    const int j_seed_end = std::min(sj0 + 1, ny - 1);

    for (int gj = sj0; gj <= j_seed_end; ++gj)
      for (int gi = si0; gi <= i_seed_end; ++gi)
      {
        if (gi < i_min || gi > i_max || gj < j_min || gj > j_max) continue;

        const float ex = uv_rect.u_min + float(gi) * dx - xp[k];
        const float ey = uv_rect.v_min + float(gj) * dy - yp[k];
        const float dist = std::hypot(ex, ey);

        if (dist > r_max) continue;

        const int   li = gi - i_min;
        const int   lj = gj - j_min;
        const int   lidx = lj * pw + li;
        const float t_init = dist * 0.5f * (f_seed + slowness[lidx]);

        if (t_init < cost[lidx])
        {
          cost[lidx] = t_init;
          state[lidx] = STATE_TRIAL;
          queue.push({t_init, lidx});
        }
      }

    // --- Multi-Stencil Fast Marching (MSFM), area-calibrated

    const int n_nbrs = use_diagonal ? 8 : 4;
    float     effective_area = 0.f;
    float     c_last = 0.f;
    float     c_max = 0.f;

    while (!queue.empty())
    {
      const auto [c, lidx] = queue.top();
      queue.pop();

      if (state[lidx] == STATE_FROZEN || c > cost[lidx]) continue;

      state[lidx] = STATE_FROZEN;
      c_last = c;

      const float gate = height_gate[lidx];
      if (has_height_limit && gate <= 0.f) continue;

      effective_area += gate;

      if (effective_area >= target_area)
      {
        c_max = c;
        break;
      }

      const int li = lidx % pw;
      const int lj = lidx / pw;

      for (int n = 0; n < n_nbrs; ++n)
      {
        const int nli = li + di[n];
        const int nlj = lj + dj[n];

        if (nli < 0 || nli >= pw || nlj < 0 || nlj >= ph) continue;

        const int nlidx = nlj * pw + nli;

        if (state[nlidx] == STATE_FROZEN) continue;
        if (has_height_limit && height_gate[nlidx] <= 0.f) continue;

        const int   ngi = i_min + nli;
        const int   ngj = j_min + nlj;
        const float ex = uv_rect.u_min + float(ngi) * dx - xp[k];
        const float ey = uv_rect.v_min + float(ngj) * dy - yp[k];

        if (ex * ex + ey * ey > r_max * r_max) continue;

        const float nc = compute_msfm_update(cost,
                                             state,
                                             pw,
                                             ph,
                                             nli,
                                             nlj,
                                             hx,
                                             hy,
                                             slowness[nlidx],
                                             use_diagonal);

        if (nc < cost[nlidx])
        {
          cost[nlidx] = nc;
          state[nlidx] = STATE_TRIAL;
          queue.push({nc, nlidx});
        }
      }
    }

    if (c_max <= 0.f) c_max = std::max(c_last, 1e-6f);

    // --- Evaluate local falloff field with smooth height gate

    Array falloff_raw(glm::ivec2(pw, ph), 0.f);

    for (int lj = 0; lj < ph; ++lj)
    {
      const int gj = j_min + lj;

      for (int li = 0; li < pw; ++li)
      {
        const int   gi = i_min + li;
        const int   lidx = lj * pw + li;
        const float c = cost[lidx];

        if (c >= inf || c > c_max) continue;

        const float ex = uv_rect.u_min + float(gi) * dx - xp[k];
        const float ey = uv_rect.v_min + float(gj) * dy - yp[k];
        const float d_euclid = std::hypot(ex, ey);

        // max(c / c_max, d_euclid / r_max) keeps cutoff continuous
        const float u = std::clamp(std::max(c / c_max, d_euclid / r_max),
                                   0.f,
                                   1.f);
        float       falloff = 1.f - profile_fct(u);

        if (has_height_limit) falloff *= height_gate[lidx];

        falloff_raw(li, lj) = falloff;
      }
    }

    // regularize shock creases and steep-bank steps away from the seed center
    Array falloff_field = falloff_raw;

    if (ir_smooth > 0)
    {
      Array falloff_smooth = falloff_raw;
      smooth_cpulse(falloff_smooth, ir_smooth);

      for (int lj = 0; lj < ph; ++lj)
      {
        const int gj = j_min + lj;

        for (int li = 0; li < pw; ++li)
        {
          const int   gi = i_min + li;
          const float ex = uv_rect.u_min + float(gi) * dx - xp[k];
          const float ey = uv_rect.v_min + float(gj) * dy - yp[k];
          const float d_norm = std::hypot(ex, ey) / r;
          const float blend = smoothstep_01(0.f, 0.25f, d_norm);

          falloff_field(li, lj) = (1.f - blend) * falloff_raw(li, lj) +
                                  blend * falloff_smooth(li, lj);
        }
      }
    }

    // --- Accumulate this seed's contribution

    for (int lj = 0; lj < ph; ++lj)
    {
      const int gj = j_min + lj;

      for (int li = 0; li < pw; ++li)
      {
        const float falloff = falloff_field(li, lj);

        if (falloff <= 0.f) continue;

        const int   gi = i_min + li;
        const float weight = falloff * r;

        const float z_target = terrain_follow != 0.f
                                   ? zp[k] +
                                         terrain_follow *
                                             (z_smooth(gi, gj) - z_seed_smooth)
                                   : zp[k];

        weight_sum(gi, gj) += weight;
        z_weighted_sum(gi, gj) += weight * z_target;
        one_minus_w(gi, gj) *= (1.f - std::clamp(falloff, 0.f, 1.f));
      }
    }
  }

  // --- Blend toward the weighted target elevation

  if (p_mask) *p_mask = Array(z.shape, 0.f);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      if (weight_sum(i, j) <= 0.f) continue;

      const float z_ref = z_weighted_sum(i, j) / weight_sum(i, j);
      const float w = strength * (1.f - one_minus_w(i, j));

      z(i, j) += w * (z_ref - z(i, j));

      if (p_mask) (*p_mask)(i, j) = w;
    }
}

void flatten_around_points_terrain_aware(Array                    &z,
                                         const std::vector<float> &xp,
                                         const std::vector<float> &yp,
                                         const std::vector<float> &zp,
                                         float                     radius,
                                         float                     slope_weight,
                                         float         uphill_weight,
                                         float         max_height_above,
                                         float         terrain_follow,
                                         float         strength,
                                         RadialProfile radial_profile,
                                         float         profile_param,
                                         Array        *p_mask,
                                         const UvRect &uv_rect)
{
  const std::vector<float> radii(xp.size(), radius);

  flatten_around_points_terrain_aware(z,
                                      xp,
                                      yp,
                                      zp,
                                      radii,
                                      slope_weight,
                                      uphill_weight,
                                      max_height_above,
                                      terrain_follow,
                                      strength,
                                      radial_profile,
                                      profile_param,
                                      p_mask,
                                      uv_rect);
}

} // namespace hmap
