/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <cmath>

#include "highmap/array.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/texture.hpp"

namespace hmap
{

Texture normal_map(const Array &array)
{
  if (!validate_non_empty(array)) return Texture();

  Texture nmap = Texture(array.shape, 3);

  Array dx = gradient_x(array) * array.shape.x;
  Array dy = gradient_y(array) * array.shape.y;

  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
    {
      glm::vec3 n = glm::vec3(-dx(i, j), -dy(i, j), 1.f);
      n /= std::hypot(n.x, n.y, n.z);

      nmap(i, j, 0) = 0.5f * (n.x + 1.f);
      nmap(i, j, 1) = 0.5f * (n.y + 1.f);
      nmap(i, j, 2) = 0.5f * (n.z + 1.f);
    }
  return nmap;
}

std::vector<float> normal_map_rgba(const Array &array)
{
  Texture            nmap = normal_map(array);
  const int          nx = array.shape.x;
  const int          ny = array.shape.y;
  std::vector<float> rgba(static_cast<size_t>(nx) * ny * 4);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const size_t idx = (static_cast<size_t>(j) * nx + i) * 4;
      rgba[idx + 0] = nmap(i, j, 0);
      rgba[idx + 1] = nmap(i, j, 1);
      rgba[idx + 2] = nmap(i, j, 2);
      rgba[idx + 3] = 1.0f;
    }

  return rgba;
}

Array normal_map_to_heightmap(const Texture &nmap)
{
  if (!validate_non_empty(nmap, 3)) return Array();

  glm::ivec2 shape(nmap.shape.x, nmap.shape.y);
  Array      z1(shape);
  Array      z2(shape);
  Array      dx(shape);
  Array      dy(shape);

  for (int j = 1; j < shape.y; ++j)
    for (int i = 1; i < shape.x; ++i)
    {
      float nz = std::max(1e-6f, 2.f * nmap(i, j, 2) - 1.f);
      dx(i, j) = -(2.f * nmap(i, j, 0) - 1.f) / nz;
      dy(i, j) = -(2.f * nmap(i, j, 1) - 1.f) / nz;
    }

  for (int j = 1; j < shape.y; ++j)
    for (int i = 1; i < shape.x; ++i)
    {
      z1(i, j) = z1(i, j - 1) + dy(i, j);
      z1(i, j) = z1(i - 1, j) + dx(i, j);
    }

  for (int j = 1; j < shape.y; ++j)
    for (int i = 1; i < shape.x; ++i)
    {
      z2(i, j) = z2(i - 1, j) + dx(i, j);
      z2(i, j) = z2(i, j - 1) + dy(i, j);
    }

  return z1 + z2;
}

Array normal_map_to_heightmap_poisson(const Texture &nmap,
                                      int            iterations,
                                      float          omega)
{
  if (!validate_non_empty(nmap, 3)) return Array();

  glm::ivec2 shape(nmap.shape.x, nmap.shape.y);
  Array      z1(shape);
  Array      z2(shape);
  Array      dx(shape);
  Array      dy(shape);

  for (int j = 1; j < shape.y; ++j)
    for (int i = 1; i < shape.x; ++i)
    {
      float nz = std::max(1e-6f, 2.f * nmap(i, j, 2) - 1.f);
      dx(i, j) = -(2.f * nmap(i, j, 0) - 1.f) / nz;
      dy(i, j) = -(2.f * nmap(i, j, 1) - 1.f) / nz;
    }

  Array rhs = divergence_from_gradients(dx, dy);

  Array out(shape);
  solve_poisson_gauss_seidel(rhs, out, iterations, omega);

  return out;
}

} // namespace hmap
