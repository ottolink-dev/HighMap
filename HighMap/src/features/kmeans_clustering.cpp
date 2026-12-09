/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/geometry/point.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

#include "dkm.hpp"

#include <format>

namespace hmap
{

namespace
{

// dkm::kmeans_lloyd with a given seed: the same starting means, iterations
// and result, the loops over the points shared between the threads
template <size_t N>
std::tuple<std::vector<std::array<float, N>>, std::vector<std::uint32_t>>
kmeans_lloyd(const std::vector<std::array<float, N>> &data,
             std::uint32_t                            k,
             std::uint64_t                            seed)
{
  const std::int64_t n = (std::int64_t)data.size();
  const bool         use_threads = !in_concurrent_tile_worker();

  // --- starting means (k-means++, as dkm::details::random_plusplus): only
  // the last mean can bring a point closer to the means already there

  std::vector<std::array<float, N>> means;

  if (std::all_of(data.begin(),
                  data.end(),
                  [&data](const std::array<float, N> &a)
                  { return a == data[0]; }))
    means.assign(k, data[0]);
  else
  {
    std::linear_congruential_engine<std::uint64_t,
                                    6364136223846793005,
                                    1442695040888963407,
                                    std::numeric_limits<std::uint64_t>::max()>
        rand_engine(seed);

    std::uniform_int_distribution<size_t> uniform_generator(0, n - 1);
    means.push_back(data[uniform_generator(rand_engine)]);

    std::vector<float> distances(n);

    for (std::uint32_t count = 1; count < k; ++count)
    {
#pragma omp parallel for if (use_threads)
      for (std::int64_t i = 0; i < n; ++i)
      {
        float d = dkm::details::distance_squared(data[i], means.back());
        if (count == 1 || d < distances[i]) distances[i] = d;
      }

      std::discrete_distribution<size_t> generator(distances.begin(),
                                                   distances.end());
      means.push_back(data[generator(rand_engine)]);
    }
  }

  // --- Lloyd iterations, until the means do not move anymore

  std::vector<std::uint32_t>        clusters(n);
  std::vector<std::array<float, N>> old_means;
  std::vector<std::array<float, N>> old_old_means;

  do
  {
#pragma omp parallel for if (use_threads)
    for (std::int64_t i = 0; i < n; ++i)
      clusters[i] = dkm::details::closest_mean(data[i], means);

    old_old_means = std::move(old_means);
    old_means = means;

    // one cluster per thread, its points summed in their order (float
    // count included) as dkm::details::calculate_means does
#pragma omp parallel for schedule(dynamic) if (use_threads)
    for (int c = 0; c < (int)k; ++c)
    {
      std::array<float, N> sum = {};
      float                count = 0.f;

      for (std::int64_t i = 0; i < n; ++i)
        if (clusters[i] == (std::uint32_t)c)
        {
          count += 1.f;
          for (size_t r = 0; r < N; ++r)
            sum[r] += data[i][r];
        }

      if (count == 0.f) continue;

      for (size_t r = 0; r < N; ++r)
        means[c][r] = sum[r] / count;
    }
  } while (means != old_means && means != old_old_means);

  return {means, clusters};
}

} // namespace

Array kmeans_clustering2(const Array        &array1,
                         const Array        &array2,
                         int                 nclusters,
                         std::vector<Array> *p_scoring,
                         Array              *p_aggregate_scoring,
                         glm::vec2           weights,
                         std::uint32_t       seed)
{
  if (!validate_non_empty(array1) || !validate_same_shape(array1, array2))
    return Array();

  glm::ivec2 shape = array1.shape;
  Array      kmeans = Array(shape); // output

  // recast data
  std::vector<std::array<float, 2>> data = {};
  data.resize(shape.x * shape.y);

  for (int j = 0; j < shape.y; j++)
    for (int i = 0; i < shape.x; i++)
    {
      int k = i + j * shape.x;
      data[k][0] = weights.x * array1(i, j);
      data[k][1] = weights.y * array2(i, j);
    }

  auto dkm = kmeans_lloyd(data, nclusters, seed);

  // modify labelling to ensure it remains fairly consistent when the
  // data are modified (centroid are sorted by their coordinates)
  std::vector<int>   isort_rev(nclusters);
  std::vector<Point> centroids = {};

  for (auto &p : std::get<0>(dkm))
    centroids.push_back(Point(p[0], p[1]));

  sort_points(centroids);

  // TODO dirty
  for (int i = 0; i < nclusters; i++)
    for (int j = 0; j < nclusters; j++)
      if ((centroids[i].x == std::get<0>(dkm)[j][0]) &
          (centroids[i].y == std::get<0>(dkm)[j][1]))
        isort_rev[j] = i;

  for (size_t k = 0; k < std::get<1>(dkm).size(); k++)
  {
    int j = int(k / shape.x);
    int i = k - j * shape.x;
    kmeans(i, j) = isort_rev[std::get<1>(dkm)[k]];
  }

  // --- compute a score of belonging to a given cluster (see
  // https://datascience.stackexchange.com/questions/14435)

  // those scores are necessary for the aggregate score. If only the
  // aggregate score is requested, then work on a local vector, if
  // not, work on the input score vector of arrays
  std::vector<Array>  scores = {};
  std::vector<Array> *p_working_scores;

  if (p_scoring)
    p_working_scores = p_scoring;
  else
    p_working_scores = &scores;

  if (p_scoring || p_aggregate_scoring)
  {
    p_working_scores->clear();
    p_working_scores->reserve(nclusters);
    for (int r = 0; r < nclusters; r++)
      p_working_scores->push_back(Array(shape));

#pragma omp parallel for if (!in_concurrent_tile_worker())
    for (int j = 0; j < shape.y; j++)
      for (int i = 0; i < shape.x; i++)
      {
        int k = i + j * shape.x; // linear index

        // normalization factor
        float sum = 0.f;
        for (int r = 0; r < nclusters; r++)
          sum += 1.f / std::hypot(data[k][0] - centroids[r].x,
                                  data[k][1] - centroids[r].y);

        // compute score for each cluster
        for (int r = 0; r < nclusters; r++)
        {
          float score = 1.f / std::hypot(data[k][0] - centroids[r].x,
                                         data[k][1] - centroids[r].y);
          score /= sum;
          p_working_scores->at(r)(i, j) = score;
        }
      }
  }

  // --- compute an aggregate score

  if (p_aggregate_scoring)
  {
    *p_aggregate_scoring = Array(shape);

#pragma omp parallel for if (!in_concurrent_tile_worker())
    for (int j = 0; j < shape.y; j++)
      for (int i = 0; i < shape.x; i++)
      {
        float max = 0.f;
        int   rmax = 0;
        for (int r = 0; r < nclusters; r++)
          if (p_working_scores->at(r)(i, j) > max)
          {
            max = p_working_scores->at(r)(i, j);
            rmax = r;
          }

        (*p_aggregate_scoring)(i, j) = ((float)rmax + max) / (float)nclusters;
      }
  }

  return kmeans;
}

Array kmeans_clustering3(const Array        &array1,
                         const Array        &array2,
                         const Array        &array3,
                         int                 nclusters,
                         std::vector<Array> *p_scoring,
                         Array              *p_aggregate_scoring,
                         glm::vec3           weights,
                         std::uint32_t       seed)
{
  if (!validate_non_empty(array1) || !validate_same_shape(array1, array2) ||
      !validate_same_shape(array1, array3))
    return Array();

  glm::ivec2 shape = array1.shape;
  Array      kmeans = Array(shape); // output

  // recast data
  std::vector<std::array<float, 3>> data = {};
  data.resize(shape.x * shape.y);

  for (int j = 0; j < shape.y; j++)
    for (int i = 0; i < shape.x; i++)
    {
      int k = i + j * shape.x;
      data[k][0] = weights.x * array1(i, j);
      data[k][1] = weights.y * array2(i, j);
      data[k][2] = weights.z * array3(i, j);
    }

  auto dkm = kmeans_lloyd(data, nclusters, seed);

  // modify labelling to ensure it remains fairly consistent when the
  // data are modified (centroid are sorted by their coordinates)
  std::vector<int>   isort_rev(nclusters);
  std::vector<Point> centroids = {};

  for (auto &p : std::get<0>(dkm))
    centroids.push_back(Point(p[0], p[1], p[2]));

  sort_points(centroids);

  // TODO dirty
  for (int i = 0; i < nclusters; i++)
    for (int j = 0; j < nclusters; j++)
      if ((centroids[i].x == std::get<0>(dkm)[j][0]) &
          (centroids[i].y == std::get<0>(dkm)[j][1]) &
          (centroids[i].v == std::get<0>(dkm)[j][2]))
        isort_rev[j] = i;

  for (size_t k = 0; k < std::get<1>(dkm).size(); k++)
  {
    int j = int(k / shape.x);
    int i = k - j * shape.x;
    kmeans(i, j) = isort_rev[std::get<1>(dkm)[k]];
  }

  // --- compute a score of belonging to a given cluster (see
  // https://datascience.stackexchange.com/questions/14435)

  std::vector<Array>  scores = {};
  std::vector<Array> *p_working_scores;

  if (p_scoring)
    p_working_scores = p_scoring;
  else
    p_working_scores = &scores;

  if (p_scoring || p_aggregate_scoring)
  {
    p_working_scores->reserve(nclusters);
    for (int r = 0; r < nclusters; r++)
      p_working_scores->push_back(Array(shape));

#pragma omp parallel for if (!in_concurrent_tile_worker())
    for (int i = 0; i < shape.x; i++)
      for (int j = 0; j < shape.y; j++)
      {
        int k = i + j * shape.x; // linear index

        // normalization factor
        float sum = 0.f;
        for (int r = 0; r < nclusters; r++)
          sum += 1.f / std::pow(std::hypot(data[k][0] - centroids[r].x,
                                           data[k][1] - centroids[r].y,
                                           data[k][2] - centroids[r].v),
                                2);

        // compute score for each cluster
        for (int r = 0; r < nclusters; r++)
        {
          float score = 1.f / std::pow(std::hypot(data[k][0] - centroids[r].x,
                                                  data[k][1] - centroids[r].y,
                                                  data[k][2] - centroids[r].v),
                                       2);
          score /= sum;
          p_working_scores->at(r)(i, j) = score;
        }
      }
  }

  // --- compute an aggregate score

  if (p_aggregate_scoring)
  {
    *p_aggregate_scoring = Array(shape);

#pragma omp parallel for if (!in_concurrent_tile_worker())
    for (int i = 0; i < shape.x; i++)
      for (int j = 0; j < shape.y; j++)
      {
        float max = 0.f;
        int   rmax = 0;
        for (int r = 0; r < nclusters; r++)
          if (p_working_scores->at(r)(i, j) > max)
          {
            max = p_working_scores->at(r)(i, j);
            rmax = r;
          }

        (*p_aggregate_scoring)(i, j) = ((float)rmax + max) / (float)nclusters;
      }
  }

  return kmeans;
}

} // namespace hmap
