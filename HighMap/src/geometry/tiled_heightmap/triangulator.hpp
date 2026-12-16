// Derived from fogleman/hmm (MIT). See LICENSE.md and PROVENANCE.txt.
#pragma once

#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include "heightmap.hpp"

namespace hmap::detail::tiled
{
class Triangulator
{
public:
  Triangulator(const std::shared_ptr<Heightmap> &heightmap);

  void RunFixedBoundary(float                          maxError,
                        const std::vector<glm::ivec2> &boundary);

  int NumPoints() const
  {
    return m_Points.size();
  }

  int NumTriangles() const
  {
    return m_Queue.size();
  }

  float Error() const;

  std::vector<glm::vec3> Points(const float zScale) const;

  std::vector<glm::ivec3> Triangles() const;

private:
  void Initialize();
  void InsertHullPoint(glm::ivec2 p);
  void SplitTriangle(int t, glm::ivec2 p);
  void Flush();

  void Step();

  int AddPoint(const glm::ivec2 point);

  int AddTriangle(const int a,
                  const int b,
                  const int c,
                  const int ab,
                  const int bc,
                  const int ca,
                  int       e);

  void Legalize(const int a);

  void QueuePush(const int t);
  int  QueuePop();
  int  QueuePopBack();
  void QueueRemove(const int t);
  bool QueueLess(const int i, const int j) const;
  void QueueSwap(const int i, const int j);
  void QueueUp(const int j0);
  bool QueueDown(const int i0, const int n);

  std::shared_ptr<Heightmap> m_Heightmap;

  std::vector<glm::ivec2> m_Points;

  std::vector<int> m_Triangles;
  std::vector<int> m_Halfedges;

  std::vector<glm::ivec2> m_Candidates;
  std::vector<float>      m_Errors;
  std::vector<int>        m_QueueIndexes;

  std::vector<int> m_Queue;

  std::vector<int> m_Pending;
};

} // namespace hmap::detail::tiled
