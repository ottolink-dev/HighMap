// Derived from fogleman/hmm (MIT). See LICENSE.md and PROVENANCE.txt.
#pragma once
#include <utility>
#include <vector>

#include <glm/glm.hpp>
namespace hmap::detail::tiled
{
class Heightmap
{
public:
  Heightmap(int width, int height, const std::vector<float> &data)
      : m_Width(width), m_Height(height), m_Data(data)
  {
  }
  int Width() const
  {
    return m_Width;
  }
  int Height() const
  {
    return m_Height;
  }
  float At(int x, int y) const
  {
    return m_Data[y * m_Width + x];
  }
  float At(glm::ivec2 p) const
  {
    return At(p.x, p.y);
  }
  void ExcludeBoundary(bool value)
  {
    m_ExcludeBoundary = value;
  }
  std::pair<glm::ivec2, float> FindCandidate(glm::ivec2,
                                             glm::ivec2,
                                             glm::ivec2) const;

private:
  int                m_Width, m_Height;
  std::vector<float> m_Data;
  bool               m_ExcludeBoundary = false;
};

} // namespace hmap::detail::tiled
