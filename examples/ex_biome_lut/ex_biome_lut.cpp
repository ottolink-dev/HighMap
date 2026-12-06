#include "highmap.hpp"

int main(void)
{
  const glm::ivec2 shape = {512, 512};

  // --- Define Biome LUT (e.g., temperature x moisture)

  hmap::BiomeLUT lut(2);
  lut.add(hmap::Biome("Desert"), 0.85f, 0.10f);
  lut.add(hmap::Biome("Savanna"), 0.80f, 0.40f);
  lut.add(hmap::Biome("Rainforest"), 0.85f, 0.85f);
  lut.add(hmap::Biome("Grassland"), 0.50f, 0.35f);
  lut.add(hmap::Biome("Temperate Forest"), 0.50f, 0.70f);
  lut.add(hmap::Biome("Tundra"), 0.15f, 0.25f);
  lut.add(hmap::Biome("Boreal Forest"), 0.20f, 0.65f);

  // --- Generate 2D LUT view using normalized coordinate arrays

  hmap::Array fx(shape);
  hmap::Array fy(shape);

  for (int j = 0; j < shape.y; ++j)
  {
    const float y = static_cast<float>(j) / static_cast<float>(shape.y - 1);

    for (int i = 0; i < shape.x; ++i)
    {
      const float x = static_cast<float>(i) / static_cast<float>(shape.x - 1);
      fx(i, j) = x;
      fy(i, j) = y;
    }
  }

  hmap::Array biome_ids = lut.eval(fx, fy);

  // --- Colorize using each biome's deterministic color

  hmap::Texture tex(shape, 3);
  const auto   &entries = lut.entries();

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const int       id = static_cast<int>(biome_ids(i, j));
      const glm::vec3 col = entries[id].biome.get_color();
      tex.set_pixel(i, j, {col.r, col.g, col.b});
    }

  tex.to_png("ex_biome_lut.png");

  // --- Soft biome blending using softmax weights and Texture mixing

  std::vector<hmap::Array>   weights = lut.eval_weights(fx, fy, 0.08f);
  std::vector<hmap::Texture> biome_texs;
  biome_texs.reserve(entries.size());

  for (size_t k = 0; k < entries.size(); ++k)
  {
    const glm::vec3 col = entries[k].biome.get_color();
    hmap::Texture   t(shape, 4);

    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
        t.set_pixel(i, j, {col.r, col.g, col.b, weights[k](i, j)});

    biome_texs.push_back(std::move(t));
  }

  std::vector<const hmap::Texture *> tex_ptrs;
  tex_ptrs.reserve(biome_texs.size());

  for (const auto &t : biome_texs)
    tex_ptrs.push_back(&t);

  hmap::Texture tex_soft = hmap::mix(tex_ptrs);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      tex_soft.channels[3](i, j) = 1.0f;

  tex_soft.to_png("ex_biome_lut_soft.png");

  // --- Spatially propagated biome map via Delaunay seeding

  hmap::BiomeLUT lut_baked(2);
  for (const auto &entry : entries)
  {
    hmap::Biome b = entry.biome;
    b.colors.base = b.get_color();
    lut_baked.add(b, entry.centroid, entry.weight);
  }

  hmap::BiomeField bf =
      lut_baked.bake_delaunay(fx, fy, 10000, 42u, 0.01f, 0, 0.f, 0.1f, 0.1f);

  bf.colors.base.to_png("ex_biome_lut_delaunay.png");

  return 0;
}
