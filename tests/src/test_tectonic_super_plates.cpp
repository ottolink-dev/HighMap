/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include "highmap.hpp"

#include <gtest/gtest.h>

TEST(TectonicSuperPlates, BasicGeneration)
{
  glm::ivec2  shape(128, 128);
  hmap::Array cont_mask;
  hmap::Array ranges;
  hmap::Array faults;
  hmap::Array sp_id;

  hmap::Array h = hmap::tectonic_super_plates(shape,
                                              24,
                                              42,
                                              0.42f,
                                              3,
                                              1.0f,
                                              0.06f,
                                              nullptr,
                                              nullptr,
                                              &cont_mask,
                                              &ranges,
                                              &faults,
                                              &sp_id);

  EXPECT_EQ(h.shape, shape);
  EXPECT_EQ(cont_mask.shape, shape);
  EXPECT_EQ(ranges.shape, shape);
  EXPECT_EQ(faults.shape, shape);
  EXPECT_EQ(sp_id.shape, shape);

  // determinism check
  hmap::Array h2 = hmap::tectonic_super_plates(shape, 24, 42);
  EXPECT_FLOAT_EQ(h(64, 64), h2(64, 64));

  // non-trivial output
  EXPECT_GT(h.max(), h.min());
}
