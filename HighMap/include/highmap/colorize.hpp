/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file colorize.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Header file for functions related to applying colorization and
 * hillshading.
 *
 * This file contains the declarations of functions that are used to apply
 * colorization and hillshading effects to images and arrays. The functions
 * allow for creating grayscale, histogram-based, and colored images from
 * elevation data and other input arrays.
 *
 * @copyright Copyright (c) 2023 Otto Link
 */
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/texture.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

/**
 * @brief What hmap::rock_colorize shows.
 */
enum RockColoring : int
{
  RKC_COVER,     ///< Rocks over the bare ground.
  RKC_DEPTH,     ///< Rock height/thickness as a color ramp over the bare ground.
  RKC_PROCESSES, ///< Steepness/talus zones, overlap piling and optional density.
};

/**
 * @brief What hmap::sand_colorize shows.
 */
enum SandColoring : int
{
  SDC_COVER,     ///< Sand over the bare bedrock.
  SDC_DEPTH,     ///< Sand thickness as a color ramp over the bare bedrock.
  SDC_PROCESSES, ///< Slipfaces, bedrock abrasion and anchoring vegetation.
};

/**
 * @brief What hmap::snow_colorize shows.
 */
enum SnowpackColoring : int
{
  SPC_COVER,     ///< Snow over the bare ground.
  SPC_DEPTH,     ///< Snow depth as a color ramp over the bare ground.
  SPC_PROCESSES, ///< Wind drifts, avalanche deposits and release zones.
};

/**
 * @enum MixMethod
 * @brief Methods for mixing/blending texture colors.
 *
 * @example ex_mixbox.cpp This example shows the visual differences between
 * linear, square-root, and physical pigment-based (Mixbox) color blending.
 *
 * Output results:
 * @image html ex_mixbox_linear.png "Linear Blending"
 * @image html ex_mixbox_sqrt.png "Square-root Average Blending"
 * @image html ex_mixbox_mixbox.png "Mixbox Blending"
 */
enum MixMethod : int
{
  MM_LINEAR,   ///< Linear RGB mixing.
  MM_SQRT_AVG, ///< Square-root average mixing.
  MM_MIXBOX    ///< Physical pigment-based mixing (Mixbox).
};

enum NormalMapBlendingMethod : int
{
  NMAP_LINEAR,
  NMAP_DERIVATIVE,
  NMAP_UDN,
  NMAP_UNITY,
  NMAP_WHITEOUT
};

static std::map<std::string, int> normal_map_blending_method_as_string = {
    {"Linear", NMAP_LINEAR},
    {"Partial derivative", NMAP_DERIVATIVE},
    {"Unreal Developer Network", NMAP_UDN},
    {"Unity", NMAP_UNITY},
    {"Whiteout", NMAP_WHITEOUT},
};

struct ColorAdjust
{
  float in_min = 0.0f;
  float in_max = 1.0f;
  float exposure = 0.0f;
  float contrast = 1.0f;
  float saturation = 1.0f;
  float temperature = 0.0f;
  float gamma = 1.f;
  float dither_amp = 0.f;
  float shade = 0.0f;
  bool  filmic_tonemap = false;
  bool  aces_tonemap = false;
  bool  agx_tonemap = false;
};

struct TerrainTextureParams
{
  glm::vec3 base = {0.38f, 0.44f, 0.29f};
  glm::vec3 dry = {0.60f, 0.58f, 0.42f};
  glm::vec3 subsoil = {0.64f, 0.55f, 0.43f};
  glm::vec3 sediment = {0.80f, 0.76f, 0.68f};
  glm::vec3 cliff = {0.53f, 0.50f, 0.46f};
  glm::vec3 ridge = {0.71f, 0.70f, 0.68f};
  glm::vec3 cover = {0.94f, 0.95f, 0.97f};
  float     rock_talus = 0.003f;
  float     rock_edge = 0.15f;
  float     strata = 0.35f;
  float     streaks = 0.8f;
  int       streak_length = 60;
  float     flow = 0.8f;
  float     flow_width = 0.5f;
  float     deposition = 0.5f;
  float     snow_line = 0.85f;
  float     snow_amount = 0.f;
  uint32_t  seed = 0;
  float     noise_scale = 1.f;
  float     color_noise = 1.f;
  float     detail = 1.f;
  float     cavity = 0.6f;
  int       ir_region = 50;
};

/**
 * @enum Cmap
 * @brief Enumeration for different colormap types.
 *
 * This enumeration is defined in the highmap/colormap.hpp file and is used for
 * selecting the colormap to be applied during colorization.
 */
enum Cmap : int; // highmap/colormap.hpp

/**
 * @brief Apply hillshading to a Tensor image.
 *
 * This function applies a hillshading effect to the provided tensor image using
 * the elevation data in the input array. The effect is controlled by the power
 * exponent and can be scaled by specifying the minimum and maximum values.
 *
 * @param img      Input image represented as a Tensor.
 * @param array    Elevation data used to generate the hillshading effect.
 * @param vmin     Minimum value for scaling the hillshading effect (default is
 *                 0.f).
 * @param vmax     Maximum value for scaling the hillshading effect (default is
 *                 1.f).
 * @param exponent Power exponent applied to the hillshade values (default is
 *                 1.f).
 */
void apply_hillshade(Texture     &img,
                     const Array &array,
                     float        vmin = 0.f,
                     float        vmax = 1.f,
                     float        exponent = 1.f);

/**
 * @brief Apply hillshading to an 8-bit image.
 *
 * This function applies a hillshading effect to a vector of 8-bit image data.
 * The effect is computed based on the elevation data in the input array. The
 * image can be either RGB or RGBA format depending on the is_img_rgba flag.
 *
 * @param img         Input image represented as a vector of 8-bit data.
 * @param array       Elevation data used to generate the hillshading effect.
 * @param vmin        Minimum value for scaling the hillshading effect (default
 *                    is 0.f).
 * @param vmax        Maximum value for scaling the hillshading effect (default
 *                    is 1.f).
 * @param exponent    Power exponent applied to the hillshade values (default is
 *                    1.f).
 * @param is_img_rgba Boolean flag indicating if the input image has an alpha
 *                    channel (default is false).
 */
void apply_hillshade(std::vector<uint8_t> &img,
                     const Array          &array,
                     float                 vmin = 0.f,
                     float                 vmax = 1.f,
                     float                 exponent = 1.f,
                     bool                  is_img_rgba = false);

/**
 * @brief Apply color correction and tonemapping to RGB arrays.
 *
 * Performs per-pixel adjustments including levels, exposure, tonemapping
 * (Reinhard, ACES, or AGX), contrast, saturation, temperature, gamma, and
 * optional dithering.
 *
 * @param r           Red channel array (modified in place).
 * @param g           Green channel array (modified in place).
 * @param b           Blue channel array (modified in place).
 * @param param       Color adjustment parameters.
 * @param dither_seed Seed used for dithering noise.
 *
 * **Example**
 * @include ex_color_adjust.cpp
 *
 * **Result**
 * @image html ex_color_adjust.png
 */
void color_adjust(Array      &r,
                  Array      &g,
                  Array      &b,
                  ColorAdjust param,
                  glm::ivec2  dither_seed);

/**
 * @brief Create a mask of pixels matching a target color within a tolerance.
 *
 * @param  r         Red channel array.
 * @param  g         Green channel array.
 * @param  b         Blue channel array.
 * @param  color     Target RGB color.
 * @param  tolerance Allowed color difference (0 = exact match).
 *
 * @return           Array Mask array (1 for match, 0 otherwise), same size as
 *                   inputs.
 *
 * **Example**
 * @include ex_color_match_mask.cpp
 *
 * **Result**
 * @image html ex_color_match_mask.png
 *
 * See unit tests: @ref test_color_match_mask.cpp
 */
Array color_match_mask(const Array     &r,
                       const Array     &g,
                       const Array     &b,
                       const glm::vec3 &color,
                       float            tolerance = 0.f);

/**
 * @brief Apply colorization to an array.
 *
 * This function applies a colormap to the input array and optionally applies
 * hillshading and noise. The colorization can be reversed, and the function
 * returns a Tensor representing the colorized image.
 *
 * @param  array       Input array to be colorized.
 * @param  vmin        Minimum value for scaling the colormap.
 * @param  vmax        Maximum value for scaling the colormap.
 * @param  cmap        Colormap to be applied (using the Cmap enum).
 * @param  hillshading Boolean flag to apply hillshading.
 * @param  reverse     Boolean flag to reverse the colormap (default is false).
 * @param  p_noise     Optional pointer to a noise array (default is nullptr).
 * @return             Tensor Colorized Tensor image.
 */
Texture colorize(const Array &array,
                 float        vmin,
                 float        vmax,
                 int          cmap,
                 bool         hillshading,
                 bool         reverse = false,
                 const Array *p_noise = nullptr);

/**
 * @brief Colorize a scalar field into a Texture using a custom colormap.
 *
 * @param  array           Input scalar values.
 * @param  vmin            Lower bound for normalization.
 * @param  vmax            Upper bound for normalization.
 * @param  positions       Normalized color positions.
 * @param  colormap_colors RGB(A) colors per position.
 * @param  reverse         Reverse colormap mapping.
 * @param  p_noise         Optional noise for dithering.
 * @return                 Colorized Texture.
 *
 * **Example**
 * @include ex_texture_mix_luminance.cpp
 *
 * @see                    tests/src/test_texture.cpp
 *                         (TextureColorize.CustomColormapAndOperations)
 */
Texture colorize(const Array                  &array,
                 float                         vmin,
                 float                         vmax,
                 const std::vector<float>     &positions,
                 const std::vector<glm::vec3> &colormap_colors,
                 bool                          reverse = false,
                 const Array                  *p_noise = nullptr);

/**
 * @brief Colorize two scalar fields into a Texture using two custom colormaps
 * and a color mixing method.
 *
 * Each scalar field is independently normalized using its corresponding range
 * and mapped to a color using its custom colormap. The two resulting colors are
 * then combined according to the specified mixing method.
 *
 * @param  a1               First input scalar field.
 * @param  a2               Second input scalar field.
 * @param  range1           Lower and upper bounds for normalization of the
 *                          first field.
 * @param  range2           Lower and upper bounds for normalization of the
 *                          second field.
 * @param  positions1       Normalized color positions for the first colormap.
 * @param  positions2       Normalized color positions for the second colormap.
 * @param  colormap_colors1 RGB colors for the first colormap.
 * @param  colormap_colors2 RGB colors for the second colormap.
 * @param  method           Method used to mix the two resulting colors.
 * @param  reverse1         Reverse the first colormap mapping.
 * @param  reverse2         Reverse the second colormap mapping.
 * @param  p_noise1         Optional noise added to the first scalar field
 *                          before normalization.
 * @param  p_noise2         Optional noise added to the second scalar field
 *                          before normalization.
 * @return                  Colorized Texture containing the mixed colors.
 *
 * **Example**
 * @include ex_texture_colorize_bivariate.cpp
 *
 * **Result**
 * @image html ex_colorize_bivariate0.png
 * @image html ex_colorize_bivariate1.png
 *
 * @see                     tests/src/test_texture.cpp
 */
Texture colorize_bivariate(const Array                  &a1,
                           const Array                  &a2,
                           const glm::vec2               range1,
                           const glm::vec2               range2,
                           const std::vector<float>     &positions1,
                           const std::vector<float>     &positions2,
                           const std::vector<glm::vec3> &colormap_colors1,
                           const std::vector<glm::vec3> &colormap_colors2,
                           MixMethod                     method = MM_SQRT_AVG,
                           bool                          reverse1 = false,
                           bool                          reverse2 = false,
                           const Array                  *p_noise1 = nullptr,
                           const Array                  *p_noise2 = nullptr);

/**
 * @brief Colorizes two scalar fields using a 2D Texture colormap.
 *
 * Each scalar field is independently normalized using its corresponding range
 * and clamped to [0, 1]. The normalized values of `a1` and `a2` are used as
 * `(u, v)` coordinates to sample the input `colormap` texture via bilinear
 * interpolation.
 *
 * @param  a1       First input scalar field (defines `u` coordinate).
 * @param  a2       Second input scalar field (defines `v` coordinate).
 * @param  range1   Lower and upper bounds for normalization of the first field.
 * @param  range2   Lower and upper bounds for normalization of the second
 *                  field.
 * @param  colormap 2D Texture used as a bivariate colormap.
 * @param  p_noise1 Optional noise added to the first scalar field before
 *                  normalization.
 * @param  p_noise2 Optional noise added to the second scalar field before
 *                  normalization.
 * @return          Colorized Texture sampled from `colormap`.
 */
Texture colorize_bivariate(const Array    &a1,
                           const Array    &a2,
                           const glm::vec2 range1,
                           const glm::vec2 range2,
                           const Texture  &colormap,
                           const Array    *p_noise1 = nullptr,
                           const Array    *p_noise2 = nullptr);

/**
 * @brief Convert an array to a grayscale image.
 *
 * This function converts the input array to an 8-bit grayscale Texture image.
 *
 * @param  array Input array.
 * @return       Texture Grayscale Texture image.
 */
Texture colorize_grayscale(const Array &array);

/**
 * @brief Convert an array to a histogram-based grayscale image.
 *
 * This function converts the input array to an 8-bit grayscale Texture image
 * using a histogram-based method for enhanced contrast.
 *
 * @param  array Input array.
 * @return       Texture Grayscale Texture image with histogram-based contrast.
 */
Texture colorize_histogram(const Array &array);

/**
 * @brief Visualize a 2D vector field using Line Integral Convolution (LIC).
 *
 * Integrates streamlines forward and backward from each pixel using 2nd-order
 * Runge-Kutta stepping over a white-noise texture (or optional @p p_noise),
 * weighted by a Hann window along arc length, and maps the resulting vector
 * magnitude to @p cmap modulated by the LIC streak contrast.
 *
 * @param  u             X-component of the 2D vector field.
 * @param  v             Y-component of the 2D vector field.
 * @param  kernel_length Half-length of streamline integration (in pixels).
 * @param  step_size     Integration step size (in pixels).
 * @param  contrast      Strength of LIC streak modulation in [0, 1].
 * @param  cmap          Colormap applied to vector magnitude (default:
 *                       Cmap::JET, i.e., 4; use Cmap::GRAY for grayscale).
 * @param  reverse       Reverse colormap mapping if true.
 * @param  seed          Random seed for internal white-noise generation.
 * @param  p_noise       Optional custom input noise array (same shape as
 *                          @p u).
 * @param  p_color_field Optional scalar field used for colormap lookup instead
 *                       of vector magnitude (same shape as @p u).
 * @return               3-channel RGB Texture visualizing streamlines and speed
 *                       (or @p p_color_field).
 *
 * **Example**
 * @include ex_wind_simulation.cpp
 */
Texture colorize_lic(const Array  &u,
                     const Array  &v,
                     float         kernel_length = 16.f,
                     float         step_size = 0.5f,
                     float         contrast = 0.65f,
                     int           cmap = 4,
                     bool          reverse = false,
                     std::uint32_t seed = 1,
                     const Array  *p_noise = nullptr,
                     const Array  *p_color_field = nullptr);

/**
 * @brief Colorizes a slope height heatmap based on the gradient norms of a
 * given array.
 *
 * This function computes a colorized heatmap using a two-dimensional histogram
 * that considers the gradient norm of the input array. It normalizes both the
 * input array values and their corresponding gradient norms, calculates a 2D
 * histogram, and then applies a colormap to visualize the heatmap.
 *
 * @param  array The input array for which the slope height heatmap is computed.
 *               This should be a 2D array representing height values.
 * @param  cmap  An integer representing the colormap to be used for
 *               colorization. Colormap options depend on the colorization
 *               function used internally.
 *
 * @return       Texture representing the colorized heatmap, which visualizes
 *               the distribution of height values and their corresponding
 *               gradient norms.
 *
 * @details
 * - The function normalizes the height values and gradient norms independently
 * using the minimum and maximum values.
 * - A 2D histogram is constructed, where each bin corresponds to a pair of
 * normalized height and gradient values.
 * - The colormap is then applied to this histogram to produce a colorized
 * output.
 *
 * @note If the input array has a constant value (i.e., min == max), no
 * normalization is applied, and the function may not produce meaningful
 * results.
 *
 * @warning Ensure that the input array is non-empty and has valid dimensions.
 *
 * **Example**
 * @include ex_colorize_slope_height_heatmap.cpp
 *
 * **Result**
 * @image html ex_colorize_slope_height_heatmap.png
 */
Texture colorize_slope_height_heatmap(const Array &array, int cmap);

/**
 * @brief Combine two arrays into a colored image.
 *
 * This function takes two input arrays and combines them into a single 8-bit
 * colored Texture image. The resulting image uses the data from both arrays to
 * create a composite color representation.
 *
 * @param  array1 First input array.
 * @param  array2 Second input array.
 * @return        Texture Colorized Texture image.
 *
 * **Example**
 * @include ex_colorize_vec2.cpp
 *
 * **Result**
 * @image html ex_colorize_vec2.png
 */
Texture colorize_vec2(const Array &array1, const Array &array2);

/**
 * @brief Converts an HSV color to RGB.
 *
 * @param  h Hue in [0, 1).
 * @param  s Saturation in [0, 1].
 * @param  v Value in [0, 1].
 * @return   RGB color in [0, 1]^3.
 */
glm::vec3 hsv_to_rgb(float h, float s, float v);

/**
 * @brief Compute luminance from a Texture.
 *
 * Computes a grayscale luminance array from the RGB channels of a texture.
 *
 * @param  tex Input texture (expects at least 3 channels).
 * @return     Luminance Array.
 *
 * **Example**
 * @include ex_texture_mix_luminance.cpp
 *
 * @include ex_mixbox.cpp
 *
 * **Result**
 * @image html ex_mixbox_linear.png
 * @image html ex_mixbox_mixbox.png
 * @image html ex_mixbox_sqrt.png
 *
 * @see        tests/src/test_texture.cpp
 *             (TextureColorize.CustomColormapAndOperations)
 */
Array luminance(const Texture &tex);

/**
 * @brief Mix two textures into an output texture.
 * @param  tex1   First input texture.
 * @param  tex2   Second input texture.
 * @param  method Mixing method to use.
 * @return        Mixed Texture.
 *
 * **Example**
 * @include ex_texture_mix_luminance.cpp
 *
 * @include ex_mixbox.cpp
 *
 * **Result**
 * @image html ex_mixbox_linear.png
 * @image html ex_mixbox_mixbox.png
 * @image html ex_mixbox_sqrt.png
 *
 * @see           tests/src/test_texture.cpp
 *                (TextureColorize.CustomColormapAndOperations)
 */
Texture mix(const Texture &tex1,
            const Texture &tex2,
            MixMethod      method = MM_SQRT_AVG);

/**
 * @brief Mix two textures based on a transparency mask.
 *
 * Blends @p tex1 and @p tex2 according to the values in @p mask. When mask is
 * 0, @p tex1 is selected; when mask is 1, @p tex2 is selected. If @p gain is
 * different from 1.0, a gain curve is applied to the mask beforehand.
 *
 * @param  tex1   First input texture (background).
 * @param  tex2   Second input texture (foreground).
 * @param  mask   Transparency mask array with values in [0, 1].
 * @param  method Mixing method to use (default: MM_SQRT_AVG).
 * @param  gain   Gain factor applied to the mask when != 1.0 (default: 1.0).
 * @return        Mixed Texture.
 */
Texture mix(const Texture &tex1,
            const Texture &tex2,
            const Array   &mask,
            MixMethod      method = MM_SQRT_AVG,
            float          gain = 1.f);

/**
 * @brief Mix a list of textures sequentially.
 * @param  texs   Input list of textures.
 * @param  method Mixing method to use.
 * @return        Mixed Texture.
 */
Texture mix(const std::vector<const Texture *> &texs,
            MixMethod                           method = MM_SQRT_AVG);

/**
 * @brief Mix a list of textures sequentially, the 4 channels of each texture
 * given as arrays: the same result as mix(texs, method) on these textures,
 * without copying them.
 * @param  texs   Input list of textures, texs[t][c] being the channel c of the
 *                texture t.
 * @param  method Mixing method to use.
 * @return        Mixed Texture.
 */
Texture mix(const std::vector<std::array<const Array *, 4>> &texs,
            MixMethod method = MM_SQRT_AVG);

/**
 * @brief Mix two textures with a mask, the 4 channels of each texture given as
 * arrays: the same result as mix(tex1, tex2, mask, method, gain) on these
 * textures, without copying them.
 * @param  tex1   First texture, tex1[c] being its channel c.
 * @param  tex2   Second texture.
 * @param  mask   Mixing ratio (0: tex1, 1: tex2).
 * @param  method Mixing method to use.
 * @param  gain   Gain applied to the mask.
 * @return        Mixed Texture.
 */
Texture mix(const std::array<const Array *, 4> &tex1,
            const std::array<const Array *, 4> &tex2,
            const Array                        &mask,
            MixMethod                           method = MM_SQRT_AVG,
            float                               gain = 1.f);

/**
 * @brief Blend two normal maps into a single output normal map.
 *
 * Combines a base normal map with a detail normal map using the specified
 * blending method and scaling factor.
 *
 * @param  nmap_base       Base normal map texture.
 * @param  nmap_detail     Detail normal map texture.
 * @param  detail_scaling  Strength of the detail normal map.
 * @param  blending_method Normal map blending method.
 * @return                 Blended Texture normal map.
 *
 * @see                    tests/src/test_texture.cpp
 *                         (TextureColorize.CustomColormapAndOperations)
 */
Texture mix_normal_map(const Texture          &nmap_base,
                       const Texture          &nmap_detail,
                       float                   detail_scaling,
                       NormalMapBlendingMethod blending_method);

/**
 * @brief mix_normal_map() on channels given as arrays (base: 3 or 4 channels,
 * the fourth one being the alpha; detail: at least 3), without first copying
 * them into textures.
 *
 * @param  nmap_base       Channels of the base normal map.
 * @param  nmap_detail     Channels of the detail normal map.
 * @param  detail_scaling  Strength of the detail normal map.
 * @param  blending_method Normal map blending method.
 * @return                 Blended Texture normal map.
 */
Texture mix_normal_map(const std::vector<const Array *> &nmap_base,
                       const std::vector<const Array *> &nmap_detail,
                       float                             detail_scaling,
                       NormalMapBlendingMethod           blending_method);

/**
 * @brief Color view of a projected RockField heightmap, meant for inspection.
 *
 * @param  z                  Total terrain elevation (terrain + rock
 *                            elevation).
 * @param  rock_elevation     Rock height/thickness returned by
 *                            RockField::to_heightmap.
 * @param  coverage           Rock cover mask in [0, 1] (e.g. `p_rock_map` from
 *                            RockField::to_heightmap).
 * @param  height_ref         Reference rock height, used to scale color ramps.
 * @param  repose_slope       Repose slope of talus/rocks, rise over run
 *                            (~tan(35°)
 *                            = 0.7).
 * @param  coloring           What to show.
 * @param  p_density          Optional rock placement/emission density mask in
 *                            [0, 1] (for RKC_PROCESSES).
 * @param  rock_color         Color of the rocks.
 * @param  ground_color       Color of the bare ground.
 * @param  region             Normalized UV-domain tile descriptor.
 * @param  transparent_ground If true, bare ground is transparent (alpha set
 *                            from @p coverage) and RGB contains only the rock
 *                            color without ground blending.
 * @return                    RGBA texture.
 */
Texture rock_colorize(const Array  &z,
                      const Array  &rock_elevation,
                      const Array  &coverage,
                      float         height_ref,
                      float         repose_slope = 0.7f,
                      RockColoring  coloring = RKC_COVER,
                      const Array  *p_density = nullptr,
                      glm::vec3     rock_color = {0.52f, 0.50f, 0.47f},
                      glm::vec3     ground_color = {0.38f, 0.34f, 0.28f},
                      const UvTile &region = UvTile::dummy(),
                      bool          transparent_ground = false);

/**
 * @brief Color view of a projected RockField heightmap (derives ground cover
 * from rock elevation).
 *
 * @param  z                  Total terrain elevation (terrain + rock
 *                            elevation).
 * @param  rock_elevation     Rock height/thickness returned by
 *                            RockField::to_heightmap.
 * @param  height_ref         Reference rock height, used to scale cover and
 *                            color ramps.
 * @param  repose_slope       Repose slope of talus/rocks, rise over run
 *                            (~tan(35°) = 0.7).
 * @param  coloring           What to show.
 * @param  p_density          Optional rock placement/emission density mask in
 *                            [0, 1] (for RKC_PROCESSES).
 * @param  rock_color         Color of the rocks.
 * @param  ground_color       Color of the bare ground.
 * @param  region             Normalized UV-domain tile descriptor.
 * @param  transparent_ground If true, bare ground is transparent (alpha set
 *                            from derived coverage) and RGB contains only the
 *                            rock color without ground blending.
 * @return                    RGBA texture.
 */
Texture rock_colorize(const Array  &z,
                      const Array  &rock_elevation,
                      float         height_ref,
                      float         repose_slope = 0.7f,
                      RockColoring  coloring = RKC_COVER,
                      const Array  *p_density = nullptr,
                      glm::vec3     rock_color = {0.52f, 0.50f, 0.47f},
                      glm::vec3     ground_color = {0.38f, 0.34f, 0.28f},
                      const UvTile &region = UvTile::dummy(),
                      bool          transparent_ground = false);

/**
 * @brief Color view of a sand layer or aeolian simulation, meant for
 * inspection.
 *
 * @param  z                  Total terrain elevation (bedrock + sand).
 * @param  sand_depth         Sand thickness (e.g. `p_sediment_map` from
 *                            hmap::aeolian_erosion).
 * @param  coverage           Sand cover mask in [0, 1].
 * @param  depth_ref          Reference sand thickness, used to scale color
 *                            ramps.
 * @param  repose_slope       Repose slope of dry sand, rise over run (~tan(33°)
 *                            =
 *                            0.65).
 * @param  coloring           What to show.
 * @param  p_abrasion         Optional bedrock abrasion depth (initial - final
 *                            bedrock, for SDC_PROCESSES).
 * @param  p_vegetation       Optional vegetation density mask in [0, 1] (for
 *                            SDC_PROCESSES).
 * @param  sand_color         Color of the sand.
 * @param  ground_color       Color of the bare bedrock.
 * @param  region             Normalized UV-domain tile descriptor.
 * @param  transparent_ground If true, bare bedrock is transparent (alpha set
 *                            from @p coverage) and RGB contains only the sand
 *                            color without ground blending.
 * @return                    RGBA texture.
 */
Texture sand_colorize(const Array  &z,
                      const Array  &sand_depth,
                      const Array  &coverage,
                      float         depth_ref,
                      float         repose_slope = 0.65f,
                      SandColoring  coloring = SDC_COVER,
                      const Array  *p_abrasion = nullptr,
                      const Array  *p_vegetation = nullptr,
                      glm::vec3     sand_color = {0.86f, 0.74f, 0.52f},
                      glm::vec3     ground_color = {0.38f, 0.31f, 0.25f},
                      const UvTile &region = UvTile::dummy(),
                      bool          transparent_ground = false);

/**
 * @brief Color view of an aeolian simulation (derives ground cover from sand
 * thickness).
 *
 * @param  z                  Total terrain elevation (bedrock + sand).
 * @param  sand_depth         Sand thickness (e.g. `p_sediment_map` from
 *                            hmap::aeolian_erosion).
 * @param  depth_ref          Reference sand thickness, used to scale cover and
 *                            color ramps.
 * @param  repose_slope       Repose slope of dry sand, rise over run (~tan(33°)
 *                            = 0.65).
 * @param  coloring           What to show.
 * @param  p_abrasion         Optional bedrock abrasion depth (for
 *                            SDC_PROCESSES).
 * @param  p_vegetation       Optional vegetation density mask in [0, 1] (for
 *                            SDC_PROCESSES).
 * @param  sand_color         Color of the sand.
 * @param  ground_color       Color of the bare bedrock.
 * @param  region             Normalized UV-domain tile descriptor.
 * @param  transparent_ground If true, bare bedrock is transparent (alpha set
 *                            from derived coverage) and RGB contains only the
 *                            sand color without ground blending.
 * @return                    RGBA texture.
 */
Texture sand_colorize(const Array  &z,
                      const Array  &sand_depth,
                      float         depth_ref,
                      float         repose_slope = 0.65f,
                      SandColoring  coloring = SDC_COVER,
                      const Array  *p_abrasion = nullptr,
                      const Array  *p_vegetation = nullptr,
                      glm::vec3     sand_color = {0.86f, 0.74f, 0.52f},
                      glm::vec3     ground_color = {0.38f, 0.31f, 0.25f},
                      const UvTile &region = UvTile::dummy(),
                      bool          transparent_ground = false);

/**
 * @brief Adjust color by shading parameter t clamped to [0, 1].
 *
 * Darker and richer for t approaching 0, lighter and duller for t approaching
 * 1.
 *
 * @param  color Input RGB color.
 * @param  t     Shading parameter (clamped to [0, 1]).
 * @return       Adjusted RGB color.
 */
glm::vec3 shade_color(const glm::vec3 &color, float t);

/**
 * @brief Apply shade_color to each pixel of a Texture using values from an
 * Array.
 *
 * For each pixel (i, j), adjusts RGB channels using factor(i, j) clamped to [0,
 * 1]. Alpha channel (if present) is preserved.
 *
 * @param tex    Texture to be shaded in-place (must have at least 3 channels).
 * @param factor Shading factor Array with same 2D shape as tex.
 */
void shade_color(Texture &tex, const Array &factor);

/**
 * @brief Apply shade_color to a Texture based on topographic residuals of an
 * elevation array.
 *
 * Computes normalized topographic residual on the input elevation array z with
 * smoothing radius ir, scales the normalized residual [-1, 1] by strength into
 * shading factors in [0, 1], and applies shade_color to tex.
 *
 * @param tex      Texture to be shaded in-place (must have at least 3
 *                 channels).
 * @param z        Elevation array with same 2D shape as tex.
 * @param ir       Radius for topographic residual smoothing filter.
 * @param strength Strength of residual shading (default is 1.f).
 */
void shade_topographic_residual(Texture     &tex,
                                const Array &z,
                                int          ir,
                                float        strength = 1.0f);

/**
 * @brief Generate a procedural terrain texture from elevation and surface
 * analysis.
 *
 * Combines slopes, ridges, flow accumulation, deposition, and noise octaves
 * into an RGBA color Texture.
 *
 * @param  z            Elevation input array.
 * @param  p_deposition Optional deposition array (may be nullptr).
 * @param  p_snow_depth Optional snow depth array (may be nullptr).
 * @param  params       Terrain texturing parameters.
 * @param  bbox         Bounding box for coherent noise coordinates.
 * @param  p_noise      Optional custom noise array (bypasses procedural noise
 *                      if provided).
 * @param  comm         Communicator for collective normalization across tiles.
 * @return              4-channel RGBA Texture.
 */
Texture terrain_texture(
    const Array                &z,
    const Array                *p_deposition = nullptr,
    const Array                *p_snow_depth = nullptr,
    const TerrainTextureParams &params = TerrainTextureParams(),
    const BBox2D               &bbox = BBox2D::unit(),
    const Array                *p_noise = nullptr,
    ICommunicator              &comm = SingleArrayComm::instance());

/**
 * @brief Overload of terrain_texture accepting optional per-pixel base color
 * Textures.
 *
 * Any non-null Texture overrides the corresponding uniform color in @p params.
 */
Texture terrain_texture(
    const Array                &z,
    const Texture              *base,
    const Texture              *dry = nullptr,
    const Texture              *subsoil = nullptr,
    const Texture              *sediment = nullptr,
    const Texture              *cliff = nullptr,
    const Texture              *ridge = nullptr,
    const Texture              *cover = nullptr,
    const Array                *p_deposition = nullptr,
    const Array                *p_cover_depth = nullptr,
    const TerrainTextureParams &params = TerrainTextureParams(),
    const BBox2D               &bbox = BBox2D::unit(),
    const Array                *p_noise = nullptr,
    ICommunicator              &comm = SingleArrayComm::instance());

struct BiomeField;

/**
 * @brief Overload of terrain_texture driven by a BiomeField using abstract
 * surface roles ("base", "dry", "subsoil", "sediment", "cliff", "ridge",
 * "cover").
 *
 * Any role present in @p bf.colors overrides the corresponding uniform color in
 * @p params.
 */
Texture terrain_texture(
    const Array                &z,
    const BiomeField           &bf,
    const Array                *p_deposition = nullptr,
    const Array                *p_cover_depth = nullptr,
    const TerrainTextureParams &params = TerrainTextureParams(),
    const BBox2D               &bbox = BBox2D::unit(),
    const Array                *p_noise = nullptr,
    ICommunicator              &comm = SingleArrayComm::instance());

/**
 * @brief Color view of a snowpack or snow simulation, meant for inspection.
 *
 * @param  z                  Terrain elevation the snow was computed on.
 * @param  snow_depth         Snow depth returned by hmap::snowpack or
 *                            hmap::gpu::snow_simulation.
 * @param  coverage           Ground cover in [0, 1] returned by hmap::snowpack.
 * @param  depth_ref          Snowfall depth, used to scale the color ramps.
 * @param  repose_slope       Repose slope used by the solver, rise over run.
 * @param  coloring           What to show.
 * @param  p_wind             Optional wind drift layer (for SPC_PROCESSES).
 * @param  p_avalanche        Optional avalanche layer (for SPC_PROCESSES).
 * @param  p_melt             Optional melt layer (for SPC_PROCESSES).
 * @param  snow_color         Color of the snow.
 * @param  ground_color       Color of the bare ground.
 * @param  region             Normalized UV-domain tile descriptor.
 * @param  transparent_ground If true, bare ground is transparent (alpha set
 *                            from @p coverage) and RGB contains only the snow
 *                            color without ground blending.
 * @return                    RGBA texture.
 */
Texture snow_colorize(const Array     &z,
                      const Array     &snow_depth,
                      const Array     &coverage,
                      float            depth_ref,
                      float            repose_slope = 1.5f,
                      SnowpackColoring coloring = SPC_COVER,
                      const Array     *p_wind = nullptr,
                      const Array     *p_avalanche = nullptr,
                      const Array     *p_melt = nullptr,
                      glm::vec3        snow_color = {0.95f, 0.96f, 0.98f},
                      glm::vec3        ground_color = {0.36f, 0.33f, 0.30f},
                      const UvTile    &region = UvTile::dummy(),
                      bool             transparent_ground = false);

/**
 * @brief Color view of a snow simulation (derives ground cover from snow
 * depth).
 *
 * @param  z                  Terrain elevation the snow was computed on.
 * @param  snow_depth         Snow depth returned by hmap::gpu::snow_simulation.
 * @param  depth_ref          Snowfall depth, used to scale cover and color
 *                            ramps.
 * @param  repose_slope       Repose slope, rise over run.
 * @param  coloring           What to show (SPC_COVER or SPC_DEPTH).
 * @param  snow_color         Color of the snow.
 * @param  ground_color       Color of the bare ground.
 * @param  region             Normalized UV-domain tile descriptor.
 * @param  transparent_ground If true, bare ground is transparent (alpha set
 *                            from derived coverage) and RGB contains only the
 *                            snow color without ground blending.
 * @return                    RGBA texture.
 */
Texture snow_colorize(const Array     &z,
                      const Array     &snow_depth,
                      float            depth_ref,
                      float            repose_slope = 1.5f,
                      SnowpackColoring coloring = SPC_COVER,
                      glm::vec3        snow_color = {0.95f, 0.96f, 0.98f},
                      glm::vec3        ground_color = {0.36f, 0.33f, 0.30f},
                      const UvTile    &region = UvTile::dummy(),
                      bool             transparent_ground = false);

} // namespace hmap

#include "highmap/virtual_array/virtual_texture.hpp"
