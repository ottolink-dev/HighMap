/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/erosion/erosion_parameters.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/interpolate/interpolate2d.hpp"
#include "highmap/math/profiles.hpp"
#include "highmap/terrain_tri_mesh.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

/**
 * @brief Simulates multiscale implicit stream-power hydraulic erosion (MISE).
 *
 * Adapted from MISE by Leonhard (https://github.com/Leonhardmaster2).
 *
 * @param z                Heightmap array to be eroded in-place.
 * @param params           Solver parameters.
 * @param p_bedrock        Optional bedrock array bounding maximum erosion
 *                         depth.
 * @param p_erodibility    Optional spatial erodibility multiplier array.
 * @param p_moisture_map   Optional precipitation / moisture weight map.
 * @param p_outlet         Optional outlet mask (>0 flags fixed base-level
 *                         cells).
 * @param p_sediment       Optional output array receiving loose sediment
 *                         thickness.
 * @param p_flow           Optional output array receiving normalized drainage
 *                         flow area.
 * @param p_erosion_map    Optional output array receiving erosion delta
 *                         (z_before - z, >= 0).
 * @param p_deposition_map Optional output array receiving deposition delta (z -
 *                         z_before, >= 0).
 *
 * **Example**
 * @include ex_hydraulic_mise.cpp
 *
 * **Result**
 * @image html ex_hydraulic_mise.png
 */
void hydraulic_mise(Array            &z,
                    const MiseParams &params = MiseParams(),
                    const Array      *p_bedrock = nullptr,
                    const Array      *p_erodibility = nullptr,
                    const Array      *p_moisture_map = nullptr,
                    const Array      *p_outlet = nullptr,
                    Array            *p_sediment = nullptr,
                    Array            *p_flow = nullptr,
                    Array            *p_erosion_map = nullptr,
                    Array            *p_deposition_map = nullptr);

/**
 * @brief Simulates multiscale implicit stream-power hydraulic erosion (MISE)
 * with an intensity mask.
 *
 * @param z                Heightmap array to be eroded in-place.
 * @param p_mask           Intensity mask in [0, 1] used for blending
 *                         post-erosion.
 * @param params           Solver parameters.
 * @param p_bedrock        Optional bedrock array bounding maximum erosion
 *                         depth.
 * @param p_erodibility    Optional spatial erodibility multiplier array.
 * @param p_moisture_map   Optional precipitation / moisture weight map.
 * @param p_outlet         Optional outlet mask (>0 flags fixed base-level
 *                         cells).
 * @param p_sediment       Optional output array receiving loose sediment
 *                         thickness.
 * @param p_flow           Optional output array receiving normalized drainage
 *                         flow area.
 * @param p_erosion_map    Optional output array receiving erosion delta
 *                         (z_before - z, >= 0).
 * @param p_deposition_map Optional output array receiving deposition delta (z -
 *                         z_before, >= 0).
 */
void hydraulic_mise(Array            &z,
                    const Array      *p_mask,
                    const MiseParams &params = MiseParams(),
                    const Array      *p_bedrock = nullptr,
                    const Array      *p_erodibility = nullptr,
                    const Array      *p_moisture_map = nullptr,
                    const Array      *p_outlet = nullptr,
                    Array            *p_sediment = nullptr,
                    Array            *p_flow = nullptr,
                    Array            *p_erosion_map = nullptr,
                    Array            *p_deposition_map = nullptr);

/**
 * @brief Simulates multiscale implicit stream-power hydraulic erosion (MISE)
 * extended with finer super-octave levels beyond the input array resolution.
 *
 * Pursues the MISE coarse-to-fine pyramid `upscale_levels` octaves beyond
 * `z.shape` (e.g., 1 -> 2x, 2 -> 4x) and projects the fine-scale erosion delta
 * back onto `z` using sub-pixel-bounded Nyquist sharpening so untouched ridges
 * remain unblurred while fine rills and V-valleys imprint crisply.
 *
 * @param z                Heightmap array to be eroded in-place.
 * @param params           Solver parameters.
 * @param upscale_levels   Number of extra fine octaves beyond `z.shape` (>= 1).
 * @param sharpness        Channel-preserving downprojection sharpness in [0, 1].
 * @param p_mask           Optional intensity mask in [0, 1].
 * @param p_bedrock        Optional bedrock array bounding maximum erosion depth.
 * @param p_erodibility    Optional spatial erodibility multiplier array.
 * @param p_moisture_map   Optional precipitation / moisture weight map.
 * @param p_outlet         Optional outlet mask (>0 flags fixed base-level
 *                         cells).
 * @param p_sediment       Optional output loose sediment thickness.
 * @param p_flow           Optional output normalized drainage flow area.
 * @param p_erosion_map    Optional output erosion delta.
 * @param p_deposition_map Optional output deposition delta.
 */
void hydraulic_mise_upscaled(Array            &z,
                             const MiseParams &params = MiseParams(),
                             int               upscale_levels = 1,
                             float             sharpness = 0.75f,
                             const Array      *p_mask = nullptr,
                             const Array      *p_bedrock = nullptr,
                             const Array      *p_erodibility = nullptr,
                             const Array      *p_moisture_map = nullptr,
                             const Array      *p_outlet = nullptr,
                             Array            *p_sediment = nullptr,
                             Array            *p_flow = nullptr,
                             Array            *p_erosion_map = nullptr,
                             Array            *p_deposition_map = nullptr);

} // namespace hmap

namespace hmap::gpu
{

/**
 * @brief Fill holes using Gaussian-based deposition.
 *
 * Applies a smoothing/deposition pass that fills local depressions while
 * preserving overall terrain shape through gradient-aware blending.
 *
 * @param z                   Heightmap to modify (in-place).
 * @param deposition_ir       Influence radius of the Gaussian filter.
 * @param deposition_strength Blending factor controlling deposition intensity.
 * @param iterations          Number of successive deposition passes.
 */
void deposition_fill_holes(Array &z,
                           int    deposition_ir,
                           float  deposition_strength,
                           int    iterations = 1);

/// @overload
void deposition_fill_holes(Array       &z,
                           int          deposition_ir,
                           float        deposition_strength,
                           const Array *p_mask,
                           int          iterations = 1);

/**
 * @brief Simulates hydraulic erosion on a heightmap using particle-based flow.
 *
 * Particles traverse the heightmap `z`, eroding and depositing material
 * according to local slope, capacity, inertia, and optional directional bias.
 *
 * @param z                 Heightmap array to modify.
 * @param nparticles        Number of erosion particles to simulate.
 * @param seed              Random seed for particle initialization.
 * @param p_bedrock         Optional bedrock array to limit erosion.
 * @param p_erodibility     Optional spatial erodibility multiplier array.
 * @param p_moisture_map    Optional moisture map affecting erosion/deposition.
 * @param p_elevation_shift Optional elevation shift map.
 * @param p_erosion_map     Optional output array recording total erosion.
 * @param p_deposition_map  Optional output array recording deposition.
 * @param c_capacity        Sediment capacity of each particle.
 * @param c_erosion         Erosion rate coefficient.
 * @param c_deposition      Deposition rate coefficient.
 * @param c_inertia         Particle inertia factor.
 * @param c_gravity         Gravity effect on particle movement.
 * @param drag_rate         Particle velocity damping per step.
 * @param evap_rate         Sediment evaporation rate.
 * @param talus_slope       Talus slope angle.
 * @param collapse_rate     Collapse rate.
 * @param iterations        Number of multi-pass iterations.
 *
 *  **Example**
 * @include ex_hydraulic_particle.cpp
 *
 * **Result**
 * @image html ex_hydraulic_particle.png
 */
void hydraulic_particle(Array        &z,
                        int           nparticles,
                        std::uint32_t seed,
                        const Array  *p_bedrock = nullptr,
                        const Array  *p_erodibility = nullptr,
                        const Array  *p_moisture_map = nullptr,
                        const Array  *p_elevation_shift = nullptr,
                        Array        *p_erosion_map = nullptr,
                        Array        *p_deposition_map = nullptr,
                        float         c_capacity = 10.f,
                        float         c_erosion = 0.05f,
                        float         c_deposition = 0.05f,
                        float         c_inertia = 0.01f,
                        float         c_gravity = 1.f,
                        float         drag_rate = 0.001f,
                        float         evap_rate = 0.001f,
                        float         talus_slope = 2.f,
                        float         collapse_rate = 0.1f,
                        int           iterations = 1);

void hydraulic_particle(Array        &z,
                        const Array  *p_mask,
                        int           nparticles,
                        std::uint32_t seed,
                        const Array  *p_bedrock = nullptr,
                        const Array  *p_erodibility = nullptr,
                        const Array  *p_moisture_map = nullptr,
                        const Array  *p_elevation_shift = nullptr,
                        Array        *p_erosion_map = nullptr,
                        Array        *p_deposition_map = nullptr,
                        float         c_capacity = 10.f,
                        float         c_erosion = 0.05f,
                        float         c_deposition = 0.05f,
                        float         c_inertia = 0.01f,
                        float         c_gravity = 1.f,
                        float         drag_rate = 0.001f,
                        float         evap_rate = 0.001f,
                        float         talus_slope = 2.f,
                        float         collapse_rate = 0.1f,
                        int           iterations = 1);

/**
 * @brief Multiscale particle-based hydraulic erosion cascade.
 *
 * Runs particle erosion over a geometric resolution ladder (coarsest first, up
 * to z.shape). Coarse levels carve broad continental valleys and major river
 * corridors, while fine levels carve detailed tributaries and gullies.
 *
 * @param z                 Heightmap array to modify.
 * @param seed              Random seed.
 * @param steps_per_level   Number of iteration steps per level.
 * @param p_bedrock         Optional bedrock array.
 * @param p_erodibility     Optional spatial erodibility multiplier array.
 * @param p_moisture_map    Optional moisture map.
 * @param p_elevation_shift Optional elevation shift map.
 * @param p_erosion_map     Optional output erosion map.
 * @param p_deposition_map  Optional output deposition map.
 * @param particles_ratio   Particles per level as a multiple of resolution.
 * @param c_capacity        Sediment capacity factor.
 * @param c_erosion         Erosion rate coefficient.
 * @param c_deposition      Deposition rate coefficient.
 * @param c_inertia         Inertia factor.
 * @param c_gravity         Gravity factor.
 * @param drag_rate         Velocity damping.
 * @param evap_rate         Evaporation rate.
 * @param talus_slope       Domain-normalized talus slope threshold.
 * @param collapse_rate     Bank collapse rate.
 * @param mix               Interpolation blend factor.
 * @param warp              Domain warp amplitude during upsampling.
 */
void hydraulic_particle_multiscale(
    Array                  &z,
    std::uint32_t           seed,
    const std::vector<int> &steps_per_level = {4, 2, 1},
    const Array            *p_bedrock = nullptr,
    const Array            *p_erodibility = nullptr,
    const Array            *p_moisture_map = nullptr,
    const Array            *p_elevation_shift = nullptr,
    Array                  *p_erosion_map = nullptr,
    Array                  *p_deposition_map = nullptr,
    float                   particles_ratio = 0.5f,
    float                   c_capacity = 10.f,
    float                   c_erosion = 0.05f,
    float                   c_deposition = 0.05f,
    float                   c_inertia = 0.01f,
    float                   c_gravity = 1.f,
    float                   drag_rate = 0.001f,
    float                   evap_rate = 0.001f,
    float                   talus_slope = 2.f,
    float                   collapse_rate = 0.1f,
    float                   mix = 1.f,
    float                   warp = 0.35f);

void hydraulic_particle_multiscale(
    Array                  &z,
    const Array            *p_mask,
    std::uint32_t           seed,
    const std::vector<int> &steps_per_level = {4, 2, 1},
    const Array            *p_bedrock = nullptr,
    const Array            *p_erodibility = nullptr,
    const Array            *p_moisture_map = nullptr,
    const Array            *p_elevation_shift = nullptr,
    Array                  *p_erosion_map = nullptr,
    Array                  *p_deposition_map = nullptr,
    float                   particles_ratio = 0.5f,
    float                   c_capacity = 10.f,
    float                   c_erosion = 0.05f,
    float                   c_deposition = 0.05f,
    float                   c_inertia = 0.01f,
    float                   c_gravity = 1.f,
    float                   drag_rate = 0.001f,
    float                   evap_rate = 0.001f,
    float                   talus_slope = 2.f,
    float                   collapse_rate = 0.1f,
    float                   mix = 1.f,
    float                   warp = 0.35f);

/**
 * @brief Simulates super-octave particle-based hydraulic erosion at finer
 * resolutions beyond `z.shape` with continuum-consistent parameter scaling and
 * delta-only downprojection.
 *
 * @param z                 Heightmap array to modify in-place.
 * @param nparticles        Base particle count at `z.shape` (scaled per octave).
 * @param seed              Random seed.
 * @param upscale_levels    Number of finer octaves beyond `z.shape` (>= 1).
 * @param sharpness         Channel-preserving downprojection sharpness [0, 1].
 * @param p_mask            Optional intensity mask in [0, 1].
 * @param p_bedrock         Optional bedrock array.
 * @param p_erodibility     Optional spatial erodibility multiplier array.
 * @param p_moisture_map    Optional moisture map.
 * @param p_elevation_shift Optional elevation shift map.
 * @param p_erosion_map     Optional output erosion delta.
 * @param p_deposition_map  Optional output deposition delta.
 * @param c_capacity        Base sediment capacity factor.
 * @param c_erosion         Erosion rate coefficient.
 * @param c_deposition      Deposition rate coefficient.
 * @param c_inertia         Base particle inertia factor.
 * @param c_gravity         Gravity factor.
 * @param drag_rate         Base velocity damping per step.
 * @param evap_rate         Base evaporation rate per step.
 * @param talus_slope       Domain-normalized talus slope threshold.
 * @param collapse_rate     Bank collapse rate.
 * @param iterations        Sequential sub-passes per super-octave.
 * @param warp              Domain warp amplitude between super-octaves.
 */
void hydraulic_particle_upscaled(Array        &z,
                                 int           nparticles,
                                 std::uint32_t seed,
                                 int           upscale_levels = 1,
                                 float         sharpness = 0.75f,
                                 const Array  *p_mask = nullptr,
                                 const Array  *p_bedrock = nullptr,
                                 const Array  *p_erodibility = nullptr,
                                 const Array  *p_moisture_map = nullptr,
                                 const Array  *p_elevation_shift = nullptr,
                                 Array        *p_erosion_map = nullptr,
                                 Array        *p_deposition_map = nullptr,
                                 float         c_capacity = 10.f,
                                 float         c_erosion = 0.05f,
                                 float         c_deposition = 0.05f,
                                 float         c_inertia = 0.01f,
                                 float         c_gravity = 1.f,
                                 float         drag_rate = 0.001f,
                                 float         evap_rate = 0.001f,
                                 float         talus_slope = 2.f,
                                 float         collapse_rate = 0.1f,
                                 int           iterations = 2,
                                 float         warp = 0.25f);

/**
 * @brief Particle-based hydraulic erosion with flow-field coupling (McDonald's
 * model).
 *
 * @param z               Input/output heightmap.
 * @param steps           Number of erosion iterations.
 * @param seed            Random seed number.
 * @param params          Parameters structure.
 * @param p_moisture_map  Optional moisture map.
 * @param p_sediment_map  Optional output: final sediment layer.
 * @param p_discharge_map Optional output: water discharge field.
 *
 * **Example**
 * @include ex_hydraulic_mcdonald.cpp
 *
 * **Result**
 * @image html ex_hydraulic_mcdonald0.png
 * @image html ex_hydraulic_mcdonald1.png
 * @image html ex_hydraulic_mcdonald2.png
 */
void hydraulic_mcdonald(Array                &z,
                        int                   steps,
                        std::uint32_t         seed,
                        const McDonaldParams &params,
                        const Array          *p_moisture_map = nullptr,
                        Array                *p_sediment_map = nullptr,
                        Array                *p_discharge_map = nullptr);

void hydraulic_mcdonald(Array        &z,
                        int           steps,
                        std::uint32_t seed,
                        const Array  *p_moisture_map = nullptr,
                        Array        *p_sediment_map = nullptr,
                        Array        *p_discharge_map = nullptr,
                        float         world_extent_km = 40.f,
                        float         z_scale_km = 4.f,
                        int           samples = 8192,
                        int           maxage = 512,
                        float         lrate = 0.2f,
                        float         time_step = 10.f,
                        float         rainfall = 1.f,
                        float         evap_rate = 1e-4f,
                        float         gravity = 9.81f,
                        float         viscosity = 0.025f,
                        float         bed_shear = 0.01f,
                        float         crit_slope = 0.57f,
                        float         settle_rate = 0.1f,
                        float         thermal_rate = 2.5e-3f,
                        float         deposition_rate = 5e-3f,
                        float         suspension_rate = 2.5e-4f,
                        float         exit_slope = 0.01f);

/**
 * @brief Multiscale driver for hydraulic_mcdonald.
 *
 * **Example**
 * @include ex_hydraulic_mcdonald.cpp
 *
 * **Result**
 * @image html ex_hydraulic_mcdonald3.png
 */
void hydraulic_mcdonald_multiscale(Array                  &z,
                                   std::uint32_t           seed,
                                   const std::vector<int> &steps_per_level,
                                   const McDonaldParams   &params,
                                   const Array *p_moisture_map = nullptr,
                                   Array       *p_sediment_map = nullptr,
                                   Array       *p_discharge_map = nullptr);

void hydraulic_mcdonald_multiscale(
    Array                  &z,
    std::uint32_t           seed,
    const std::vector<int> &steps_per_level = {512, 256, 128},
    const Array            *p_moisture_map = nullptr,
    Array                  *p_sediment_map = nullptr,
    Array                  *p_discharge_map = nullptr,
    float                   world_extent_km = 40.f,
    float                   z_scale_km = 4.f,
    int                     samples = 8192,
    int                     maxage = 512,
    float                   lrate = 0.2f,
    float                   time_step = 10.f,
    float                   rainfall = 1.f,
    float                   evap_rate = 1e-4f,
    float                   gravity = 9.81f,
    float                   viscosity = 0.025f,
    float                   bed_shear = 0.01f,
    float                   crit_slope = 0.57f,
    float                   settle_rate = 0.1f,
    float                   thermal_rate = 2.5e-3f,
    float                   deposition_rate = 5e-3f,
    float                   suspension_rate = 2.5e-4f,
    float                   exit_slope = 0.01f);

/**
 * @brief Apply phase-guided hydraulic procedural erosion to a heightmap.
 *
 * **Example**
 * @include ex_hydraulic_procedural.cpp
 *
 * **Result**
 * @image html ex_hydraulic_procedural.png
 */
void hydraulic_procedural(
    Array         &z,
    float          kp_global,
    float          c_erosion,
    std::uint32_t  seed,
    ErosionProfile erosion_profile = ErosionProfile::EP_TRIANGLE_GRENIER,
    float          erosion_profile_parameter = 0.01f,
    float          angle_shift = 0.f, // degs
    float          phase_smoothing = 0.1f,
    float          talus_ref = 0.001f,
    float          gradient_scaling_ratio = 1.f,
    float          gradient_power = 0.8f,
    bool           exclude_ridges = true,
    bool           apply_deposition = false,
    float          deposition_strength = 1.f,
    bool           enable_default_noise = true,
    float          noise_amp = 0.01f,
    const Array   *p_kp_multiplier = nullptr,
    const Array   *p_angle_shift = nullptr,
    const Array   *p_noise_x = nullptr,
    const Array   *p_noise_y = nullptr,
    Array         *p_ridge_mask = nullptr, // ouptput
    const UvRect  &uv_rect = UvRect{});

/**
 * @brief Multi-octave (fBm) variant of hydraulic_procedural().
 *
 * **Example**
 * @include ex_hydraulic_procedural.cpp
 *
 * **Result**
 * @image html ex_hydraulic_procedural.png
 */
void hydraulic_procedural_fbm(
    Array         &z,
    float          kp_global,
    float          c_erosion,
    std::uint32_t  seed,
    ErosionProfile erosion_profile = ErosionProfile::EP_TRIANGLE_GRENIER,
    int            octaves = 3,
    float          persistence = 0.5f,
    float          lacunarity = 2.f,
    float          erosion_profile_parameter = 0.01f,
    float          angle_shift = 0.f, // degs
    float          phase_smoothing = 0.1f,
    float          talus_ref = 0.001f,
    float          gradient_scaling_ratio = 1.f,
    float          gradient_power = 0.8f,
    bool           exclude_ridges = true,
    bool           apply_deposition = false,
    float          deposition_strength = 1.f,
    bool           enable_default_noise = true,
    float          noise_amp = 0.01f,
    const Array   *p_kp_multiplier = nullptr,
    const Array   *p_angle_shift = nullptr,
    const Array   *p_noise_x = nullptr,
    const Array   *p_noise_y = nullptr,
    Array         *p_ridge_mask = nullptr, // ouptput
    const UvRect  &uv_rect = UvRect{});

void hydraulic_procedural_fbm(
    Array         &z,
    float          kp_global,
    float          c_erosion,
    std::uint32_t  seed,
    const Array   *p_mask,
    ErosionProfile erosion_profile = ErosionProfile::EP_TRIANGLE_GRENIER,
    int            octaves = 3,
    float          persistence = 0.5f,
    float          lacunarity = 2.f,
    float          erosion_profile_parameter = 0.01f,
    float          angle_shift = 0.f, // degs
    float          phase_smoothing = 0.1f,
    float          talus_ref = 0.001f,
    float          gradient_scaling_ratio = 1.f,
    float          gradient_power = 0.8f,
    bool           exclude_ridges = true,
    bool           apply_deposition = false,
    float          deposition_strength = 1.f,
    bool           enable_default_noise = true,
    float          noise_amp = 0.01f,
    const Array   *p_kp_multiplier = nullptr,
    const Array   *p_angle_shift = nullptr,
    const Array   *p_noise_x = nullptr,
    const Array   *p_noise_y = nullptr,
    Array         *p_ridge_mask = nullptr, // ouptput
    const UvRect  &uv_rect = UvRect{});

/**
 * @brief Simulates hydraulic erosion and deposition on a heightmap using Schott
 * method.
 *
 * **Example**
 * @include ex_hydraulic_schott.cpp
 *
 * **Result**
 * @image html ex_hydraulic_schott.png
 */
void hydraulic_schott(Array       &z,
                      int          iterations,
                      const Array &talus,
                      float        c_erosion = 1.f,
                      float        c_thermal = 0.1f,
                      float        c_deposition = 0.2f,
                      float        flow_acc_exponent = 0.8f,
                      float        flow_acc_exponent_depo = 0.8f,
                      float        flow_routing_exponent = 1.3f,
                      float        thermal_weight = 1.5f,
                      float        deposition_weight = 2.5f,
                      Array       *p_flow = nullptr);

/// @overload
void hydraulic_schott(Array       &z,
                      const Array *p_mask,
                      int          iterations,
                      const Array &talus,
                      float        c_erosion = 1.f,
                      float        c_thermal = 0.1f,
                      float        c_deposition = 0.2f,
                      float        flow_acc_exponent = 0.8f,
                      float        flow_acc_exponent_depo = 0.8f,
                      float        flow_routing_exponent = 1.3f,
                      float        thermal_weight = 1.5f,
                      float        deposition_weight = 2.5f,
                      Array       *p_flow = nullptr);

/*! @brief See hmap::gpu::hydraulic_schott */
void hydraulic_schott_erosion(Array       &z,
                              int          iterations,
                              float        c_erosion = 1.f,
                              float        flow_acc_exponent = 0.8f,
                              float        flow_routing_exponent = 1.3f,
                              const Array *p_moisture_map = nullptr,
                              Array       *p_flow = nullptr);

/*! @brief See hmap::hydraulic_stream_log */
void hydraulic_stream_log(Array       &z,
                          float        c_erosion,
                          float        talus_ref,
                          int          deposition_ir = 32,
                          float        deposition_scale_ratio = 1.f,
                          float        gradient_power = 0.8f,
                          float        gradient_scaling_ratio = 1.f,
                          int          gradient_prefilter_ir = 16,
                          float        saturation_ratio = 1.f,
                          const Array *p_bedrock = nullptr,
                          const Array *p_erodibility = nullptr,
                          const Array *p_moisture_map = nullptr,
                          Array       *p_erosion_map = nullptr,
                          Array       *p_deposition_map = nullptr,
                          Array       *p_flow_map = nullptr);

/// @overload
void hydraulic_stream_log(Array       &z,
                          float        c_erosion,
                          float        talus_ref,
                          const Array *p_mask,
                          int          deposition_ir = 32,
                          float        deposition_scale_ratio = 1.f,
                          float        gradient_power = 0.8f,
                          float        gradient_scaling_ratio = 1.f,
                          int          gradient_prefilter_ir = 16,
                          float        saturation_ratio = 1.f,
                          const Array *p_bedrock = nullptr,
                          const Array *p_erodibility = nullptr,
                          const Array *p_moisture_map = nullptr,
                          Array       *p_erosion_map = nullptr,
                          Array       *p_deposition_map = nullptr,
                          Array       *p_flow_map = nullptr);

/*! @brief See hmap::hydraulic_stream_log_multiscale */
void hydraulic_stream_log_multiscale(Array        &z,
                                     float         c_erosion,
                                     float         talus_ref,
                                     int           levels = 3,
                                     int           deposition_ir = 32,
                                     float         deposition_scale_ratio = 1.f,
                                     float         gradient_power = 0.8f,
                                     float         gradient_scaling_ratio = 1.f,
                                     int           gradient_prefilter_ir = 16,
                                     float         saturation_ratio = 1.f,
                                     const Array  *p_bedrock = nullptr,
                                     const Array  *p_erodibility = nullptr,
                                     const Array  *p_moisture_map = nullptr,
                                     Array        *p_erosion_map = nullptr,
                                     Array        *p_deposition_map = nullptr,
                                     Array        *p_flow_map = nullptr,
                                     float         mix = 1.f,
                                     float         warp = 0.35f,
                                     std::uint32_t seed = 1);

/// @overload
void hydraulic_stream_log_multiscale(Array        &z,
                                     float         c_erosion,
                                     float         talus_ref,
                                     const Array  *p_mask,
                                     int           levels = 3,
                                     int           deposition_ir = 32,
                                     float         deposition_scale_ratio = 1.f,
                                     float         gradient_power = 0.8f,
                                     float         gradient_scaling_ratio = 1.f,
                                     int           gradient_prefilter_ir = 16,
                                     float         saturation_ratio = 1.f,
                                     const Array  *p_bedrock = nullptr,
                                     const Array  *p_erodibility = nullptr,
                                     const Array  *p_moisture_map = nullptr,
                                     Array        *p_erosion_map = nullptr,
                                     Array        *p_deposition_map = nullptr,
                                     Array        *p_flow_map = nullptr,
                                     float         mix = 1.f,
                                     float         warp = 0.35f,
                                     std::uint32_t seed = 1);

/*! @brief See hmap::gpu::hydraulic_vpipes */
void hydraulic_vpipes(Array &z,
                      float  water_height = 1e-2f,
                      bool   maintain_water_volume = true,
                      float  evap_rate = 0.1f,
                      int    iterations = 50,
                      float  dt = 0.5f,
                      float  k_capacity = 0.5f,
                      float  k_erode = 0.001f,
                      float  k_depose = 0.01f,
                      float  k_discharge_exp = 1.f,
                      float  downcutting_max_depth_ratio = 10.f,
                      bool   flux_diffusion = true,
                      float  flux_diffusion_strength = 0.01f,
                      Array *p_rain_map = nullptr,
                      Array *p_water_depth = nullptr,
                      Array *p_sediment = nullptr,
                      Array *p_vel_u = nullptr,
                      Array *p_vel_v = nullptr);

} // namespace hmap::gpu

namespace hmap::va
{

VirtualArray hydraulic_mise(const ComputeMode  &cm,
                            const VirtualArray &z,
                            int                 cutoff_resolution = 1024,
                            const MiseParams   &params = MiseParams(),
                            const VirtualArray *p_mask = nullptr,
                            const VirtualArray *p_bedrock = nullptr,
                            const VirtualArray *p_erodibility = nullptr,
                            const VirtualArray *p_moisture_map = nullptr,
                            const VirtualArray *p_outlet = nullptr,
                            VirtualArray       *p_sediment = nullptr,
                            VirtualArray       *p_flow = nullptr,
                            VirtualArray       *p_erosion_map = nullptr,
                            VirtualArray       *p_deposition_map = nullptr);

} // namespace hmap::va

// --- Deprecated Functions

#include "highmap/erosion/deprecated.hpp"
