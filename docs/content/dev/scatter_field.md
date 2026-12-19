# Scatter Architecture: ScatterField, Forest, and RockField

This document details the uniform scattering architecture in HighMap, describing the relationship between the base `ScatterField` container and its domain-specific specializations: `Forest` and `RockField`.

## 1. Class and Dependency Diagram

The architecture decouples lightweight instance storage from domain descriptors and simulation algorithms.

```mermaid
classDiagram
    direction TB

    class ScatterItem {
        +glm::vec3 position
        +uint32_t class_id
        +float radius
    }

    class ScatterField {
        #std::vector~ScatterItem~ items
        +size() size_t
        +filter_by_class(class_id) ScatterField
        +get_bbox() BBox2D
        +get_class_ids() vector~uint32_t~
        +prune_collisions()
        +prune_collisions(other)
        +resolve_collisions(...)
        +densify(default_radius)
        +to_density_map(shape, ..., region, comm) Array
        +set_elevation_from_terrain(elevation, uv_rect)
        +to_heightmap(shape, shape_type, ...) Array
        +to_string() string
    }

    class Tree {
        <<typedef ScatterItem>>
    }

    class Species {
        +uint32_t id
        +string name
        +float radius
        +float weight
        +float radius_min
        +float radius_max
        +float competition_factor
    }

    class Forest {
        +prune_unviable(species, prune_collisions)
        +to_string() string
    }

    class Rock {
        <<typedef ScatterItem>>
    }

    class RockDistribution {
        +uint32_t class_id
        +string name
        +float radius_min
        +float radius_max
        +float power_law_alpha
        +float embed_ratio
    }

    class RockField {
        +apply_power_law_distribution(...)
        +apply_slope_sorting(...)
        +simulate_physics(...)
        +to_string() string
    }

    ScatterItem <|-- Tree : alias
    ScatterItem <|-- Rock : alias
    ScatterField "1" o-- "*" ScatterItem : contains

    ScatterField <|-- Forest : inherits
    ScatterField <|-- RockField : inherits

    Forest ..> Species : configured by
    RockField ..> RockDistribution : configured by
```

## 2. Design Principles

### Uniform Instance Representation
All discrete spatial entities inherit a minimal three-attribute representation:
- `position` (`glm::vec3`): 3D spatial coordinate ($x, y$ ground position and elevation $z$).
- `class_id` (`uint32_t`): Integer category identifier mapping to a biological species, rock material, or mesh asset.
- `radius` (`float`): Characteristic collision or influence radius.

`Tree` and `Rock` are type aliases of `ScatterItem` (`using Tree = ScatterItem;`, `using Rock = ScatterItem;`).

### Inheritance and Reuse
`ScatterField` provides generic spatial queries and transforms common to any scattered entity:
- **Spatial queries**: Bounding box evaluation, point queries, class-based filtering (`filter_by_class`).
- **Spatial organization**: Delaunay triangulation densification (`densify`), spatial collision pruning (`prune_collisions`).
- **Raster integration**: Elevation snapping (`set_elevation_from_terrain`), rasterization into density maps (`to_density_map`), and stamp-based heightmap rasterization (`to_heightmap`).

Both `Forest` and `RockField` publicly inherit from `ScatterField`. They inherit the full suite of spatial operations without duplicating spatial indexing or container logic.

### Descriptor Separation
Instance containers store only per-instance spatial state (`position`, `class_id`, `radius`). Metadata and physical parameters are separated into lightweight descriptor structures:
- `Species`: Biological traits (growth limits, relative seeding weight, shade/canopy competition factors).
- `RockDistribution`: Geomorphological parameters (Pareto power-law exponent $\alpha$, minimum/maximum radius, embed ratio).

Simulation algorithms take instance fields alongside descriptor arrays. This keeps memory footprint minimal when storing millions of scattered entities.

## 3. Subsystem Connections

### Flora Subsystem (`Forest`)
`Forest` models vegetation and tree distributions.
- **Seeding**: `build_tree_density`, `seed_forest_clusters`, and `seed_forest_kmeans` populate `Forest` instances using environmental suitability rasters (slope, elevation, aspect, moisture), exclusion masks, and species definitions.
- **Simulation**: Biological competition is simulated via `grow_forest_competition_nn`, `grow_forest_competition_voronoi`, `grow_forest_iterative`, `grow_forest_soft_core`, and `Forest::prune_unviable`, which adjust tree radii or eliminate suppressed individuals based on neighbor proximity, Voronoi territory, canopy overlap, or soft-core repulsion.

### Rocks Subsystem (`RockField`)
`RockField` models talus slopes, scree fields, and boulder deposits.
- **Seeding**: `seed_rock_field` and `place_rocks_procedural` generate rocks following bounded Pareto size distributions ($P(R \ge r) \propto r^{-\alpha}$) configured by `power_law_alpha`, `radius_min`, and `radius_max`.
- **Sorting & Simulation**: `apply_slope_sorting` correlates rock sizes with local slope gradient, while `simulate_rock_trajectories` and `simulate_rock_emission` simulate downhill rolling and bouncing on GPU.

## 4. Converting to Raster Fields

A `ScatterField` (and by extension `Forest` or `RockField`) can be rasterized back into the elevation domain:
- `to_density_map`: Generates a continuous `Array` indicating entity density per cell.
- `to_heightmap`: Splats discrete geometric profiles (disks, cones, pyramids, smooth domes) onto an existing `Array` using maximum or additive blending.
