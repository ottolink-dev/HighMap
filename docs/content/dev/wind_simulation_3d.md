# Few-Layer 3D Wind Simulation (`wind_simulation_3d`)

HighMap's diagnostic wind model (`hmap::gpu::wind_simulation_3d`, declared in `highmap/climate/wind.hpp`) computes a terrain-aware surface wind field $(u, v)$ and vertical uplift $w$ on GPU using a **thin 3D** ($N_z = 4\text{--}8$ vertical layers) mass-consistent solver.

## Why 3D Instead of 2D?

A pure 2D depth-integrated Poisson model ($\nabla_{xy} \cdot (H \mathbf{u}) = 0$) was prototyped and removed because of fundamental physical limitations:

1. **Hilltop speedup instead of peak avoidance:** In 2D, conserving $H \mathbf{u}$ over a thinner column $H$ over a peak forces $\mathbf{u}$ to *accelerate* over summits rather than deflecting around them, unless artificial blockage hacks are added.
2. **No true vertical motion ($w$):** 2D flow cannot push air upward into upper layers, so it misses real orographic uplift ($w > 0$ on windward slopes, $w < 0$ on leeward slopes) needed for downstream climate effects such as orographic precipitation.
3. **3D solves both naturally:** With just a few vertical layers, an atmospheric stability parameter $\alpha$ (`stability`) and dividing-streamline `blocking` smoothly trade off **lateral splitting around peaks** (low $\alpha$, high `blocking`) against **ridge crossing and vertical uplift** (high $\alpha$).

## Model & GPU Solver Overview

- **Grid & Initial Profile:** $N_z$ stretched terrain-following layers ($N_z \in [2, 16]$, default `6`) with a logarithmic-like vertical wind profile $\mathbf{u}_0(k)$, attenuated in lower layers by `p_roughness` and dividing-streamline `blocking`.
- **3D Mass-Consistent Projection:** Minimizes kinetic energy subject to $\nabla_{xy} \cdot \mathbf{u} + \partial_z w = 0$:
  $$
  \frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial y^2} + \alpha^2 \frac{\partial^2 \phi}{\partial z^2} = \nabla_{xy} \cdot \mathbf{u}_0 + \frac{\partial w_0}{\partial z}
  $$
  where the bottom boundary ($k = 0$) injects terrain-normal flux $\mathbf{u}_0 \cdot \nabla z$.
- **XY Semi-Coarsened Multigrid + Vertical Line Solver:**
  - Coarsens only in $(x, y)$ down to $8 \times 8$ while keeping $N_z$ fixed.
  - Each OpenCL work-item $(i, j)$ solves its $N_z \times N_z$ vertical tridiagonal system **exactly** in registers (Thomas algorithm) inside a Red-Black $(x, y)$ smoother, avoiding aspect-ratio stiffness ($\Delta z \ll \Delta x$) and converging in ~3 V-cycles.
