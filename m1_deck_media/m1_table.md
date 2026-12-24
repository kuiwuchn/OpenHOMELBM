## Table 1  Aligned and non-alignable parameters

| Parameter | LBM | OpenFOAM | Status |
|---|---|---|---|
| Grid spacing dx | n = 60: 0.0367 m;  n = 120: 0.0183 m | same | ALIGNED |
| Time step dt | u_lbm·dx / 2.68 = 6.84e-4 s (n = 60) | same, fixed step | ALIGNED |
| Viscosity nu | 0.01 m²/s | 0.01 m²/s | ALIGNED |
| Inlet speed | 2.68 m/s | 2.68 m/s | ALIGNED |
| Ramp-up | smoothstep, 1 s | smoothstep, 1 s | ALIGNED |
| Geometry, physical time | no rack, width 3.41 m, 6.84 s | same | ALIGNED |
| Inlet node count | n nodes (inlet-extra 0.5) | n/a | ALIGNED (same flux) |
| Compressibility | weakly compressible, Ma = 0.087 | incompressible | NOT alignable (lower Ma only approaches) |
| Pressure | from density: p = (rho-1)/3·(dx/dt)² | solves a pressure equation | NOT alignable |
| Bulk viscosity | KEEP 0.8 (numerical damping) | none | NOT alignable |
| Outlet (ceiling) | open outflow, backflow not clamped | p = 0 (fixed), U zero-gradient | NOT alignable |
| Scheme | lattice Boltzmann collide + stream | finite volume, linearUpwind, Euler in time | NOT alignable |
| Hardware | CPU (Warp), aarch64 | CPU, aarch64 | same machine |

## Table 2  LBM vs OpenFOAM (data center)

| Item | LBM | OpenFOAM | Difference (LBM vs OpenFOAM) |
|---|---|---|---|
| Velocity field difference at 6.84 s, n = 60 | - | reference | 7.07% |
| Velocity field difference at 6.84 s, n = 120 | - | reference | 4.38% |
| Peak speed difference (n = 60 / 120), at the inlet corner | - | reference | 1.38 / 0.93 m/s |
| Pressure difference, mean removed (n = 60 / 120) | - | reference | 0.66 / 0.41 m²/s² |
| Kinetic energy, LBM / OpenFOAM (n = 60 / 120) | - | - | 0.962 / 0.981 |
| Inlet flux: LBM lag, amplitude ratio (n = 60) | - | - | +1.0 steps, alpha 1.000 |
| Ceiling outflow: LBM lag (n = 60, Ma 0.087) | - | - | +9.1 ms, alpha 1.017 |
| Ceiling outflow: LBM lag (n = 120, Ma 0.087) | - | - | +7.9 ms, alpha 1.014 |
| Ceiling outflow alpha, Ma 0.087 / 0.043 / 0.022 | - | - | 1.017 / 1.009 / 1.007 |
| Wall time, n = 60 (10000 steps) | 60 s | 50 s | 1.19x |
| Wall time, n = 120 (20000 steps) | 451 s | 375 s | 1.20x |
| Highest Re run without divergence (n = 60, 3 s) | 91388 | 91388 | no limit found (tested nu down to 1e-4) |
