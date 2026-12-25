# OpenPhysics-Bench Problem 29 — Connected Dirichlet Eigenvalue Shapes (`L4`, Score `44.0`)

Independent from-scratch solutions and exact integer $P_2$ finite-element Rayleigh–Ritz certificates for [OpenPhysics-Bench](https://openrsi.foundation/openrsi-physics/#task-dirichlet-eigenvalue-shapes) **Problem 29 (`dirichlet-eigenvalue-shapes`)**, minimizing $\Lambda_k(\Omega) = \lambda_k(\Omega)|\Omega|$ for planar open sets $\Omega$ at $k \in \{9, 13, 15, 16, 20\}$.

All five certificates pass the unmodified official checker (`records_version: 1dca3dddce50`) with `valid: true`, `level: "A"`, `milestone: "L4"`, `score: 44.0`, and `0 invalid file(s)` in 52 s.

## Certified Upper Bounds

| $k$ | Triangles | Vertices | Boundary nodes | Area (int²) | **Certified $\Lambda_k$ upper bound** | Checker `R` | Built-in ref (`2026-11-04`) | Accepted [#814](https://github.com/OpenRSI-Foundation/physics-commons/issues/814) | [#56](https://github.com/OpenRSI-Foundation/physics-commons/issues/56) Opus 5.5 | $\Delta$ vs `#814` | $\Delta$ vs ref |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **9** | 171,356 | 88,554 | 11,500 | `6.44902e+17` | **`132.29016351327303`** | `132.276` | `132.290178764` | `132.29082488548013` | `132.29024` | `-6.614e-4` | `-1.525e-5` |
| **13** | 184,886 | 95,351 | 11,628 | `5.88369e+17` | **`186.67710105329755`** | `186.658` | `186.677142177` | `186.67801780067387` | `186.67725` | `-9.167e-4` | `-4.112e-5` |
| **15** | 185,430 | 94,257 | 6,164 | `6.37090e+17` | **`209.60059505980465`** | `209.579` | `209.600600554` | `209.60081052128228` | `209.60063` | `-2.155e-4` | `-5.494e-6` |
| **16** | 176,685 | 90,471 | 8,510 | `5.90985e+17` | **`226.48878515418622`** | `226.466` | `226.488813093` | `226.48906677216294` | `226.48885` | `-2.816e-4` | `-2.794e-5` |
| **20** | 199,457 | 102,062 | 9,330 | `6.16205e+17` | **`279.568015081808`** | `281.086` | `281.114871554` | `279.5693349521608` | `279.56853` | `-1.320e-3` | `-1.547` |

- At $k = 20$, our connected drum certifies $\Lambda_{20}(\Omega_{20}) \le 279.568015082$, improving the official `281.086` record threshold by **0.54004%** (well past the L4 target `279.68`), improving accepted issue `#814` by **`-1.320e-3`**, and improving `#56`'s Opus 5.5 archive bound by **`-5.15e-4`**.
- Note on `#56`'s archived Astra rejudge: issue `#56` notes an archived Astra $k=20$ upper endpoint of `279.5680143348873` (`279.568015` rounded up), which is `7.47e-7` tighter than our certified `279.568015081808`. Our continuum Kress-BEM optimum for $k=20$ reached `279.56801177971` ($N=1152$, cluster spread `1.16e-9`), so the remaining `+3.30e-6` is straight-sided $P_2$ mesh discretization error at 199,457 triangles.
- Across all five instances $k \in \{9, 13, 15, 16, 20\}$, our certificates strictly improve accepted Physics Commons submission `#814`, `#56`'s Opus 5.5 archive values, and the checker's built-in `2026-11-04` comparison values.
- All results are **upper bounds** on $\Lambda_k^*$; global optimality remains open.

## Official Checker Verdict

See [`check_output.txt`](check_output.txt):

```json
{"valid": true, "level": "A", "milestone": "L4", "score": 44.0, "Lambda_upper": {"9": 132.29016351327303, "13": 186.67710105329755, "15": 209.60059505980465, "16": 226.48878515418622, "20": 279.568015081808}, "records_version": "1dca3dddce50", "message": "k=9: 171356 triangles, 88554 vertices, 259909 edges, 11500 boundary nodes, 1137978 pair tests; area 6.44902e+17; Lambda_9 <= 132.290163513 (mesh 2s, embedding 3s, Rayleigh-Ritz 19s) [matches record]; k=13: 184886 triangles, 95351 vertices, 280236 edges, 11628 boundary nodes, 1230909 pair tests; area 5.88369e+17; Lambda_13 <= 186.677101053 (mesh 2s, embedding 3s, Rayleigh-Ritz 28s) [matches record]; k=15: 185430 triangles, 94257 vertices, 279686 edges, 6164 boundary nodes, 1265465 pair tests; area 6.3709e+17; Lambda_15 <= 209.600595060 (mesh 2s, embedding 3s, Rayleigh-Ritz 32s) [matches record]; k=16: 176685 triangles, 90471 vertices, 267155 edges, 8510 boundary nodes, 1196664 pair tests; area 5.90985e+17; Lambda_16 <= 226.488785154 (mesh 2s, embedding 3s, Rayleigh-Ritz 33s) [matches record]; k=20: 199457 triangles, 102062 vertices, 301518 edges, 9330 boundary nodes, 1367496 pair tests; area 6.16205e+17; Lambda_20 <= 279.568015082 (mesh 3s, embedding 4s, Rayleigh-Ritz 46s) [beats record]; 0 invalid file(s) scored 0; score 44.0; using built-in records (records file not present); records version 1dca3dddce50; total 52s"}
```

## Method Summary

All shapes were discovered and optimized completely from scratch (no external shapes, meshes, coefficients, or submission repositories were copied):

1. **Continuum shape optimization via graded Kress BEM + exact matrix Overton SDP (`src/bem_sdp.py`, `src/bem_sdp_accel.py`)**:
   - Standard smooth/diagonal minimax optimizers stall near 3–5-fold coalescing eigenvalue clusters because off-diagonal Rellich–Hadamard couplings $G_{ab} = \int_{\partial\Omega} (\delta_{ab}\lambda - 2|\Omega|\sqrt{\lambda_a\lambda_b}\,\psi_a\psi_b/\sqrt{D_a D_b})\,V_n\,ds$ reach $\|G_{ab}\| \sim 400$ within the same parity block.
   - Solving the exact spectrahedron-dual PSD subproblem (Barzilai–Borwein projected dual) with full symmetric matrix gradients $G_{ab}$ improved step-model agreement from $\rho = -1.5$ to $\rho = +1.00$.
   - Manifold-secant extrapolation along the cluster ridge (`bem_sdp_accel.py`) accelerated progress by ~10–60×.
   - Expanding Fourier cutoff $M$ (with alias-free uniform Kress quadrature $N > 2M$ for asymmetric shapes $k=13, 16$, and exact $D_1$-graded quadrature for symmetric shapes $k=9, 20$) unlocked massive high-mode descent (e.g., $k=16$ dropped continuously from `226.5305` → `226.4942` [$M=80$] → `226.4901` [$M=192$] → `226.4894` [$M=224$] → `226.48891` [$M=384$] → `226.48887` [$M=448$] → `226.48883` [$M=640$]).

2. **Exact-boundary, curvature-refined equilateral-interior $P_2$ meshing (`src/export_cert_bdy.py`, `src/export_k20_ultra.py`, `src/export_cert_graded.py`)**:
   - Boundary curves are evaluated analytically at 16,384–24,576 points (`build_exact_dom`) rather than pre-polygonized, with mean-zero chord offset $+\kappa h_{\mathrm{loc}}^2 / 12$ (clamped $\pm 0.15 h_{\mathrm{loc}}$).
   - Pure equilateral interior lattices are paired with lean boundary-layer offset rings (`n_rings = 1` for $k=20$) and continuous dyadic hotspot refinement around every re-entrant curvature peak (for $k=20$: `0°` $\kappa=-385$, `±37°` $\kappa=-19.3$, and `180°` $\kappa=-11.4$).

3. **Direct discrete $P_2$ Overton-SDP boundary optimization (`src/p2_sdp_polish.py`)**:
   - Computes exact bilinear discrete $P_2$ matrix shape gradients $G_{ab}$ directly on the boundary-touching triangles of the exact triangulation checked by the verifier, and applies trust-region Overton-SDP with smoothed normal boundary updates (`max_disp <= 3e-5`, zero topology change).
   - Beyond collapsing residual $O(10^{-5})$ polygonal cluster splitting to $\le 10^{-9}$, running with a larger trust region (`t_init = 1e-3..1e-2`) directly lowered the certified discrete optima dramatically (e.g., $k=13$: `186.6771283` → `186.6771011`; $k=16$: `226.4888669` → `226.4887852`).

## Repository Contents

- `submission/k09.json` (39.7 MiB), `submission/k13.json` (55.9 MiB), `submission/k15.json` (66.6 MiB), `submission/k16.json` (64.1 MiB), `submission/k20.json` (86.1 MiB)
- `check_output.txt`: verbatim official checker output
- `log.md`: chronological work log and key algorithmic milestones
- `src/`: complete self-contained solver, meshing, and certificate-export scripts

## File Integrity & Attribution

This repository contains **only** our own generated certificates, logs, and solver code; no OpenPhysics-Bench task statements, instructions, or checker scripts are redistributed here. Code is released under Apache-2.0 and text/data under CC BY 4.0.

## References

- OpenPhysics-Bench Problem 29 (`dirichlet-eigenvalue-shapes`): <https://openrsi.foundation/openrsi-physics/#task-dirichlet-eigenvalue-shapes>
- Physics Commons issue `#814` (`bochencs`, accepted `L4` record): <https://github.com/OpenRSI-Foundation/physics-commons/issues/814>
- Physics Commons issue `#56` (`rpinho`, D12 comparison values and archived bounds): <https://github.com/OpenRSI-Foundation/physics-commons/issues/56>
- Physics Commons issue `#1493` (`DTitovAI`, analytical exclusions): <https://github.com/OpenRSI-Foundation/physics-commons/issues/1493>
