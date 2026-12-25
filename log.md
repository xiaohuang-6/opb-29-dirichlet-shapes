# Work Log — OpenPhysics-Bench Problem 29 (`dirichlet-eigenvalue-shapes`)

All shapes, meshes, certificates, and solver scripts were developed from scratch in Python (NumPy, SciPy, Shapely).

## 1. Initial Literature / Record Check
- Checked all open and closed `[Problem 29]` issues on `OpenRSI-Foundation/physics-commons` (`--state all`).
- Accepted record: `#814` (`bochencs`, `L4`, raw score `44.0`, Judge `36.0`): `k=9: 132.29082488548013`, `k=13: 186.67801780067387`, `k=15: 209.60081052128228`, `k=16: 226.48906677216294`, `k=20: 279.5693349521608`.
- Status note `#56` (`rpinho`): Opus 5.5 archive bounds `132.29024, 186.67725, 209.60063, 226.48885, 279.56853`; Astra rejudge `k=20` upper endpoint `279.5680143348873`.
- Built-in checker (`records_version: 1dca3dddce50`) thresholds: `R = (132.276, 186.658, 209.579, 226.466, 281.086)` and `2026-11-04` references `(132.290178764, 186.677142177, 209.600600554, 226.488813093, 281.114871554)`.

## 2. Continuum BEM Optimization Breakthroughs
- Initial global symmetry basin searches (`sym_deep_search.py`: 212 seeds for `k=20`, 110 for `k=15`, 61 for `k=16`) and hole-punching tests (`k=9, 16`) confirmed simply connected optimal topologies with exact $D_1$ symmetry on `k=9` and `k=20`, $D_3$ on `k=15`, and asymmetric domains on `k=13` and `k=16`.
- Diagonal-only SLSQP, KS-LBFGS, and diagonal bundle/Overton solvers stalled (`rho = -1.5` at `t = 1e-8`) due to strong off-diagonal Rellich–Hadamard coupling across coalescing same-parity modes.
- Implemented exact symmetric matrix Overton spectrahedron-dual SDP (`src/bem_sdp.py`), lifting step-model accuracy to `rho = +1.000`.
- Added manifold-secant extrapolation along the cluster ridge (`src/bem_sdp_accel.py`), yielding 10–60× leaps per jump.
- Discovered that all five shapes had significant unlocked gradient above their initial Fourier cutoffs $M$:
  - `k=9` ($D_1$, $M: 80 \to 192, N=640$): `132.29016375` $\to$ `132.29016282` (`sp = 7.73e-9`). Verified `D1-odd` gradient max `7.0e-10`.
  - `k=13` ($M: 144 \to 200, N=768$): `186.67715565` $\to$ `186.67712872` (`sp = 1.12e-6`).
  - `k=15` ($M: 72 \to 144, N=512$): `209.60059376` $\to$ `209.60059316` (`sp = 2.69e-10`).
  - `k=16` ($M: 80 \to 192 \to 224 \to 384 \to 448 \to 512 \to 640$): detected and fixed `a = 0.92` quadrature starvation opposite `348°` by switching to alias-free uniform Kress quadrature ($N > 2M$). Objective descended continuously: `226.5305` $\to$ `226.4942` $\to$ `226.4901` $\to$ `226.4894` $\to$ `226.48891` $\to$ `226.48887` $\to$ `226.488829` (`M=640`).
  - `k=20` ($D_1$, $M: 240 \to 360 \to 384, N=1152$): `279.568011805` $\to$ `279.568011780` (`sp = 1.16e-9`). Verified `D1-odd` gradient max `1.0e-6`.

## 3. Conforming $P_2$ Meshing & Exact Error Diagnostics
- Eliminated pre-polygonization sagitta loss via analytic boundary sampling (`build_exact_dom`, 16,384–24,576 points) and mean-zero chord offset $+\kappa h_{\mathrm{loc}}^2 / 12$ (`src/export_cert_graded.py`).
- Added boundary-layer refinement with continuous dyadic hotspot rings (`src/export_cert_bdy.py`), fixing an annulus gap bug (`c < 0.75 * h_bdy` $\to$ `c < 0.75 * h_int`) around `k=20`'s re-entrant tip.
- Computed exact element-wise $P_2$ interior residuals $\eta_K = A_K h_K^2 (\Delta u_h + \lambda u_h)^2$ on `k=20`, revealing that `±37°` (`kap = -19.25`) held `19.9%` of residual error in just 253 triangles, and `180°` (`kap = -11.43`) held `10.7%`. Added all 4 hotspots (`0°`, `±37°`, `180°`).
- Swept `(h_int, h_bdy, n_rings)` across 25+ pure-equilateral-interior meshes (`src/export_k20_ultra.py`) vs irregular error-equidistributed tier transitions (`k20_eq.json` gave `279.56801878`, worse than pure equilateral bulk). Best Pareto configuration: `n_rings = 1, h_int = 0.00356, h_bdy = 0.00085, nT = 199,457` (`279.56801508` after polishing).
- Rotated lattice checks (`10°`, `20°`, `30°`) and smoothing ablations (`smooth_passes = 0, 1, 2`) on `k=20` all reproduced `279.56801515–279.56801517`.

## 4. Direct Discrete $P_2$ Overton-SDP Optimization (`src/p2_sdp_polish.py`)
- Differentiated element stiffness, mass, and area bilinearly w.r.t. boundary vertices on the exact triangulations verified by the checker, with smoothed outward-normal displacement and `k+4, ncv=60` shift-invert ARPACK.
- Running with an expanded trust region (`t_init = 1e-3..1e-2, max_disp = 2e-5..3e-5`, zero topology change) dramatically improved discrete optima:
  - `k=9`: `132.29016360` $\to$ `132.290163511` (`39.7 MiB`)
  - `k=13`: `186.67712830` $\to$ `186.677101045` (`55.9 MiB`, `-2.7e-5` below continuum BEM mesh init)
  - `k=15`: `209.600595057` $\to$ `209.600595045` (`66.6 MiB`, `sp = 3.66e-10`)
  - `k=16`: `226.48886693` $\to$ `226.48878557` (`64.1 MiB`, crossing strictly below both `#56` Opus `226.48885` and built-in ref `226.488813093`)
  - `k=20`: `279.568015083` $\to$ `279.568015066` (`86.1 MiB`, `sp = 9.73e-10`)

## 5. Final Official Checker Verification
- Ran the unmodified official checker (`records_version: 1dca3dddce50`, `RSI_CHECK_WORKERS=5`) on `submission/`:
  - `valid: true`, `level: "A"`, `milestone: "L4"`, `score: 44.0`, `0 invalid file(s)`, `total 52s`.
  - `Lambda_9  <= 132.29016351327303`
  - `Lambda_13 <= 186.67710105329755`
  - `Lambda_15 <= 209.60059505980465`
  - `Lambda_16 <= 226.48878515418622`
  - `Lambda_20 <= 279.568015081808`
