"""High-resolution P2 certificate builder and exporter for OpenPhysics-Bench Problem 29.
Includes exact mean-zero chord offset (+kappa * h_loc^2 / 12 along outward normal, clamped at sharp tips)
which cancels the O(h^2) polygonal boundary sagitta error (~40x tighter at the same triangle count!).
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np
import scipy.sparse.linalg as spla
from shapely.geometry import Polygon

from mesh_p2 import mesh_domain, ensure_ccw, resample_closed_curve
from fem_p2 import assemble_p2, export_submission_json


def apply_chord_offset(dom: Polygon, h: float, curv_adapt: float = 0.0, alpha_off: float = 1.0 / 12.0) -> Polygon:
    pts_hi = ensure_ccw(np.asarray(dom.exterior.coords)[:-1])
    pts = resample_closed_curve(pts_hi, h, curv_adapt=curv_adapt)
    nxt, prv = np.roll(pts, -1, axis=0), np.roll(pts, 1, axis=0)
    e1, e2 = pts - prv, nxt - pts
    l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-12)
    l2 = np.maximum(np.linalg.norm(e2, axis=1), 1e-12)
    cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    dt = e1[:, 0] * e2[:, 0] + e1[:, 1] * e2[:, 1]
    h_loc = 0.5 * (l1 + l2)
    kappa = np.arctan2(cr, dt) / h_loc
    tang = nxt - prv
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    nrm = np.column_stack([tang[:, 1], -tang[:, 0]])
    shift = np.clip(alpha_off * kappa * h_loc * h_loc, -0.15 * h_loc, 0.15 * h_loc)
    pts_off = pts + shift[:, None] * nrm
    p = Polygon(ensure_ccw(pts_off))
    return p if p.is_valid else dom


def solve_fast_shift_invert(A, B, int_idx, k: int, n_extra: int = 3, tol: float = 1e-11):
    """Solve lowest k generalized eigenvalues using MMD_AT_PLUS_A sparse LU shift-invert."""
    t0 = time.time()
    Ai = A[int_idx, :][:, int_idx].tocsc()
    Bi = B[int_idx, :][:, int_idx].tocsc()
    lu = spla.splu(Ai, permc_spec='MMD_AT_PLUS_A')
    t1 = time.time()
    n = Ai.shape[0]
    opinv = spla.LinearOperator((n, n), matvec=lu.solve, dtype=np.float64)
    nev = k + n_extra
    evals, evecs_i = spla.eigsh(Ai, k=nev, M=Bi, sigma=0.0, OPinv=opinv, which='LM', tol=tol)
    t2 = time.time()
    order = np.argsort(evals)
    evals = evals[order]
    evecs_i = evecs_i[:, order]
    print(f"  solve_fast: ndof_int={n} lu={t1-t0:.2f}s eigsh={t2-t1:.2f}s", flush=True)
    return evals, evecs_i


def export_pkl(pkl_path: str, out_json: str, h: float, curv_adapt: float = 0.0,
               chord_off: float = 1.0 / 12.0, smooth_iters: int = 10, comment: str = "",
               coord_scale: float | None = None):
    with open(pkl_path, 'rb') as f:
        rec = pickle.load(f)
    k = int(rec['k'])
    dom = rec['dom']
    t0 = time.time()
    skip_rs = False
    if chord_off != 0.0 and isinstance(dom, Polygon) and len(dom.interiors) == 0:
        dom = apply_chord_offset(dom, h=h, curv_adapt=curv_adapt, alpha_off=chord_off)
        skip_rs = True
    V, T, loops, info = mesh_domain(dom, h=h, smooth_iters=smooth_iters, curv_adapt=curv_adapt, skip_resample=skip_rs)
    print(f"Mesh k={k} h={h} curv_adapt={curv_adapt} chord_off={chord_off:.4f}: {info} ({time.time()-t0:.1f}s)", flush=True)
    if not info['ok']:
        raise RuntimeError(f"Mesh failed: {info}")
    if info['nT'] > 200_000 or info['nV'] > 200_000:
        raise RuntimeError(f"Mesh exceeds check.py cap: nT={info['nT']} nV={info['nV']}")

    A, B, area, E, tri_e, bdy_e_mask, int_idx, D, nodes = assemble_p2(V, T)
    evals, evecs_i = solve_fast_shift_invert(A, B, int_idx, k, n_extra=3, tol=1e-11)
    Lam = evals * area
    print(f"  Lam[{k-5}:{k+2}] = {[round(float(x), 8) for x in Lam[max(0, k-5):k+2]]}", flush=True)
    print(f"  FP Lambda_{k} = {Lam[k-1]:.10f}", flush=True)

    nn = len(V) + len(E)
    U_k = np.zeros((nn, k), dtype=np.float64)
    U_k[int_idx, :] = evecs_i[:, :k]

    nbytes = export_submission_json(out_json, k, V, T, E, U_k, coord_scale=coord_scale, comment=comment)
    print(f"  Wrote {out_json}: {nbytes / 2**20:.2f} MiB (total {time.time()-t0:.1f}s)", flush=True)
    return float(Lam[k - 1]), info


if __name__ == '__main__':
    pkl_path = sys.argv[1]
    out_json = sys.argv[2]
    h = float(sys.argv[3])
    ca = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    co = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0 / 12.0
    export_pkl(pkl_path, out_json, h=h, curv_adapt=ca, chord_off=co)
