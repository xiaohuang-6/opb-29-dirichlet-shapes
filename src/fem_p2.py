"""Vectorized P2 FEM assembly, eigenvalue solver, discrete shape derivatives,
and high-precision certificate export matching OpenPhysics-Bench check.py exactly.
"""
from __future__ import annotations

import json
import os
import struct
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

from mesh_p2 import build_edges, ensure_ccw

# Local node order: 0,1,2 = vertices; 3 = mid(1,2); 4 = mid(2,0); 5 = mid(0,1)
_MID = {(1, 2): 3, (2, 1): 3, (2, 0): 4, (0, 2): 4, (0, 1): 5, (1, 0): 5}


def _build_p2_constants():
    Gs = []
    for p in range(6):
        u = [0] * 6
        u[p] = 1
        G = []
        for a in range(3):
            row = [3 * u[a] if j == a else 4 * u[_MID[(a, j)]] - u[a] for j in range(3)]
            G.append(row)
        Gs.append(G)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    # C_tens[ab, p, q] so K_elem[t, p, q] = (1 / (24 * D_t)) * sum_ab E_ab[t] * C_tens[ab, p, q]
    C = np.zeros((6, 6, 6), dtype=np.float64)
    for p in range(6):
        for q in range(6):
            for idx, (a, b) in enumerate(pairs):
                def c(a_, b_):
                    x, y = Gs[p][a_], Gs[q][b_]
                    return sum(x[i] * y[j] * (2 if i == j else 1) for i in range(3) for j in range(3))
                C[idx, p, q] = c(a, b) if a == b else c(a, b) + c(b, a)
    M = np.array([
        [6, -1, -1, -4, 0, 0],
        [-1, 6, -1, 0, -4, 0],
        [-1, -1, 6, 0, 0, -4],
        [-4, 0, 0, 32, 16, 16],
        [0, -4, 0, 16, 32, 16],
        [0, 0, -4, 16, 16, 32],
    ], dtype=np.float64) / 360.0
    return C, M


C_STIFF, M_REF = _build_p2_constants()
# Flatten (6, 6) for ultra-fast assembly
_ROW_LOC, _COL_LOC = np.meshgrid(np.arange(6), np.arange(6), indexing='ij')
_ROW_LOC = _ROW_LOC.ravel()
_COL_LOC = _COL_LOC.ravel()
_C_FLAT = C_STIFF.reshape(6, 36)
_M_FLAT = M_REF.ravel()


def assemble_p2(V: np.ndarray, T: np.ndarray, E: np.ndarray | None = None,
                tri_e: np.ndarray | None = None, bdy_e_mask: np.ndarray | None = None):
    """Assemble global P2 stiffness A, mass B (CSC), area, nodes (nT, 6), and interior mask."""
    if E is None or tri_e is None or bdy_e_mask is None:
        E, tri_e, bdy_e_mask = build_edges(T)
    nV = len(V)
    nE = len(E)
    nn = nV + nE
    nT = len(T)

    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    D = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    if np.any(D <= 0):
        raise ValueError(f"Non-positive triangle determinant: min={D.min()}")
    area = 0.5 * float(D.sum())

    # Edge normals g_a = (p_{a+1}.y - p_{a+2}.y, p_{a+2}.x - p_{a+1}.x)
    g0 = np.column_stack([p1[:, 1] - p2[:, 1], p2[:, 0] - p1[:, 0]])
    g1 = np.column_stack([p2[:, 1] - p0[:, 1], p0[:, 0] - p2[:, 0]])
    g2 = np.column_stack([p0[:, 1] - p1[:, 1], p1[:, 0] - p0[:, 0]])

    Ev = np.column_stack([
        np.sum(g0 * g0, axis=1),
        np.sum(g1 * g1, axis=1),
        np.sum(g2 * g2, axis=1),
        np.sum(g0 * g1, axis=1),
        np.sum(g0 * g2, axis=1),
        np.sum(g1 * g2, axis=1),
    ])  # (nT, 6)

    # K_flat: (nT, 36) = (Ev @ _C_FLAT) / (24 * D[:, None])
    K_flat = (Ev @ _C_FLAT) / (24.0 * D[:, None])
    M_flat = D[:, None] * _M_FLAT[None, :]

    nodes = np.hstack([T, nV + tri_e])  # (nT, 6)
    rows = nodes[:, _ROW_LOC].ravel()
    cols = nodes[:, _COL_LOC].ravel()

    A = sp.coo_matrix((K_flat.ravel(), (rows, cols)), shape=(nn, nn)).tocsc()
    B = sp.coo_matrix((M_flat.ravel(), (rows, cols)), shape=(nn, nn)).tocsc()

    bdy_mask = np.zeros(nn, dtype=bool)
    be = E[bdy_e_mask]
    bdy_mask[be[:, 0]] = True
    bdy_mask[be[:, 1]] = True
    bdy_mask[nV + np.where(bdy_e_mask)[0]] = True
    int_idx = np.where(~bdy_mask)[0]

    return A, B, area, E, tri_e, bdy_e_mask, int_idx, D, nodes


def solve_p2_eigs(V: np.ndarray, T: np.ndarray, k: int, n_extra: int = 2,
                  E=None, tri_e=None, bdy_e_mask=None, v0=None, return_full=False):
    """Solve lowest k Dirichlet P2 eigenvalues Lambda_j = lambda_j * |Omega|."""
    A, B, area, E, tri_e, bdy_e_mask, int_idx, D, nodes = assemble_p2(V, T, E, tri_e, bdy_e_mask)
    Ai = A[int_idx, :][:, int_idx].tocsc()
    Bi = B[int_idx, :][:, int_idx].tocsc()
    nev = min(k + n_extra, len(int_idx) - 2)
    # Shift-invert around sigma=0 using exact SuperLU (fastest and never misses multiplicity!)
    evals, evecs_i = spla.eigsh(Ai, k=nev, M=Bi, sigma=0.0, which='LM', tol=1e-11, v0=v0)
    order = np.argsort(evals)
    evals = evals[order]
    evecs_i = evecs_i[:, order]
    Lam = evals * area
    if not return_full:
        return Lam[:k], evecs_i[:, :k], area
    nn = len(V) + len(E)
    U = np.zeros((nn, nev), dtype=np.float64)
    U[int_idx, :] = evecs_i
    return Lam, evals, U, area, E, tri_e, bdy_e_mask, int_idx, D, nodes


def p2_shape_gradient_vertices(V: np.ndarray, T: np.ndarray, U: np.ndarray, evals: np.ndarray,
                               area: float, weights: np.ndarray, E, tri_e, nodes, D):
    """EXACT discrete gradient of Phi = sum_j w_j * (evals[j] * area) w.r.t. ALL vertex coords V (nV, 2)!

    Uses exact differentiation of element matrices K_t(V), M_t(V) and area D_t/2.
    Assumes columns of U are B-orthonormal: U[:, j]^T B U[:, j] = 1.
    Returns dPhi_dV of shape (nV, 2).
    """
    nT = len(T)
    nV = len(V)
    # Active modes only
    act = np.where(np.abs(weights) > 1e-14)[0]
    if len(act) == 0:
        return np.zeros_like(V)
    Ua = U[:, act]  # (nn, m)
    wa = weights[act]
    la = evals[act]
    sum_w_lam = float(np.sum(wa * la))

    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    g0 = np.column_stack([p1[:, 1] - p2[:, 1], p2[:, 0] - p1[:, 0]])
    g1 = np.column_stack([p2[:, 1] - p0[:, 1], p0[:, 0] - p2[:, 0]])
    g2 = np.column_stack([p0[:, 1] - p1[:, 1], p1[:, 0] - p0[:, 0]])
    gs = (g0, g1, g2)

    Ev = np.column_stack([
        np.sum(g0 * g0, axis=1),
        np.sum(g1 * g1, axis=1),
        np.sum(g2 * g2, axis=1),
        np.sum(g0 * g1, axis=1),
        np.sum(g0 * g2, axis=1),
        np.sum(g1 * g2, axis=1),
    ])  # (nT, 6)

    # Compute local quadratic forms on each triangle:
    # S_ab[t] = sum_j w_j * (u_j^T C_ab u_j)  (for dK via Ev)
    # Q_k[t]  = sum_j w_j * (u_j^T K_t u_j)   (for dK via 1/D)
    # Q_m[t]  = sum_j w_j * lam_j * (u_j^T (M_ref) u_j) (for dM via D)
    # Wait: d(lam_j * area) = area * u_j^T (dK - lam_j dM) u_j + lam_j * (0.5 * dD)
    #   and dM_t = dD * M_ref, dK_t = (dEv @ C) / (24 D) - (Ev @ C) / (24 D^2) * dD
    # So coefficient of dEv_ab is (area / (24 D_t)) * S_ab[t]
    # and coefficient of dD_t is -(area / (24 D_t^2)) * (Ev[t] . S[t]) - area * Q_m[t] + 0.5 * sum_w_lam
    S = np.zeros((nT, 6), dtype=np.float64)
    Qm = np.zeros(nT, dtype=np.float64)

    for idx_m in range(len(act)):
        wj = wa[idx_m]
        lj = la[idx_m]
        u_loc = Ua[nodes, idx_m]  # (nT, 6)
        # u_loc @ C_ab @ u_loc for each ab
        for ab in range(6):
            tmp = u_loc @ C_STIFF[ab]
            S[:, ab] += wj * np.sum(u_loc * tmp, axis=1)
        tmp_m = u_loc @ M_REF
        Qm += wj * lj * np.sum(u_loc * tmp_m, axis=1)

    c_Ev = (area / (24.0 * D))[:, None] * S  # (nT, 6)
    c_D = (-(area / (24.0 * D * D)) * np.sum(Ev * S, axis=1)
           - area * Qm
           + 0.5 * sum_w_lam)  # (nT,)

    # Accumulate dPhi / dg_a (a=0,1,2)
    dg = [
        2.0 * c_Ev[:, 0:1] * g0 + c_Ev[:, 3:4] * g1 + c_Ev[:, 4:5] * g2,
        2.0 * c_Ev[:, 1:2] * g1 + c_Ev[:, 3:4] * g0 + c_Ev[:, 5:6] * g2,
        2.0 * c_Ev[:, 2:3] * g2 + c_Ev[:, 4:5] * g0 + c_Ev[:, 5:6] * g1,
    ]
    # Chain rule from g_a = (p_{a+1}.y - p_{a+2}.y, p_{a+2}.x - p_{a+1}.x)
    # and D = (p1.x-p0.x)(p2.y-p0.y) - (p1.y-p0.y)(p2.x-p0.x):
    #   dD/dp0 = (p1.y - p2.y, p2.x - p1.x) = g0
    #   dD/dp1 = g1, dD/dp2 = g2!  (Check: g0.x*dp0.x + g0.y*dp0.y = (y1-y2)dx0 + (x2-x1)dy0 = dD!)
    dP = [c_D[:, None] * gs[a] for a in range(3)]
    for a in range(3):
        a1 = (a + 1) % 3
        a2 = (a + 2) % 3
        # dg_a.x = dp_{a1}.y - dp_{a2}.y; dg_a.y = dp_{a2}.x - dp_{a1}.x
        dP[a1][:, 1] += dg[a][:, 0]
        dP[a2][:, 1] -= dg[a][:, 0]
        dP[a2][:, 0] += dg[a][:, 1]
        dP[a1][:, 0] -= dg[a][:, 1]

    grad_V = np.zeros((nV, 2), dtype=np.float64)
    for a in range(3):
        np.add.at(grad_V, T[:, a], dP[a])
    return grad_V


def export_submission_json(path: str, k: int, V: np.ndarray, T: np.ndarray, E: np.ndarray,
                           U_k: np.ndarray, coord_scale: float | None = None,
                           func_scale: float = float(2**38), comment: str = ""):
    """Write exact integer JSON certificate compatible with OpenPhysics-Bench check.py."""
    assert U_k.shape[1] == k
    # Center coordinates and scale to ~5e8 (well below 2^31 = 2.147e9)
    Vc = V - 0.5 * (V.min(axis=0) + V.max(axis=0))
    max_abs = float(np.max(np.abs(Vc)))
    if coord_scale is None:
        coord_scale = 5.0e8 / max(max_abs, 1e-12)
    Vi = np.rint(Vc * coord_scale).astype(np.int64)
    assert np.max(np.abs(Vi)) <= 2**31
    # Check CCW orientation strictly
    p0, p1, p2 = Vi[T[:, 0]], Vi[T[:, 1]], Vi[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    if np.any(det <= 0):
        raise ValueError(f"Integer rounding caused degenerate/CW triangle: min det={det.min()}")
    # Verify distinct vertices
    if len({(int(x), int(y)) for x, y in Vi}) != len(Vi):
        raise ValueError("Integer rounding merged two vertices!")

    # Scale each function independently so max |f| = 2^38 (<< 2^40)
    # Note: U_k must already be 0 on all boundary nodes!
    target_f = float(func_scale)
    funcs = []
    for j in range(k):
        u = U_k[:, j]
        m = float(np.max(np.abs(u)))
        if m == 0:
            raise ValueError(f"Zero eigenvector {j}")
        fi = np.rint(u * (target_f / m)).astype(np.int64)
        # Ensure exact zero wherever u == 0
        fi[u == 0.0] = 0
        assert np.max(np.abs(fi)) <= 2**40
        funcs.append(fi.tolist())

    obj = {
        "k": int(k),
        "vertices": Vi.tolist(),
        "triangles": T.astype(np.int64).tolist(),
        "edges": E.astype(np.int64).tolist(),
        "functions": funcs,
    }
    if comment:
        obj["comment"] = comment
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    return os.path.getsize(path)
