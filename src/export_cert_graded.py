"""Locally-graded high-resolution P2 certificate builder & exporter.

For notched drums (k=9, 13, 16, 20), concentrates concentric equilateral rings around
sharp curvature peaks (down to h_base / 8 or h_base / 16) while keeping the smooth bulk
at h_base — delivering orders-of-magnitude tighter exact Rayleigh-Ritz bounds with far
fewer triangles and JSON bytes (< 95 MiB for GitHub).

Also applies the exact mean-zero chord offset (+kappa * h_loc^2 / 12, clamped at tips)
directly to the graded boundary polyline with skip_resample=True (zero double-resampling).
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np
import shapely
from scipy.spatial import Delaunay
from shapely.geometry import Polygon

from mesh_p2 import ensure_ccw
from fem_p2 import assemble_p2, export_submission_json
from export_cert import solve_fast_shift_invert


def target_h_field(pts: np.ndarray, h_base: float, hotspots: list[tuple[float, float, float, float]]) -> np.ndarray:
    """hotspots: list of (cx, cy, h_min, slope) where h(r) = max(h_min, slope * r)."""
    h = np.full(len(pts), h_base, dtype=np.float64)
    for cx, cy, h_min, slope in hotspots:
        r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        h = np.minimum(h, np.maximum(h_min, slope * r))
    return h


def resample_by_field(pts_hi: np.ndarray, h_base: float, hotspots, alpha_off: float = 1.0 / 12.0,
                      curv_factor: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Resample closed CCW curve according to local spacing h(x,y) (and optional curvature),
    then apply mean-zero chord offset +kappa * h_loc^2 / 12 (clamped to +-0.15*h_loc).
    """
    pts = ensure_ccw(np.asarray(pts_hi, dtype=np.float64))
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-12:
        pts = pts[:-1]
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    seg = np.linalg.norm(nxt - pts, axis=1)
    h_loc = target_h_field(pts, h_base, hotspots)
    if curv_factor > 0.0:
        e1, e2 = pts - prv, nxt - pts
        l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-12)
        l2 = np.maximum(np.linalg.norm(e2, axis=1), 1e-12)
        cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        dt = e1[:, 0] * e2[:, 0] + e1[:, 1] * e2[:, 1]
        kap = np.abs(np.arctan2(cr, dt)) / (0.5 * (l1 + l2))
        # Ensure at least ~6 segments per radius of curvature (capped at 1/12 * h_base)
        h_curv = np.maximum(h_base / 12.0, 1.0 / np.maximum(curv_factor * kap, 1e-6))
        h_loc = np.minimum(h_loc, h_curv)
    # Smooth h_loc slightly via periodic passes so adjacent boundary segments vary gently (<1.25x)
    for _ in range(12):
        h_loc = np.minimum(h_loc, 0.5 * (np.roll(h_loc, 1) + np.roll(h_loc, -1)) * 1.08)
    w = 1.0 / h_loc
    w_mid = 0.5 * (w + np.roll(w, -1))
    ws = np.concatenate([[0.0], np.cumsum(w_mid * seg)])
    wtot = ws[-1]
    m = max(24, int(np.round(wtot)))
    targets = np.linspace(0.0, wtot, m, endpoint=False)
    px = np.concatenate([pts[:, 0], [pts[0, 0]]])
    py = np.concatenate([pts[:, 1], [pts[0, 1]]])
    out = np.column_stack([np.interp(targets, ws, px), np.interp(targets, ws, py)])
    h_out = target_h_field(out, h_base, hotspots)

    if alpha_off != 0.0:
        # Compute discrete curvature on resampled polyline for exact sagitta cancellation
        nxt_o, prv_o = np.roll(out, -1, axis=0), np.roll(out, 1, axis=0)
        e1, e2 = out - prv_o, nxt_o - out
        l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-12)
        l2 = np.maximum(np.linalg.norm(e2, axis=1), 1e-12)
        cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        dt = e1[:, 0] * e2[:, 0] + e1[:, 1] * e2[:, 1]
        hl = 0.5 * (l1 + l2)
        kap = np.arctan2(cr, dt) / hl
        tang = nxt_o - prv_o
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
        nrm = np.column_stack([tang[:, 1], -tang[:, 0]])
        shift = np.clip(alpha_off * kap * hl * hl, -0.15 * hl, 0.15 * hl)
        out_off = out + shift[:, None] * nrm
        if Polygon(ensure_ccw(out_off)).is_valid:
            out = ensure_ccw(out_off)
        else:
            print("  [WARN] chord offset invalid, falling back to unshifted polyline", flush=True)
    return out, h_out


def mesh_domain_graded(dom: Polygon, h_base: float, hotspots: list[tuple[float, float, float, float]],
                       alpha_off: float = 1.0 / 12.0, curv_factor: float = 4.0,
                       smooth_iters: int = 10, min_bdy_dist_factor: float = 0.56):
    """Build conforming locally-graded CCW triangular mesh using concentric dyadic equilateral lattices."""
    t0 = time.time()
    ext_hi = ensure_ccw(np.asarray(dom.exterior.coords)[:-1])
    bdy_pts, bdy_h = resample_by_field(ext_hi, h_base, hotspots, alpha_off=alpha_off, curv_factor=curv_factor)
    n_bdy = len(bdy_pts)
    domain = Polygon(bdy_pts)
    if not domain.is_valid:
        raise RuntimeError("Resampled boundary polygon invalid!")
    bdy_geom = domain.boundary

    # Dyadic lattice levels: h_lvl = h_base / 2^lvl
    max_lvl = 0
    if hotspots:
        h_min_glob = min(hs[2] for hs in hotspots)
        max_lvl = int(np.ceil(np.log2(max(1.0, h_base / h_min_glob))))
        max_lvl = min(max_lvl, 4)  # up to 16x refinement

    xmin, ymin, xmax, ymax = domain.bounds
    cand_list = []

    def gen_lattice(bx0, by0, bx1, by1, hl):
        dy = hl * np.sqrt(3.0) * 0.5
        ys = np.arange(by0, by1, dy)
        xs_base = np.arange(bx0 - hl, bx1 + hl, hl)
        rows = []
        for r, y in enumerate(ys):
            xs = xs_base + (0.5 * hl if (r % 2 == 1) else 0.0)
            rows.append(np.column_stack([xs, np.full_like(xs, y)]))
        return np.vstack(rows) if rows else np.empty((0, 2))

    # Generate finest-to-coarsest? Actually generate each level in its target spacing band!
    # Level lvl owns points where h_tgt in (0.68 * h_lvl, 1.36 * h_lvl] (with lvl=0 owning >= 0.68*h_base, lvl=max owning <= 1.36*h_min).
    for lvl in range(max_lvl + 1):
        hl = h_base / (2 ** lvl)
        if lvl == 0:
            raw = gen_lattice(xmin + 0.1 * hl, ymin + 0.1 * hl, xmax, ymax, hl)
            ht = target_h_field(raw, h_base, hotspots)
            mask = ht > 0.72 * hl
            pts_l = raw[mask]
        else:
            # Restrict bbox around hotspots where h could be small enough
            sub = []
            for cx, cy, h_min, slope in hotspots:
                r_out = (1.5 * hl) / max(slope, 1e-6) + 2.0 * hl
                raw = gen_lattice(max(xmin, cx - r_out), max(ymin, cy - r_out),
                                  min(xmax, cx + r_out), min(ymax, cy + r_out), hl)
                if len(raw) > 0:
                    sub.append(raw)
            if not sub:
                continue
            raw = np.vstack(sub)
            # Deduplicate overlapping hotspot boxes
            if len(hotspots) > 1:
                key = np.round(raw / (0.1 * hl)).astype(np.int64)
                _, ui = np.unique(key, axis=0, return_index=True)
                raw = raw[ui]
            ht = target_h_field(raw, h_base, hotspots)
            if lvl < max_lvl:
                mask = (ht <= 0.72 * (2 * hl)) & (ht > 0.72 * hl)
            else:
                mask = ht <= 0.72 * (2 * hl)
            pts_l = raw[mask]
        if len(pts_l) == 0:
            continue
        # Clip to interior
        pg = shapely.points(pts_l[:, 0], pts_l[:, 1])
        inside = shapely.contains(domain, pg)
        pts_l = pts_l[inside]
        pg = pg[inside]
        if len(pts_l) == 0:
            continue
        # Boundary clearance proportional to local target h
        dist = shapely.distance(pg, bdy_geom)
        ht_in = target_h_field(pts_l, h_base, hotspots)
        keep = dist >= (min_bdy_dist_factor * np.minimum(ht_in, hl))
        # Also remove points from lvl if they're closer than 0.6*h_local to a previous finer? We build 0..max_lvl, so dedup via KDTree below!
        if np.any(keep):
            cand_list.append((pts_l[keep], np.full(int(np.sum(keep)), hl)))

    # Deduplicate across level interfaces (keep finer points near interface)
    from scipy.spatial import cKDTree
    kept_pts = [bdy_pts]
    kept_h = [bdy_h]
    # Insert from finest level down to coarsest, rejecting coarser points closer than 0.55*h_local to already kept points
    for pts_l, hl_arr in reversed(cand_list):
        tree = cKDTree(np.vstack(kept_pts))
        d_nn, _ = tree.query(pts_l)
        ok = d_nn >= (0.56 * hl_arr)
        if np.any(ok):
            kept_pts.append(pts_l[ok])
            kept_h.append(hl_arr[ok])

    V = np.vstack(kept_pts)
    tri = Delaunay(V)
    T = tri.simplices.copy()
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = det < 0
    if np.any(flip):
        T[flip] = T[flip][:, [0, 2, 1]]
        det[flip] = -det[flip]
    T = T[det > 1e-18]
    cent = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3.0
    keep_t = shapely.contains(domain, shapely.points(cent[:, 0], cent[:, 1]))
    T = T[keep_t]

    # Exact boundary edge verification
    bdy_edge_set = {(i, (i + 1) % n_bdy) if i < (i + 1) % n_bdy else ((i + 1) % n_bdy, i) for i in range(n_bdy)}
    edge_cnt = {}
    for a, b, c in T:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            e = (u, v) if u < v else (v, u)
            edge_cnt[e] = edge_cnt.get(e, 0) + 1
    missing = sum(1 for e in bdy_edge_set if edge_cnt.get(e, 0) != 1)
    extra = sum(1 for e, cnt in edge_cnt.items() if cnt == 1 and e not in bdy_edge_set)

    # Compact unused vertices
    used = np.zeros(len(V), dtype=bool)
    used[T.ravel()] = True
    if not np.all(used[:n_bdy]):
        missing += 1
    remap = np.full(len(V), -1, dtype=np.int64)
    keep_v = np.where(used)[0]
    remap[keep_v] = np.arange(len(keep_v), dtype=np.int64)
    V = V[keep_v].copy()
    T = remap[T].copy()
    is_bdy = np.zeros(len(V), dtype=bool)
    is_bdy[remap[:n_bdy]] = True

    # Laplacian smoothing of interior vertices (vectorized using COO adjacency? Keep simple safe loop)
    if smooth_iters > 0 and np.any(~is_bdy):
        import scipy.sparse as sp
        nV = len(V)
        rows = np.concatenate([T[:, 0], T[:, 1], T[:, 2], T[:, 1], T[:, 2], T[:, 0]])
        cols = np.concatenate([T[:, 1], T[:, 2], T[:, 0], T[:, 0], T[:, 1], T[:, 2]])
        # Deduplicate undirected edges
        data = np.ones(len(rows), dtype=np.float64)
        Adj = sp.csr_matrix((data, (rows, cols)), shape=(nV, nV))
        Adj.data[:] = 1.0
        deg = np.asarray(Adj.sum(axis=1)).ravel()
        deg = np.maximum(deg, 1.0)
        int_mask = ~is_bdy
        for _ in range(smooth_iters):
            V_avg = (Adj @ V) / deg[:, None]
            V_new = V.copy()
            V_new[int_mask] = 0.5 * V[int_mask] + 0.5 * V_avg[int_mask]
            p0, p1, p2 = V_new[T[:, 0]], V_new[T[:, 1]], V_new[T[:, 2]]
            d_new = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
            if np.all(d_new > 1e-16):
                V = V_new
            else:
                bad_v = np.unique(T[d_new <= 1e-16].ravel())
                V_new[bad_v] = V[bad_v]
                p0, p1, p2 = V_new[T[:, 0]], V_new[T[:, 1]], V_new[T[:, 2]]
                d_new = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
                if np.all(d_new > 1e-16):
                    V = V_new
                else:
                    break

    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    e0 = np.linalg.norm(p2 - p1, axis=1)
    e1 = np.linalg.norm(p0 - p2, axis=1)
    e2 = np.linalg.norm(p1 - p0, axis=1)
    c0 = np.clip((e1**2 + e2**2 - e0**2) / (2 * e1 * e2), -1.0, 1.0)
    c1 = np.clip((e0**2 + e2**2 - e1**2) / (2 * e0 * e2), -1.0, 1.0)
    c2 = np.clip((e0**2 + e1**2 - e2**2) / (2 * e0 * e1), -1.0, 1.0)
    min_ang = float(np.degrees(np.arccos(np.max(np.column_stack([c0, c1, c2])))))
    info = {
        'nV': len(V), 'nT': len(T), 'n_bdy': n_bdy,
        'area': float(0.5 * det.sum()), 'poly_area': float(domain.area),
        'min_angle_deg': min_ang,
        'area_ratio': float(det.max() / det.min()) if det.min() > 0 else np.inf,
        'h_med': float(np.median(np.concatenate([e0, e1, e2]))),
        'missing_bdy': missing, 'extra_bdy': extra,
        'ok': (missing == 0 and extra == 0 and float(det.min()) > 0),
        'mesh_s': time.time() - t0,
    }
    return V, T, info


def auto_hotspots(dom: Polygon, h_base: float, min_kap: float = 20.0, slope: float = 0.25):
    """Detect sharp curvature peaks on high-res polygon and create graded refinement hotspots."""
    pts = ensure_ccw(np.asarray(dom.exterior.coords)[:-1])
    nxt, prv = np.roll(pts, -1, axis=0), np.roll(pts, 1, axis=0)
    e1, e2 = pts - prv, nxt - pts
    l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
    hl = 0.5 * (l1 + l2)
    cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    dt = e1[:, 0] * e2[:, 0] + e1[:, 1] * e2[:, 1]
    kap = np.abs(np.arctan2(cr, dt)) / np.maximum(hl, 1e-12)
    peaks = []
    for i in range(len(pts)):
        if kap[i] >= min_kap and kap[i] >= kap[(i - 1) % len(pts)] and kap[i] >= kap[(i + 1) % len(pts)]:
            if all(np.hypot(pts[i, 0] - px, pts[i, 1] - py) > 0.05 for px, py, _, _ in peaks):
                # target h_min ~ 1/(3*kap) clamped between h_base/12 and h_base/2
                h_min = float(np.clip(1.0 / (2.5 * kap[i]), h_base / 12.0, h_base / 2.0))
                peaks.append((float(pts[i, 0]), float(pts[i, 1]), h_min, slope))
            else:
                for idx_p, (px, py, hm, sl) in enumerate(peaks):
                    if np.hypot(pts[i, 0] - px, pts[i, 1] - py) <= 0.05:
                        h_new = float(np.clip(1.0 / (2.5 * kap[i]), h_base / 12.0, h_base / 2.0))
                        if h_new < hm:
                            peaks[idx_p] = (float(pts[i, 0]), float(pts[i, 1]), h_new, slope)
    return peaks


def build_exact_dom(rec: dict, n_half: int = 8192) -> Polygon:
    """Evaluate exact analytic Fourier (+ notch) curve from pkl record at 2*n_half graded points!
    Eliminates the O(1/2048^2) pre-polygonization sagitta loss (~0.0004-0.001 in Lambda_k!).
    """
    if 'fourier_c' not in rec or rec['fourier_c'] is None:
        return rec['dom']
    from bem_notch_polish import graded_curve_eval, build_grading
    from bem_sqp import build_d1_multi_grading
    cf = rec['fourier_c']
    ns = rec.get('notch_specs', [])
    na = rec.get('notch_amps', None)
    meta = rec.get('meta', {})
    alpha = float(meta.get('alpha', 0.0))
    power = int(meta.get('power', 1))
    d1 = bool(meta.get('d1', False))
    tn = float(meta.get('t_notch', 0.0))
    if d1 and alpha > 0.0:
        _, t_vals, dt_du = build_d1_multi_grading(n_half, alpha, power)
    elif alpha > 0.0:
        _, t_vals, dt_du = build_grading(n_half, tn, alpha)
    else:
        t_vals = np.linspace(0.0, 2.0 * np.pi, 2 * n_half, endpoint=False)
        dt_du = np.ones_like(t_vals)
    pts, _, _, area, _ = graded_curve_eval(cf, t_vals, dt_du, ns if ns else None, na if ns else None)
    pts = pts / np.sqrt(area)
    pts -= pts.mean(axis=0)
    p = Polygon(ensure_ccw(pts))
    return p if p.is_valid else rec['dom']


def export_graded(pkl_path: str, out_json: str, h_base: float,
                  alpha_off: float = 1.0 / 12.0, curv_factor: float = 3.0,
                  min_kap: float = 20.0, slope: float = 0.25,
                  func_scale: float = float(2**32), comment: str = "",
                  hotspots_override=None):
    with open(pkl_path, 'rb') as f:
        rec = pickle.load(f)
    k = int(rec['k'])
    dom = build_exact_dom(rec, n_half=8192)
    t0 = time.time()
    hs = auto_hotspots(dom, h_base, min_kap=min_kap, slope=slope) if hotspots_override is None else hotspots_override
    print(f"[GRADED EXPORT k={k}] {pkl_path} h_base={h_base} hotspots={[(round(x,4),round(y,4),round(hm,5),sl) for x,y,hm,sl in hs]}", flush=True)
    V, T, info = mesh_domain_graded(dom, h_base, hs, alpha_off=alpha_off, curv_factor=curv_factor, smooth_iters=12)
    print(f"  mesh: {info}", flush=True)
    if not info['ok']:
        raise RuntimeError(f"Graded mesh failed: {info}")
    if info['nT'] > 200_000 or info['nV'] > 200_000:
        raise RuntimeError(f"Exceeds check.py cap: nT={info['nT']} nV={info['nV']}")

    A, B, area, E, tri_e, bdy_e_mask, int_idx, D, nodes = assemble_p2(V, T)
    evals, evecs_i = solve_fast_shift_invert(A, B, int_idx, k, n_extra=3, tol=1e-11)
    Lam = evals * area
    print(f"  Lam[{k-5}:{k+2}] = {[round(float(x), 9) for x in Lam[max(0, k-5):k+2]]}", flush=True)
    print(f"  FP Lambda_{k} = {Lam[k-1]:.11f} (BEM={rec['lam']:.11f}, diff={Lam[k-1]-rec['lam']:+.3e})", flush=True)

    nn = len(V) + len(E)
    U_k = np.zeros((nn, k), dtype=np.float64)
    U_k[int_idx, :] = evecs_i[:, :k]
    # Use func_scale parameter safely
    nbytes = export_submission_json(out_json, k, V, T, E, U_k, func_scale=func_scale, comment=comment)
    print(f"  Wrote {out_json}: {nbytes / 2**20:.2f} MiB (total {time.time()-t0:.1f}s)", flush=True)
    return float(Lam[k - 1]), info, nbytes


if __name__ == '__main__':
    pkl_path = sys.argv[1]
    out_json = sys.argv[2]
    h_base = float(sys.argv[3])
    fs = float(eval(sys.argv[4])) if len(sys.argv) > 4 else float(2**32)
    export_graded(pkl_path, out_json, h_base=h_base, func_scale=fs)
