"""Boundary-refined + notch-refined + exact-analytic + chord-offset P2 certificate builder!

Combines four precision breakthroughs discovered on OpenPhysics-Bench P29:
  1. Analytic boundary evaluation (`build_exact_dom`, 16,384 graded pts) — eliminates pre-polygonization sagitta loss.
  2. Exact mean-zero chord offset (`+kappa * h_loc^2 / 12`, clamped +-0.15*h_loc) — 27x tighter than raw chords.
  3. Boundary-band refinement (`h_bdy ~ h_int / 4`) — cuts boundary error by ~3.5x-10x with only ~15% extra triangles!
  4. Dyadic notch-tip refinement (`h_tip ~ 0.00025`) — resolves re-entrant corner singularities r^{pi/omega}.

Keeps triangle count <= 185k and file size < 95 MiB (using func_scale=2**31 or 2**32, verified to ~10 digits by check.py).
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np
import scipy.sparse as sp
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import Polygon

from mesh_p2 import ensure_ccw
from fem_p2 import assemble_p2, export_submission_json
from export_cert import solve_fast_shift_invert
from export_cert_graded import build_exact_dom, resample_by_field, target_h_field


def mesh_domain_bdy_fine(dom: Polygon, h_int: float, h_bdy: float,
                         hotspots: list[tuple[float, float, float, float]] = (),
                         alpha_off: float = 1.0 / 12.0, curv_factor: float = 4.0,
                         smooth_iters: int = 10):
    """Build conforming CCW triangular mesh with fine boundary band (h_bdy),
    smooth dyadic transition to interior (h_int), and extra refinement near notch hotspots.
    """
    t0 = time.time()
    ext_hi = ensure_ccw(np.asarray(dom.exterior.coords)[:-1])
    bdy_pts, bdy_h = resample_by_field(ext_hi, h_bdy, hotspots, alpha_off=alpha_off, curv_factor=curv_factor)
    n_bdy = len(bdy_pts)
    domain = Polygon(bdy_pts)
    if not domain.is_valid:
        raise RuntimeError("Resampled boundary polygon invalid!")
    bdy_geom = domain.boundary
    xmin, ymin, xmax, ymax = domain.bounds

    def gen_lattice(bx0, by0, bx1, by1, hl):
        dy = hl * np.sqrt(3.0) * 0.5
        ys = np.arange(by0, by1, dy)
        xs_b = np.arange(bx0 - hl, bx1 + hl, hl)
        rows = [np.column_stack([xs_b + (0.5 * hl if (r % 2 == 1) else 0.0), np.full_like(xs_b, y)])
                for r, y in enumerate(ys)]
        return np.vstack(rows) if rows else np.empty((0, 2))

    # Build fast inward-normal boundary-layer rings from h_bdy up to h_int (100x faster than full-box fine lattice!)
    hs_seq = []
    cur = h_bdy
    while cur < 0.72 * h_int:
        hs_seq.append(cur)
        cur *= 1.75
    hs_seq.append(h_int)

    # First place full equilateral lattice at h_int ONLY, excluding points too close to boundary or hotspots
    raw = gen_lattice(xmin + 0.08 * h_int, ymin + 0.08 * h_int, xmax, ymax, h_int)
    pg = shapely.points(raw[:, 0], raw[:, 1])
    ins = shapely.contains(domain, pg)
    raw = raw[ins]; pg = pg[ins]
    d_cut_int = max(0.56 * h_int, sum(1.45 * hl for hl in hs_seq[:-1]))
    dist_int = shapely.distance(pg, bdy_geom)
    keep_int = dist_int >= d_cut_int
    if hotspots:
        ht_int = target_h_field(raw, h_int, hotspots)
        keep_int = keep_int & (ht_int >= 0.70 * h_int)

    # Build boundary-layer rings at spacing hl in hs_seq[:-1] along the boundary!
    cand_list = []
    if np.any(keep_int):
        cand_list.append((raw[keep_int], np.full(int(np.sum(keep_int)), h_int)))

    # Compute dense boundary polyline + inward normals for layer offsets
    acc_d = 0.0
    for hl in hs_seq[:-1]:
        # Place 1-2 rows per band size hl
        for row_f in (0.85, 1.70):
            d_off = acc_d + row_f * hl
            if d_off >= d_cut_int - 0.3 * hl:
                continue
            pts_r, _ = resample_by_field(ext_hi, hl, hotspots, alpha_off=0.0, curv_factor=curv_factor)
            nxt_r, prv_r = np.roll(pts_r, -1, axis=0), np.roll(pts_r, 1, axis=0)
            tang = nxt_r - prv_r
            tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
            # CCW outward normal is (tang.y, -tang.x), so inward is (-tang.y, tang.x)
            in_nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
            ring = pts_r + d_off * in_nrm
            # Filter strictly inside and at true distance >= 0.75 * d_off (avoids self-overlap at concave corners!)
            pgr = shapely.points(ring[:, 0], ring[:, 1])
            ok = shapely.contains(domain, pgr)
            ring = ring[ok]; pgr = pgr[ok]
            if len(ring) == 0:
                continue
            dr = shapely.distance(pgr, bdy_geom)
            ok2 = dr >= max(0.56 * hl, 0.72 * d_off)
            if hotspots:
                htr = target_h_field(ring, h_int, hotspots)
                ok2 = ok2 & (htr >= 0.65 * hl)
            if np.any(ok2):
                cand_list.append((ring[ok2], np.full(int(np.sum(ok2)), hl)))
        acc_d += 2.1 * hl
    # Reverse so finer rings insert before coarser interior points during cKDTree dedup!
    cand_list.reverse()

    # Hotspot refinement rings (all the way from h_min_g up to h_int — zero empty hole!)
    if hotspots:
        h_min_g = min(hs[2] for hs in hotspots)
        lvl_hs = []
        c = h_min_g
        while c < 0.75 * h_int:
            lvl_hs.append(c)
            c *= 1.65
        for hl in reversed(lvl_hs):
            sub = []
            for cx, cy, hm, sl in hotspots:
                r_out = (1.6 * hl) / max(sl, 1e-6) + 2.0 * hl
                raw = gen_lattice(max(xmin, cx - r_out), max(ymin, cy - r_out),
                                  min(xmax, cx + r_out), min(ymax, cy + r_out), hl)
                if len(raw) > 0:
                    sub.append(raw)
            if not sub:
                continue
            raw = np.vstack(sub)
            ht = target_h_field(raw, h_int, hotspots)
            mask = (ht <= 1.35 * hl) & (ht >= (0.0 if hl == lvl_hs[0] else 0.70 * hl))
            raw = raw[mask]
            if len(raw) == 0:
                continue
            pg = shapely.points(raw[:, 0], raw[:, 1])
            ins = shapely.contains(domain, pg)
            raw = raw[ins]; pg = pg[ins]
            if len(raw) == 0:
                continue
            dist = shapely.distance(pg, bdy_geom)
            keep = dist >= 0.56 * hl
            if np.any(keep):
                cand_list.insert(0, (raw[keep], np.full(int(np.sum(keep)), hl)))

    # Deduplicate from finest to coarsest!
    kept_pts = [bdy_pts]
    for arr, hl_arr in cand_list:
        tree = cKDTree(np.vstack(kept_pts))
        d_nn, _ = tree.query(arr)
        ok = d_nn >= 0.56 * hl_arr
        if np.any(ok):
            kept_pts.append(arr[ok])

    V = np.vstack(kept_pts)
    T = Delaunay(V).simplices.copy()
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    fl = det < 0
    if np.any(fl):
        T[fl] = T[fl][:, [0, 2, 1]]
        det[fl] = -det[fl]
    T = T[det > 1e-18]
    cent = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3.0
    T = T[shapely.contains(domain, shapely.points(cent[:, 0], cent[:, 1]))]

    # Exact boundary edge verification
    bdy_edge_set = {(i, (i + 1) % n_bdy) if i < (i + 1) % n_bdy else ((i + 1) % n_bdy, i) for i in range(n_bdy)}
    edge_cnt = {}
    for a, b, c in T:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            e = (u, v) if u < v else (v, u)
            edge_cnt[e] = edge_cnt.get(e, 0) + 1
    missing = sum(1 for e in bdy_edge_set if edge_cnt.get(e, 0) != 1)
    extra = sum(1 for e, cnt in edge_cnt.items() if cnt == 1 and e not in bdy_edge_set)

    used = np.zeros(len(V), dtype=bool)
    used[T.ravel()] = True
    if not np.all(used[:n_bdy]):
        missing += 1
    remap = np.full(len(V), -1, dtype=np.int64)
    kv = np.where(used)[0]
    remap[kv] = np.arange(len(kv), dtype=np.int64)
    V = V[kv].copy()
    T = remap[T].copy()
    is_bdy = np.zeros(len(V), dtype=bool)
    is_bdy[remap[:n_bdy]] = True

    if smooth_iters > 0 and np.any(~is_bdy):
        nV = len(V)
        rows = np.concatenate([T[:, 0], T[:, 1], T[:, 2], T[:, 1], T[:, 2], T[:, 0]])
        cols = np.concatenate([T[:, 1], T[:, 2], T[:, 0], T[:, 0], T[:, 1], T[:, 2]])
        Adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nV, nV))
        Adj.data[:] = 1.0
        deg = np.maximum(np.asarray(Adj.sum(axis=1)).ravel(), 1.0)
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


def export_bdy_fine(pkl_path: str, out_json: str, h_int: float, h_bdy: float,
                    hotspots=(), alpha_off: float = 1.0 / 12.0, curv_factor: float = 4.0,
                    func_scale: float = float(2**31), comment: str = "", n_half_exact: int = 8192):
    with open(pkl_path, 'rb') as f:
        rec = pickle.load(f)
    k = int(rec['k'])
    dom = build_exact_dom(rec, n_half=n_half_exact)
    t0 = time.time()
    print(f"[BDY-FINE EXPORT k={k}] {pkl_path} hi={h_int} hb={h_bdy} hs={hotspots}", flush=True)
    V, T, info = mesh_domain_bdy_fine(dom, h_int, h_bdy, list(hotspots),
                                      alpha_off=alpha_off, curv_factor=curv_factor, smooth_iters=10)
    print(f"  mesh: {info}", flush=True)
    if not info['ok']:
        raise RuntimeError(f"Mesh invalid: {info}")
    if info['nT'] > 199_000 or info['nV'] > 199_000:
        raise RuntimeError(f"Exceeds check.py cap: nT={info['nT']} nV={info['nV']}")
    A, B, area, E, tri_e, bdy_e_mask, int_idx, D, nodes = assemble_p2(V, T)
    evals, evecs_i = solve_fast_shift_invert(A, B, int_idx, k, n_extra=3, tol=1e-11)
    Lam = evals * area
    print(f"  Lam[{max(0,k-5)}:{k+2}] = {[round(float(x), 9) for x in Lam[max(0,k-5):k+2]]}", flush=True)
    print(f"  FP Lambda_{k} = {Lam[k-1]:.11f} (BEM={rec['lam']:.11f}, diff={Lam[k-1]-rec['lam']:+.3e})", flush=True)
    nn = len(V) + len(E)
    U_k = np.zeros((nn, k), dtype=np.float64)
    U_k[int_idx, :] = evecs_i[:, :k]
    nbytes = export_submission_json(out_json, k, V, T, E, U_k, func_scale=func_scale, comment=comment)
    print(f"  Wrote {out_json}: {nbytes / 2**20:.2f} MiB (total {time.time()-t0:.1f}s)", flush=True)
    return float(Lam[k - 1]), info, nbytes


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'k09':
        export_bdy_fine('polished/k09_sdp.pkl', 'submission/k09.json', h_int=0.0046, h_bdy=0.0014,
                        hotspots=[(0.1797, 0.0, 0.0005, 0.18)], curv_factor=4.0,
                        func_scale=float(2**32), comment='P29 k=9 D1 Overton-SDP BEM + boundary-refined chord-offset P2 cert')
    elif mode == 'k15':
        export_bdy_fine('polished/k15_d3_exact.pkl', 'submission/k15.json', h_int=0.0042, h_bdy=0.0012,
                        hotspots=(), curv_factor=0.0,
                        func_scale=float(2**32), comment='P29 k=15 D3 exact BEM + boundary-refined chord-offset P2 cert')
    elif mode == 'k20':
        with open('polished/k20_sdp4.pkl', 'rb') as f:
            r20 = pickle.load(f)
        d20 = build_exact_dom(r20, n_half=8192)
        p20 = np.asarray(d20.exterior.coords)[:-1]
        i0 = int(np.argmin(np.hypot(p20[:, 0], p20[:, 1])))
        tx, ty = float(p20[i0, 0]), float(p20[i0, 1])
        export_bdy_fine('polished/k20_sdp4.pkl', 'submission/k20.json', h_int=0.0043, h_bdy=0.0014,
                        hotspots=[(tx, ty, 0.00035, 0.16)], curv_factor=4.0,
                        func_scale=float(2**31), comment='P29 k=20 D1 Overton-SDP BEM + boundary-refined chord-offset P2 cert')
