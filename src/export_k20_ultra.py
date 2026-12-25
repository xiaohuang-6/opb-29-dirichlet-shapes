"""Ultra-compact single-transition equilateral-interior P2 mesh builder for k=20!

Saves ~15,000-20,000 triangles vs multi-row offset rings by placing the pure equilateral
lattice (`h_int`, smooth_iters=0..3 so bulk triangles stay exact 60-60-60!) right up to
`0.85 * h_int` from the boundary, with optional single gentle boundary band (`h_bdy`),
exact mean-zero chord offset (+kappa * h^2 / 12), and all 4 curvature hotspots!
"""
from __future__ import annotations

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
from p2_sdp_polish import polish_json_p2


def mesh_ultra(dom: Polygon, h_int: float, h_bdy: float, hotspots,
               alpha_off: float = 1.0 / 12.0, curv_factor: float = 3.5,
               smooth_iters: int = 2, n_rings: int = 1):
    t0 = time.time()
    ext_hi = ensure_ccw(np.asarray(dom.exterior.coords)[:-1])
    bdy_pts, _ = resample_by_field(ext_hi, h_bdy, hotspots, alpha_off=alpha_off, curv_factor=curv_factor)
    n_bdy = len(bdy_pts)
    domain = Polygon(bdy_pts)
    assert domain.is_valid
    bdy_geom = domain.boundary
    xmin, ymin, xmax, ymax = domain.bounds

    def gen_lattice(bx0, by0, bx1, by1, hl):
        dy = hl * np.sqrt(3.0) * 0.5
        ys = np.arange(by0, by1, dy)
        xs_b = np.arange(bx0 - hl, bx1 + hl, hl)
        rows = [np.column_stack([xs_b + (0.5 * hl if (r % 2 == 1) else 0.0), np.full_like(xs_b, y)])
                for r, y in enumerate(ys)]
        return np.vstack(rows) if rows else np.empty((0, 2))

    cand_list = []
    # 1. Exact hotspot rings (tiny cost: ~1500 tris total for all 4 corners!)
    if hotspots:
        h_min_g = min(hs[2] for hs in hotspots)
        lvl_hs = []
        c = h_min_g
        while c < 0.72 * h_int:
            lvl_hs.append(c); c *= 1.75
        for hl in lvl_hs:
            sub = []
            for cx, cy, hm, sl in hotspots:
                r_out = (1.6 * hl) / max(sl, 1e-6) + 2.0 * hl
                raw = gen_lattice(max(xmin, cx - r_out), max(ymin, cy - r_out),
                                  min(xmax, cx + r_out), min(ymax, cy + r_out), hl)
                if len(raw) > 0: sub.append(raw)
            if not sub: continue
            raw = np.vstack(sub)
            ht = target_h_field(raw, h_int, hotspots)
            mask = (ht <= 1.35 * hl) & (ht >= (0.0 if hl == lvl_hs[0] else 0.68 * hl))
            raw = raw[mask]
            if len(raw) == 0: continue
            pg = shapely.points(raw[:, 0], raw[:, 1])
            ins = shapely.contains(domain, pg)
            raw = raw[ins]; pg = pg[ins]
            if len(raw) == 0: continue
            keep = shapely.distance(pg, bdy_geom) >= 0.56 * hl
            if np.any(keep):
                cand_list.append((raw[keep], np.full(int(np.sum(keep)), hl)))

    # 2. Optional lean boundary offset rings (n_rings=0 or 1!)
    d_cut = 0.58 * h_int
    if n_rings >= 1 and h_bdy < 0.80 * h_int:
        hm = min(h_bdy * 1.45, 0.72 * h_int)
        d_off = 0.90 * h_bdy
        for ir in range(n_rings):
            hl = h_bdy if ir == 0 else hm
            if ir > 0:
                d_off += 0.95 * hl
            pts_r, _ = resample_by_field(ext_hi, hl, hotspots, alpha_off=0.0, curv_factor=curv_factor)
            nxt_r, prv_r = np.roll(pts_r, -1, 0), np.roll(pts_r, 1, 0)
            tang = nxt_r - prv_r
            tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
            in_nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
            ring = pts_r + d_off * in_nrm
            pgr = shapely.points(ring[:, 0], ring[:, 1])
            ok = shapely.contains(domain, pgr)
            ring = ring[ok]; pgr = pgr[ok]
            if len(ring) == 0: continue
            ok2 = shapely.distance(pgr, bdy_geom) >= max(0.56 * hl, 0.72 * d_off)
            if hotspots:
                ok2 = ok2 & (target_h_field(ring, h_int, hotspots) >= 0.65 * hl)
            if np.any(ok2):
                cand_list.append((ring[ok2], np.full(int(np.sum(ok2)), hl)))
        d_cut = max(0.58 * h_int, d_off + 0.68 * h_int)

    # 3. Pure equilateral bulk lattice!
    raw = gen_lattice(xmin + 0.08 * h_int, ymin + 0.08 * h_int, xmax, ymax, h_int)
    pg = shapely.points(raw[:, 0], raw[:, 1])
    ins = shapely.contains(domain, pg)
    raw = raw[ins]; pg = pg[ins]
    keep = shapely.distance(pg, bdy_geom) >= d_cut
    if hotspots:
        keep = keep & (target_h_field(raw, h_int, hotspots) >= 0.70 * h_int)
    if np.any(keep):
        cand_list.append((raw[keep], np.full(int(np.sum(keep)), h_int)))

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
        T[fl] = T[fl][:, [0, 2, 1]]; det[fl] = -det[fl]
    T = T[det > 1e-18]
    cent = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3.0
    T = T[shapely.contains(domain, shapely.points(cent[:, 0], cent[:, 1]))]

    bdy_edge_set = {(i, (i + 1) % n_bdy) if i < (i + 1) % n_bdy else ((i + 1) % n_bdy, i) for i in range(n_bdy)}
    edge_cnt = {}
    for a, b, c in T:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            e = (u, v) if u < v else (v, u)
            edge_cnt[e] = edge_cnt.get(e, 0) + 1
    missing = sum(1 for e in bdy_edge_set if edge_cnt.get(e, 0) != 1)
    extra = sum(1 for e, cnt in edge_cnt.items() if cnt == 1 and e not in bdy_edge_set)

    used = np.zeros(len(V), dtype=bool); used[T.ravel()] = True
    if not np.all(used[:n_bdy]): missing += 1
    remap = np.full(len(V), -1, dtype=np.int64)
    kv = np.where(used)[0]; remap[kv] = np.arange(len(kv), dtype=np.int64)
    V = V[kv].copy(); T = remap[T].copy()
    is_bdy = np.zeros(len(V), dtype=bool); is_bdy[remap[:n_bdy]] = True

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
            if np.all(d_new > 1e-16): V = V_new
            else: break

    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    info = {'nV': len(V), 'nT': len(T), 'n_bdy': n_bdy, 'ok': (missing == 0 and extra == 0 and float(det.min()) > 0), 'mesh_s': time.time() - t0}
    return V, T, info


if __name__ == '__main__':
    tag, hi, hb, nr, sm = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    with open('polished/k20_M384.pkl', 'rb') as f: r = pickle.load(f)
    dom = build_exact_dom(r, n_half=12288); pts = np.asarray(dom.exterior.coords)[:-1]
    c0 = np.array([dom.centroid.x, dom.centroid.y]); pc = pts - c0
    nxt, prv = np.roll(pc, -1, 0), np.roll(pc, 1, 0); v1 = pc - prv; v2 = nxt - pc
    kap = 2 * (v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]) / np.maximum(
        np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) * np.linalg.norm(nxt - prv, axis=1), 1e-30)
    def pk(mask):
        idx = np.where(mask)[0]; i = idx[np.argmin(kap[idx])]; return float(pts[i, 0]), float(pts[i, 1])
    t0 = pk(np.abs(pc[:, 1]) < 0.05); t1 = pk((pc[:, 1] > 0.15) & (pc[:, 0] > 0.1))
    t2 = pk((pc[:, 1] < -0.15) & (pc[:, 0] > 0.1)); t3 = pk(pc[:, 0] < -0.25)
    hs = [(t0[0], t0[1], 0.00022, 0.11), (t1[0], t1[1], 0.00038, 0.11),
          (t2[0], t2[1], 0.00038, 0.11), (t3[0], t3[1], 0.00070, 0.15)]
    V, T, info = mesh_ultra(dom, hi, hb, hs, n_rings=nr, smooth_iters=sm)
    print(f"[{tag}] hi={hi} hb={hb} nr={nr} sm={sm}: {info}", flush=True)
    if not info['ok'] or info['nT'] > 199_500 or info['nV'] > 199_500:
        sys.exit(0)
    A, B, area, E, tri_e, bem, iidx, D, nodes = assemble_p2(V, T)
    evals, evecs_i = solve_fast_shift_invert(A, B, iidx, 20, n_extra=4, tol=1e-11)
    Lam = evals * area
    print(f"  init Lam[15:20]={np.round(Lam[15:20],9)} mean={np.mean(Lam[15:20]):.11f} sp={Lam[19]-Lam[15]:.2e}", flush=True)
    nn = len(V) + len(E)
    U_k = np.zeros((nn, 20), dtype=np.float64); U_k[iidx, :] = evecs_i[:, :20]
    out = f"slurm_out3/{tag}.json"
    fs = float(2**30)
    nb_bytes = export_submission_json(out, 20, V, T, E, U_k, func_scale=fs, comment=f'P29 k=20 M=384 {tag}')
    print(f"  Wrote {out}: {nb_bytes / 2**20:.2f} MiB", flush=True)
    polish_json_p2(out, out, mult=5, max_iters=14, t_init=2e-7, smooth_passes=8, func_scale=fs,
                   comment=f'P29 k=20 M=384 {tag} + P2-SDP')
