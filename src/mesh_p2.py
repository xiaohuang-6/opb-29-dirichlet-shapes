"""Conforming quasi-uniform equilateral-lattice + Delaunay P2 mesher for arbitrary planar domains.

Supports:
  - Single or multiple connected components (MultiPolygon / list of polygons)
  - Optional holes inside polygons
  - Smooth boundary resampling by arc length (with optional curvature adaptation)
  - Interior CVT / Laplacian smoothing preserving CCW orientation and high min-angle
  - Exact topology/embedding sanity checks matching check.py rules
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, MultiPolygon, Point, LineString
from shapely.ops import unary_union
from shapely.prepared import prep


def resample_closed_curve(pts: np.ndarray, h: float, curv_adapt: float = 0.0) -> np.ndarray:
    """Resample a closed CCW polyline (N, 2) at approximately arc-length spacing h.
    If curv_adapt > 0, places slightly denser nodes in high-curvature zones (bounded by 2.5x).
    """
    pts = np.asarray(pts, dtype=np.float64)
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-12:
        pts = pts[:-1]
    n = len(pts)
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    seg = np.linalg.norm(nxt - pts, axis=1)
    L = seg.sum()
    s = np.concatenate([[0.0], np.cumsum(seg)])

    if curv_adapt > 0.0:
        # estimate discrete curvature
        v1 = pts - prv
        v2 = nxt - pts
        l1 = np.maximum(np.linalg.norm(v1, axis=1), 1e-12)
        l2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-12)
        cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
        ang = np.abs(np.arctan2(cross, dot))
        kappa = ang / (0.5 * (l1 + l2))
        k_med = max(np.median(kappa), 1e-6)
        w = np.clip(1.0 + curv_adapt * (kappa / k_med), 1.0, 2.5)
        # integrate weight along segments
        w_mid = 0.5 * (w + np.roll(w, -1))
        ws = np.concatenate([[0.0], np.cumsum(w_mid * seg)])
        wtot = ws[-1]
        m = max(12, int(np.round(L / h * (wtot / L / np.mean(w_mid)))))
        # better: target spacing h/w
        m = max(12, int(np.round(wtot / h)))
        targets = np.linspace(0.0, wtot, m, endpoint=False)
        px = np.concatenate([pts[:, 0], [pts[0, 0]]])
        py = np.concatenate([pts[:, 1], [pts[0, 1]]])
        x = np.interp(targets, ws, px)
        y = np.interp(targets, ws, py)
        return np.column_stack([x, y])

    m = max(12, int(np.round(L / h)))
    targets = np.linspace(0.0, L, m, endpoint=False)
    px = np.concatenate([pts[:, 0], [pts[0, 0]]])
    py = np.concatenate([pts[:, 1], [pts[0, 1]]])
    x = np.interp(targets, s, px)
    y = np.interp(targets, s, py)
    return np.column_stack([x, y])


def ensure_ccw(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return pts if area2 > 0 else pts[::-1].copy()


def mesh_domain(poly: Polygon | MultiPolygon, h: float, smooth_iters: int = 8,
                curv_adapt: float = 0.0, min_bdy_dist_factor: float = 0.58,
                skip_resample: bool = False):
    """Build a conforming CCW triangular mesh of a shapely Polygon/MultiPolygon.

    Returns (V, T, bdy_loops_vidx, info_dict) where:
      - V: (nV, 2) float64 vertices
      - T: (nT, 3) int64 CCW triangles
      - bdy_loops_vidx: list of 1D int arrays listing boundary vertex indices
    """
    if isinstance(poly, Polygon):
        polys = [poly]
    else:
        polys = list(poly.geoms)

    # Resample boundary loops (exteriors CCW, holes CW)
    bdy_pts_list = []
    bdy_loops_vidx = []
    clean_polys = []
    offset = 0
    for p in polys:
        ext = ensure_ccw(np.asarray(p.exterior.coords)[:-1])
        ext_r = ext.copy() if skip_resample else resample_closed_curve(ext, h, curv_adapt=curv_adapt)
        bdy_pts_list.append(ext_r)
        bdy_loops_vidx.append(np.arange(offset, offset + len(ext_r), dtype=np.int64))
        offset += len(ext_r)
        holes_r = []
        for interior in p.interiors:
            hole = ensure_ccw(np.asarray(interior.coords)[:-1])
            hr = (hole[::-1].copy()) if skip_resample else resample_closed_curve(hole, h, curv_adapt=curv_adapt)[::-1].copy()
            bdy_pts_list.append(hr)
            bdy_loops_vidx.append(np.arange(offset, offset + len(hr), dtype=np.int64))
            offset += len(hr)
            holes_r.append(hr)
        clean_polys.append(Polygon(ext_r, holes_r))

    domain = unary_union(clean_polys)
    if not domain.is_valid:
        domain = domain.buffer(0)
    bdy_pts = np.vstack(bdy_pts_list)
    n_bdy = len(bdy_pts)
    bdy_geom = domain.boundary

    # Generate regular equilateral lattice inside shrunk domain
    xmin, ymin, xmax, ymax = domain.bounds
    dy = h * np.sqrt(3.0) * 0.5
    ys = np.arange(ymin + 0.1 * h, ymax, dy)
    xs_base = np.arange(xmin - h, xmax + h, h)
    grid_pts = []
    for r, y in enumerate(ys):
        shift = 0.5 * h if (r % 2 == 1) else 0.0
        xs = xs_base + shift
        pts_row = np.column_stack([xs, np.full_like(xs, y)])
        grid_pts.append(pts_row)
    cand = np.vstack(grid_pts)

    # Filter points strictly inside domain and at distance >= min_bdy_dist_factor * h from boundary
    # Fast vectorized prefilter via polygon bbox & shapely 2.x vectorized predicates!
    import shapely
    d_min = min_bdy_dist_factor * h
    pt_geoms = shapely.points(cand[:, 0], cand[:, 1])
    inside = shapely.contains(domain, pt_geoms)
    cand = cand[inside]
    pt_geoms = pt_geoms[inside]
    if len(cand) > 0:
        # Compute distance to boundary
        dist = shapely.distance(pt_geoms, bdy_geom)
        cand = cand[dist >= d_min]

    V = np.vstack([bdy_pts, cand]) if len(cand) > 0 else bdy_pts.copy()

    # Delaunay triangulation and exterior removal
    tri = Delaunay(V)
    T = tri.simplices.copy()

    # Ensure CCW
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = det < 0
    if np.any(flip):
        T[flip] = T[flip][:, [0, 2, 1]]
        det[flip] = -det[flip]
    T = T[det > 1e-18]

    # Filter triangles whose centroid is inside the domain
    cent = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3.0
    c_geoms = shapely.points(cent[:, 0], cent[:, 1])
    keep = shapely.contains(domain, c_geoms)
    T = T[keep]

    # Extra safeguard: reject any triangle whose midpoint of an edge lies outside domain (concave ear)
    # Wait: if boundary is finely sampled relative to curvature, Delaunay keeps all boundary segments!
    # Check if all intended boundary edges exist in T.
    bdy_edge_set = set()
    for lp in bdy_loops_vidx:
        m = len(lp)
        for i in range(m):
            a, b = int(lp[i]), int(lp[(i + 1) % m])
            bdy_edge_set.add((a, b) if a < b else (b, a))

    tri_edge_counts = {}
    for a, b, c in T:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            k = (u, v) if u < v else (v, u)
            tri_edge_counts[k] = tri_edge_counts.get(k, 0) + 1

    missing_bdy = [e for e in bdy_edge_set if tri_edge_counts.get(e, 0) != 1]
    extra_bdy = [e for e, cnt in tri_edge_counts.items() if cnt == 1 and e not in bdy_edge_set]

    # Remove unused interior vertices and re-index (keeping boundary vertices in order 0..n_bdy-1)
    used = np.zeros(len(V), dtype=bool)
    used[T.ravel()] = True
    if not np.all(used[:n_bdy]):
        missing_bdy.append((-1, -1))
    remap = np.full(len(V), -1, dtype=np.int64)
    keep_v = np.where(used)[0]
    remap[keep_v] = np.arange(len(keep_v), dtype=np.int64)
    V = V[keep_v].copy()
    T = remap[T].copy()
    bdy_loops_vidx = [remap[lp] for lp in bdy_loops_vidx if np.all(remap[lp] >= 0)]
    is_bdy = np.zeros(len(V), dtype=bool)
    for lp in bdy_loops_vidx:
        is_bdy[lp] = True

    # Laplacian smoothing of interior vertices (only accept move if adjacent triangles remain strictly CCW)
    if smooth_iters > 0 and np.any(~is_bdy):
        adj = [[] for _ in range(len(V))]
        vtris = [[] for _ in range(len(V))]
        for ti, (a, b, c) in enumerate(T):
            adj[a].extend((b, c))
            adj[b].extend((a, c))
            adj[c].extend((a, b))
            vtris[a].append(ti)
            vtris[b].append(ti)
            vtris[c].append(ti)
        adj = [np.unique(lst) for lst in adj]
        int_nodes = np.where(~is_bdy)[0]
        # Build neighbor average in vectorized steps where possible, with safe rollback
        for _ in range(smooth_iters):
            V_old = V.copy()
            V_new = V.copy()
            for v in int_nodes:
                nb = adj[v]
                if len(nb) > 0:
                    V_new[v] = V_old[nb].mean(axis=0)
            # Check triangle determinants
            p0, p1, p2 = V_new[T[:, 0]], V_new[T[:, 1]], V_new[T[:, 2]]
            d_new = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
            bad_t = np.where(d_new <= 1e-12)[0]
            if len(bad_t) == 0:
                V = V_new
            else:
                bad_v = set(T[bad_t].ravel().tolist())
                for v in bad_v:
                    V_new[v] = V_old[v]
                p0, p1, p2 = V_new[T[:, 0]], V_new[T[:, 1]], V_new[T[:, 2]]
                d_new = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
                if np.all(d_new > 1e-12):
                    V = V_new
                else:
                    break

    # Compute mesh quality stats
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    e0 = np.linalg.norm(p2 - p1, axis=1)
    e1 = np.linalg.norm(p0 - p2, axis=1)
    e2 = np.linalg.norm(p1 - p0, axis=1)
    # angles via law of cosines
    c0 = np.clip((e1**2 + e2**2 - e0**2) / (2 * e1 * e2), -1.0, 1.0)
    c1 = np.clip((e0**2 + e2**2 - e1**2) / (2 * e0 * e2), -1.0, 1.0)
    c2 = np.clip((e0**2 + e1**2 - e2**2) / (2 * e0 * e1), -1.0, 1.0)
    min_ang = float(np.degrees(np.arccos(np.max(np.column_stack([c0, c1, c2])))))
    area_ratio = float(det.max() / det.min()) if det.min() > 0 else np.inf

    info = {
        'nV': len(V),
        'nT': len(T),
        'area': float(0.5 * det.sum()),
        'poly_area': float(domain.area),
        'min_angle_deg': min_ang,
        'area_ratio': area_ratio,
        'missing_bdy': len(missing_bdy),
        'extra_bdy': len(extra_bdy),
        'ok': (len(missing_bdy) == 0 and len(extra_bdy) == 0 and float(det.min()) > 0),
    }
    return V, T, bdy_loops_vidx, info


def mesh_fourier_components(comps, h: float, smooth_iters: int = 8, curv_adapt: float = 0.0,
                            n_curve: int = 512):
    """Build Polygon/MultiPolygon from a list of Fourier component dicts and mesh it.
    Each comp dict: {'cx': float, 'cy': float, 'r0': float, 'a': [...], 'b': [...]}
    or {'pts': (M, 2) array}.
    """
    polys = []
    for c in comps:
        if 'pts' in c:
            pts = np.asarray(c['pts'], dtype=np.float64)
        else:
            th = np.linspace(0.0, 2.0 * np.pi, n_curve, endpoint=False)
            r = np.full_like(th, c['r0'])
            for m_idx, (am, bm) in enumerate(zip(c.get('a', []), c.get('b', [])), start=1):
                r = r + am * np.cos(m_idx * th) + bm * np.sin(m_idx * th)
            if 'exp_a' in c or 'exp_b' in c:
                s = np.zeros_like(th)
                for m_idx, (am, bm) in enumerate(zip(c.get('exp_a', []), c.get('exp_b', [])), start=1):
                    s = s + am * np.cos(m_idx * th) + bm * np.sin(m_idx * th)
                r = c['r0'] * np.exp(s)
            r = np.maximum(r, 1e-4)
            pts = np.column_stack([c['cx'] + r * np.cos(th), c['cy'] + r * np.sin(th)])
        polys.append(Polygon(ensure_ccw(pts)))
    dom = unary_union(polys) if len(polys) > 1 else polys[0]
    return mesh_domain(dom, h=h, smooth_iters=smooth_iters, curv_adapt=curv_adapt)


def build_edges(T: np.ndarray):
    """Build unique undirected edge list E (nE, 2) and triangle-to-edge map tri_e (nT, 3)
    matching local node order: opposite vertex 0=(1,2), 1=(2,0), 2=(0,1).
    """
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    e0 = np.sort(np.column_stack([b, c]), axis=1)
    e1 = np.sort(np.column_stack([c, a]), axis=1)
    e2 = np.sort(np.column_stack([a, b]), axis=1)
    all_e = np.vstack([e0, e1, e2])
    nT = len(T)
    # Encode pair as int64 for fast unique
    key = (all_e[:, 0].astype(np.int64) << 32) | all_e[:, 1].astype(np.int64)
    uniq_k, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    E = np.column_stack([uniq_k >> 32, uniq_k & 0xFFFFFFFF]).astype(np.int64)
    tri_e = inv.reshape(3, nT).T
    bdy_e_mask = (counts == 1)
    return E, tri_e, bdy_e_mask


if __name__ == '__main__':
    # Quick self-test on a unit disk
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    p = Polygon(np.column_stack([np.cos(th), np.sin(th)]))
    V, T, loops, info = mesh_domain(p, h=0.06, smooth_iters=8)
    print('disk test:', info)
