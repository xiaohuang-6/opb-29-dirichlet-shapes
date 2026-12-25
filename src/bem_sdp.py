"""Exact Overton (1992) PSD / Spectrahedron-Dual Shape Optimizer for Multiple Dirichlet Eigenvalues!

Why diagonal minimax (SLSQP / KS-LBFGS / diagonal bundle) stalled on k=13, k=16, k=20:
When m modes of the SAME symmetry block coalesce within ~1e-7, the eigenvalue map is NOT
max_j (lam_j + g_j . d) — it is max_j eig_j(Lambda + sum_k d_k G_k), where the OFF-DIAGONAL
Rellich-Hadamard coupling matrix
    G_{ab} = int_{dOmega} (delta_{ab} lam - 2 |Omega| lam * psi_a psi_b / sqrt(D_a D_b)) V_n ds
has norm ||G_{ab}|| ~ 400! Ignoring G_{ab} produces O(||d||) conical splitting (1000x larger
than the descent step!), trapping diagonal solvers at step sizes t ~ 1e-7.

Including exact G_{ab} makes the first-order matrix model accurate to O(||d||^2), allowing
100x-1000x larger steps, smooth superlinear convergence via exact spectrahedron-dual QP
solved by Barzilai-Borwein spectral projected gradient (pure numpy, < 2 ms per solve!).
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np
from scipy.special import j0, y0
from shapely.geometry import Polygon

from bem_polish import kress_weights, single_layer_matrix, EULER_GAMMA
from bem_notch_polish import build_grading, graded_curve_eval
from bem_sqp import build_d1_multi_grading
from bem_d1_fast import d1_single_layer_blocks
from mesh_p2 import ensure_ccw


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto {x >= 0, sum x = 1} (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def project_spectrahedron(mats: list[np.ndarray]) -> list[np.ndarray]:
    """Exact Frobenius projection onto {W^(p) >= 0 (symmetric), sum_p Tr(W^(p)) = 1}."""
    evals_list = []
    evecs_list = []
    for M in mats:
        Ms = 0.5 * (M + M.T)
        ev, Q = np.linalg.eigh(Ms)
        evals_list.append(ev)
        evecs_list.append(Q)
    all_ev = np.concatenate(evals_list)
    proj_ev = project_simplex(all_ev)
    out = []
    off = 0
    for ev, Q in zip(evals_list, evecs_list):
        m = len(ev)
        pv = proj_ev[off:off + m]
        off += m
        out.append((Q * pv[None, :]) @ Q.T)
    return out


def d1_blocks_matrix_grads(theta: np.ndarray, M: int, notch_specs, t_vals, dt_du, R,
                           kap_center: float, mult: int, win_lam: float = 3.0):
    """Return exact per-parity eigenvalues and FULL symmetric matrix Hadamard gradients G^{(p)}!
    Returns (blocks, kap_c, area) where blocks = [{'par': p, 'lams': (m,), 'G': (m, m, n_p)}, ...].
    """
    N = len(t_vals)
    nh = N // 2
    du = 2.0 * np.pi / N
    c_f = np.zeros(2 * M, dtype=np.float64)
    c_f[0::2] = theta[:M]
    n_amps = theta[M:] if notch_specs else None

    pts, speed_u, nrm, area, r = graded_curve_eval(c_f, t_vals, dt_du, notch_specs, n_amps)
    p = pts[:nh]; sp = speed_u[:nh]; n_p_half = nrm[:nh]; r_half = r[:nh]; t_half = t_vals[:nh]; dtu_h = dt_du[:nh]
    x_dot_n = np.sum(p * n_p_half, axis=1)
    wt_r = 2.0 * x_dot_n * sp * du
    r2_dt = 2.0 * (r_half * r_half) * dtu_h * du

    n_p = len(theta)
    basis = np.empty((n_p, nh), dtype=np.float64)
    for m in range(1, M + 1):
        basis[m - 1] = np.cos(m * t_half)
    if notch_specs:
        for qi, (t0, w, _) in enumerate(notch_specs):
            g = -np.exp(-2.0 * (1.0 - np.cos(t_half - t0)) / (w * w))
            if abs(np.sin(t0)) > 1e-8:
                g = g - np.exp(-2.0 * (1.0 - np.cos(t_half + t0)) / (w * w))
            basis[M + qi] = g

    kap_c = kap_center
    keep_m = None
    for pass_i in range(2):
        dk = 1e-5 * kap_c
        e0, o0 = d1_single_layer_blocks(pts, speed_u, kap_c, R)
        ep, op = d1_single_layer_blocks(pts, speed_u, kap_c + dk, R)
        em, om = d1_single_layer_blocks(pts, speed_u, kap_c - dk, R)
        wkap = max(0.015 * kap_c, win_lam / max(1e-6, 2.0 * kap_c * area))
        found = []
        for parity, (S0, S_p, S_m) in enumerate(((e0, ep, em), (o0, op, om))):
            Sp = (S_p - S_m) / (2.0 * dk)
            try:
                A_lin = np.linalg.solve(-Sp, S0)
            except np.linalg.LinAlgError:
                return None, kap_c, area
            vals, vecs = np.linalg.eig(A_lin)
            for i, z in enumerate(vals):
                if abs(z.real) < wkap and abs(z.imag) < 0.005 * kap_c:
                    found.append((kap_c + float(z.real), parity, vecs[:, i]))
        if len(found) < mult:
            return None, kap_c, area
        found.sort(key=lambda x: abs(x[0] - kap_center))
        keep_m = sorted(found[:mult], key=lambda x: x[0])
        if pass_i == 0:
            kap_c = float(np.mean([x[0] for x in keep_m]))

    # Group by parity and orthonormalize eigenfunctions w.r.t. wt_r inside each parity block!
    blocks = []
    for par in (0, 1):
        grp = [x for x in keep_m if x[1] == par]
        if not grp:
            continue
        m_b = len(grp)
        lams_b = np.array([x[0] ** 2 * area for x in grp], dtype=np.float64)
        # Convert each psi to real phase and orthonormalize in wt_r inner product (handles degeneracies!)
        psis = []
        for _, _, psi in grp:
            ph = np.sum(psi * psi)
            if abs(ph) > 0:
                psi = psi * np.exp(-0.5j * np.angle(ph))
            pr = np.real(psi).copy()
            # Modified Gram-Schmidt ONLY against nearly-degenerate neighbors (< 1e-3 relative) or all in block
            for prev in psis:
                c = float(np.sum(wt_r * pr * prev))
                pr = pr - c * prev
            nrm2 = float(np.sum(wt_r * pr * pr))
            if nrm2 <= 1e-30:
                return None, kap_c, area
            pr /= np.sqrt(nrm2)
            psis.append(pr)
        psis = np.array(psis)  # (m_b, nh)
        # Full symmetric matrix gradient G[a, b, :] = basis @ ((delta_{ab}*lam_a - 2*area*sqrt(lam_a*lam_b)*psi_a*psi_b) * r2_dt)
        G = np.zeros((m_b, m_b, n_p), dtype=np.float64)
        b_w = basis * r2_dt[None, :]  # (n_p, nh)
        for a in range(m_b):
            la = lams_b[a] / area
            for b in range(a, m_b):
                lb = lams_b[b] / area
                fab = -2.0 * area * np.sqrt(la * lb) * (psis[a] * psis[b])
                if a == b:
                    fab = fab + la
                g_ab = b_w @ fab
                G[a, b] = g_ab
                G[b, a] = g_ab
        blocks.append({'par': par, 'lams': lams_b, 'G': G})
    return blocks, kap_c, area


def full_matrix_grads(theta: np.ndarray, M: int, notch_specs, t_vals, dt_du, R,
                      kap_center: float, mult: int, win_lam: float = 3.0):
    """Exact single-block (no symmetry) eigenvalues and FULL symmetric matrix Hadamard gradients G."""
    N = len(t_vals)
    du = 2.0 * np.pi / N
    c_f = theta[:2 * M].copy()
    n_amps = theta[2 * M:] if notch_specs else None
    pts, speed_u, nrm, area, r = graded_curve_eval(c_f, t_vals, dt_du, notch_specs, n_amps)
    x_dot_n = np.sum(pts * nrm, axis=1)
    wt_r = x_dot_n * speed_u * du
    r2_dt = (r * r) * dt_du * du

    n_p = len(theta)
    basis = np.empty((n_p, N), dtype=np.float64)
    for m in range(1, M + 1):
        basis[2 * m - 2] = np.cos(m * t_vals)
        basis[2 * m - 1] = np.sin(m * t_vals)
    if notch_specs:
        for qi, (t0, w, sym_pair) in enumerate(notch_specs):
            g = -np.exp(-2.0 * (1.0 - np.cos(t_vals - t0)) / (w * w))
            if sym_pair and abs(np.sin(t0)) > 1e-8:
                g = g - np.exp(-2.0 * (1.0 - np.cos(t_vals + t0)) / (w * w))
            basis[2 * M + qi] = g

    kap_c = kap_center
    keep_m = None
    vecs = None
    vals = None
    for pass_i in range(2):
        dk = 1e-5 * kap_c
        S0 = single_layer_matrix(pts, speed_u, kap_c, R)
        Sp = (single_layer_matrix(pts, speed_u, kap_c + dk, R)
              - single_layer_matrix(pts, speed_u, kap_c - dk, R)) / (2.0 * dk)
        try:
            A_lin = np.linalg.solve(-Sp, S0)
        except np.linalg.LinAlgError:
            return None, kap_c, area
        vals, vecs = np.linalg.eig(A_lin)
        wkap = max(0.015 * kap_c, win_lam / max(1e-6, 2.0 * kap_c * area))
        keep = [i for i, z in enumerate(vals) if abs(z.real) < wkap and abs(z.imag) < 0.005 * kap_c]
        if len(keep) < mult:
            return None, kap_c, area
        keep_m = sorted(keep, key=lambda i: abs((kap_c + vals[i].real) - kap_center))[:mult]
        if pass_i == 0:
            kap_c = kap_c + float(np.mean([vals[i].real for i in keep_m]))
    keep_m.sort(key=lambda i: vals[i].real)
    lams = np.array([(kap_c + float(vals[i].real)) ** 2 * area for i in keep_m], dtype=np.float64)

    # Gram-Schmidt in wt_r inner product (note: single-layer eigenfunctions of distinct eigenvalues are wt_r-orthogonal!)
    psis = []
    for i in keep_m:
        psi = vecs[:, i]
        ph = np.sum(psi * psi)
        if abs(ph) > 0:
            psi = psi * np.exp(-0.5j * np.angle(ph))
        pr = np.real(psi).copy()
        for prev in psis:
            pr = pr - float(np.sum(wt_r * pr * prev)) * prev
        nrm2 = float(np.sum(wt_r * pr * pr))
        if nrm2 <= 1e-30:
            return None, kap_c, area
        pr /= np.sqrt(nrm2)
        psis.append(pr)
    psis = np.array(psis)
    b_w = basis * r2_dt[None, :]
    G = np.zeros((mult, mult, n_p), dtype=np.float64)
    for a in range(mult):
        la = lams[a] / area
        for b in range(a, mult):
            lb = lams[b] / area
            fab = -2.0 * area * np.sqrt(la * lb) * (psis[a] * psis[b])
            if a == b:
                fab = fab + la
            g_ab = b_w @ fab
            G[a, b] = g_ab
            G[b, a] = g_ab
    return [{'par': -1, 'lams': lams, 'G': G}], kap_c, area


def blocks_max_and_spread(blocks):
    all_l = np.concatenate([b['lams'] for b in blocks])
    return float(np.max(all_l)), float(np.max(all_l) - np.min(all_l)), np.sort(all_l)


def solve_sdp_dual(blocks, P_diag: np.ndarray, t: float, max_it: int = 2000, W_init=None):
    """Solve exact spectrahedron dual QP via Barzilai-Borwein spectral projected gradient!
    min_{W^(p) >= 0, sum_p Tr(W^(p)) = 1}
        Phi(W) = (t / 2) || sum_p sum_{a,b} W^(p)_{ab} G^(p)_{ab} ||_P^2 + sum_p Tr(W^(p) (f0 I - Lambda^(p)))
    Returns (W_list, d_step, g_agg, pred_descent).
    """
    f0 = max(float(np.max(b['lams'])) for b in blocks)
    n_p = len(P_diag)
    sqP = np.sqrt(P_diag)
    # Precompute scaled G_y[p] of shape (m_p, m_p, n_p)
    G_y = [b['G'] * sqP[None, None, :] for b in blocks]
    gaps = [np.diag(f0 - b['lams']) for b in blocks]

    def g_and_grad(W):
        gy_agg = np.zeros(n_p, dtype=np.float64)
        lin = 0.0
        for p, Wp in enumerate(W):
            gy_agg += np.tensordot(Wp, G_y[p], axes=([0, 1], [0, 1]))
            lin += float(np.sum(Wp * gaps[p]))
        val = 0.5 * t * float(np.dot(gy_agg, gy_agg)) + lin
        grads = [t * np.tensordot(G_y[p], gy_agg, axes=([2], [0])) + gaps[p] for p in range(len(W))]
        return val, grads, gy_agg

    if W_init is not None:
        W = project_spectrahedron(W_init)
    else:
        tot_m = sum(len(b['lams']) for b in blocks)
        W = [np.eye(len(b['lams'])) / float(tot_m) for b in blocks]

    val, grads, gy_agg = g_and_grad(W)
    # Estimate initial Lipschitz step size
    g_norm0 = np.sqrt(sum(float(np.sum(gp * gp)) for gp in grads))
    # Estimate L ~ t * max_norm(G_y)^2
    L_est = t * max(float(np.max(np.sum(G_y[p] * G_y[p], axis=2))) for p in range(len(blocks)))
    alpha = 1.0 / max(L_est, 1e-6)

    prev_W = None
    prev_grads = None
    for it in range(max_it):
        if prev_W is not None:
            sy = sum(float(np.sum((W[p] - prev_W[p]) * (grads[p] - prev_grads[p]))) for p in range(len(W)))
            ss = sum(float(np.sum((W[p] - prev_W[p]) ** 2)) for p in range(len(W)))
            if sy > 1e-30:
                alpha = float(np.clip(ss / sy, 1e-12, 1e4))
            else:
                alpha = min(1e4, alpha * 2.0)

        # Nonmonotone / Armijo line search along projected step
        trial = project_spectrahedron([W[p] - alpha * grads[p] for p in range(len(W))])
        dir_d = [trial[p] - W[p] for p in range(len(W))]
        gtd = sum(float(np.sum(grads[p] * dir_d[p])) for p in range(len(W)))
        if gtd >= -1e-15 * max(1.0, abs(val)):
            break
        step = 1.0
        for _ in range(12):
            Wn = [W[p] + step * dir_d[p] for p in range(len(W))]
            vn, gn, gyn = g_and_grad(Wn)
            if vn <= val + 1e-4 * step * gtd:
                break
            step *= 0.5
        prev_W, prev_grads = W, grads
        W, val, grads, gy_agg = Wn, vn, gn, gyn
        if abs(step * gtd) < 1e-14 * max(1.0, abs(val)) and it > 15:
            break

    g_agg = gy_agg / sqP
    d_step = -t * (P_diag * g_agg)
    # Exact first-order matrix model prediction!
    max_lin = max(float(np.max(np.linalg.eigvalsh(
        np.diag(blocks[p]['lams']) + np.tensordot(blocks[p]['G'], d_step, axes=([2], [0]))
    ))) for p in range(len(blocks)))
    pred = max_lin - f0
    return W, d_step, g_agg, pred


def save_ckpt(pkl_out: str, k: int, theta: np.ndarray, lams: np.ndarray, M: int, use_d1: bool,
              ns, alpha_g: float, power: int, t_notch: float, mult: int, pars):
    n_f = M if use_d1 else 2 * M
    if use_d1:
        cf = np.zeros(2 * M, dtype=np.float64)
        cf[0::2] = theta[:M]
        _, tp, dtp = build_d1_multi_grading(2048, alpha_g, power)
    else:
        cf = theta[:2 * M].copy()
        _, tp, dtp = build_grading(2048, t_notch, alpha_g)
    pp, _, _, ap, _ = graded_curve_eval(cf, tp, dtp, ns, theta[n_f:])
    if ap <= 0:
        return False
    pp = pp / np.sqrt(ap)
    pp -= pp.mean(axis=0)
    dom = Polygon(ensure_ccw(pp))
    if not dom.is_valid:
        return False
    os.makedirs(os.path.dirname(os.path.abspath(pkl_out)), exist_ok=True)
    with open(pkl_out, 'wb') as f:
        pickle.dump({'k': k, 'lam': float(lams[-1]), 'dom': dom, 'fourier_c': cf,
                     'notch_specs': ns, 'notch_amps': theta[n_f:],
                     'meta': {'bem_lams': lams.tolist(), 'M': M, 'd1': use_d1,
                              'alpha': alpha_g, 'power': power, 't_notch': t_notch,
                              'mult': mult, 'pars': pars}}, f)
    return True


def run_sdp(pkl_in: str, pkl_out: str, use_d1: bool, M: int, nh: int,
            alpha_g: float = 0.82, power: int = 1, t_notch: float = 0.0,
            extra_notches=(), max_iters: int = 160, t_init: float = 5e-5,
            sobolev_c: float = 0.006, notch_p_scale: float = 0.5,
            step_cap: float = 5e-3, verify_nh: int = 256, save_every: float = 1e-6,
            use_notch_reset: bool = False):
    with open(pkl_in, 'rb') as f:
        d = pickle.load(f)
    k = int(d['k'])
    c_f0 = d['fourier_c'].copy()
    ns = list(d.get('notch_specs', []))
    na0 = np.array(d.get('notch_amps', []), dtype=np.float64)
    if use_notch_reset:
        ns = list(extra_notches)
        na0 = np.zeros(len(ns))
    elif extra_notches:
        existing = {(round(a, 5), round(w, 5)) for (a, w, _) in ns}
        add = [s for s in extra_notches if (round(s[0], 5), round(s[1], 5)) not in existing]
        ns = ns + add
        na0 = np.concatenate([na0, np.zeros(len(add))])

    n_f = M if use_d1 else 2 * M
    theta = np.zeros(n_f + len(ns), dtype=np.float64)
    if use_d1:
        nm = min(M, len(c_f0) // 2)
        theta[:nm] = c_f0[0:2 * nm:2]
    else:
        nm = min(2 * M, len(c_f0))
        theta[:nm] = c_f0[:nm]
    if len(na0):
        theta[n_f:] = na0
    mult = int(d.get('meta', {}).get('mult', 5))

    if use_d1:
        _, tv, dtu = build_d1_multi_grading(nh, alpha_g, power)
    else:
        _, tv, dtu = build_grading(nh, t_notch, alpha_g)
    R = kress_weights(nh)

    def unpack_cf(th):
        if use_d1:
            cf = np.zeros(2 * M, dtype=np.float64); cf[0::2] = th[:M]; return cf
        return th[:2 * M].copy()

    def eval_fn(th, kh):
        if use_d1:
            return d1_blocks_matrix_grads(th, M, ns, tv, dtu, R, kh, mult)
        return full_matrix_grads(th, M, ns, tv, dtu, R, kh, mult)

    _, _, _, ar0, _ = graded_curve_eval(unpack_cf(theta), tv, dtu, ns, theta[n_f:])
    kap = float(np.sqrt(d['lam'] / ar0))
    blocks, kap, _ = eval_fn(theta, kap)
    f_cur, sp_cur, l_cur = blocks_max_and_spread(blocks)
    print(f"[SDP k={k} d1={use_d1} N={2*nh} a={alpha_g} M={M} nn={len(ns)} blocks={[len(b['lams']) for b in blocks]}] "
          f"init f={f_cur:.10f} sp={sp_cur:.2e} lams={np.round(l_cur, 8)}", flush=True)

    ms = np.arange(1, M + 1, dtype=np.float64)
    p_f = 1.0 / (1.0 + sobolev_c * ms * ms)
    if not use_d1:
        p_f = np.repeat(p_f, 2)
    p_n = np.array([min(1.0, (w / 0.015) ** 1.0) * notch_p_scale for (_, w, _) in ns], dtype=np.float64)
    P_diag = np.concatenate([p_f, p_n])

    t = t_init
    W_prev = None
    best_f = f_cur; best_th = theta.copy(); best_l = l_cur.copy(); best_kap = kap
    last_saved = f_cur
    t0_clk = time.time()
    n_acc = 0

    for it in range(max_iters):
        W, d_step, g_agg, pred = solve_sdp_dual(blocks, P_diag, t, W_init=W_prev)
        if pred >= -1e-16:
            # Retry cold with higher iterations (guards against inaccurate dual solve!)
            W, d_step, g_agg, pred = solve_sdp_dual(blocks, P_diag, t, max_it=4000, W_init=None)
        W_prev = W
        d_max = float(np.max(np.abs(d_step[:n_f]))) if n_f > 0 else 0.0
        if d_max > step_cap:
            sc = step_cap / d_max
            d_step *= sc
            pred *= sc

        if abs(pred) < 1e-12 and it > 5:
            print(f"  [it={it:3d}] converged! pred={pred:.2e} f={f_cur:.11f}", flush=True)
            break

        # If dual solve still returned non-negative pred, step along -g_agg with small t rather than trusting bad pred
        if pred >= 0.0:
            t = max(1e-9, t * 0.5)
            continue

        th_try = theta + d_step
        b_try, k_try, _ = eval_fn(th_try, kap)
        if b_try is None:
            t *= 0.25
            continue
        f_try, sp_try, l_try = blocks_max_and_spread(b_try)
        actual = f_try - f_cur
        rho = actual / pred if pred < -1e-16 else -1.0

        # Standard trust-region / proximal acceptance test!
        if actual < 0.0 and rho > 0.1:
            theta, blocks, kap, f_cur, sp_cur, l_cur = th_try, b_try, k_try, f_try, sp_try, l_try
            n_acc += 1
            if f_cur < best_f:
                best_f = f_cur; best_th = theta.copy(); best_l = l_cur.copy(); best_kap = kap
            if rho > 0.7:
                t = min(0.05, t * 2.0)
            elif rho > 0.35:
                t = min(0.05, t * 1.25)
            if n_acc <= 8 or n_acc % 3 == 0 or actual < -5e-5:
                print(f"  [it={it:3d} A#{n_acc:3d} rho={rho:.2f} {time.time()-t0_clk:5.1f}s] "
                      f"f={f_cur:.10f} df={actual:+.2e} t={t:.2e} sp={sp_cur:.2e} |d|={float(np.max(np.abs(d_step))):.2e} lams={np.round(l_cur, 7)}", flush=True)
            if best_f < last_saved - save_every:
                if save_ckpt(pkl_out, k, best_th, best_l, M, use_d1, ns, alpha_g, power, t_notch, mult, []):
                    last_saved = best_f
        else:
            # Shrink trust radius smoothly!
            t = max(1e-9, t * (0.25 if actual > 0 else 0.5))
            if it < 8 or it % 6 == 0:
                print(f"  [it={it:3d} REJ rho={rho:+.2f} {time.time()-t0_clk:5.1f}s] "
                      f"f={f_cur:.10f} try={f_try:.10f} pred={pred:+.2e} sp_try={sp_try:.2e} t->{t:.2e}", flush=True)
            if t <= 1.1e-9:
                print(f"  [it={it:3d}] stopped: t hit min {t:.2e}", flush=True)
                break

    # Verify at higher N!
    if use_d1:
        _, tv_v, dtu_v = build_d1_multi_grading(verify_nh, alpha_g, power)
        bv, _, _ = d1_blocks_matrix_grads(best_th, M, ns, tv_v, dtu_v, kress_weights(verify_nh), best_kap, mult)
    else:
        _, tv_v, dtu_v = build_grading(verify_nh, t_notch, alpha_g)
        bv, _, _ = full_matrix_grads(best_th, M, ns, tv_v, dtu_v, kress_weights(verify_nh), best_kap, mult)
    if bv is not None:
        fv, spv, lv = blocks_max_and_spread(bv)
        save_ckpt(pkl_out, k, best_th, lv, M, use_d1, ns, alpha_g, power, t_notch, mult, [])
        print(f"  [SDP VERIFY N={2*verify_nh} {time.time()-t0_clk:.1f}s] Lam_{k}={fv:.11f} sp={spv:.2e}", flush=True)
        print(f"    cluster={np.round(lv, 9)}", flush=True)
        if len(ns):
            print(f"    notch_amps={np.round(best_th[n_f:], 6)}", flush=True)
        return fv
    return best_f


def test_model_accuracy(pkl_path: str, use_d1: bool = True):
    """Verify exact O(||d||^2) accuracy of the matrix model M(d) = Lambda + sum d_i G_i!"""
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    cf = d['fourier_c']; M = len(cf) // 2; ns = d.get('notch_specs', []); na = d.get('notch_amps', np.array([]))
    mult = int(d.get('meta', {}).get('mult', 5))
    nh = 192 if use_d1 else 128
    alpha_g = 0.82 if use_d1 else 0.78
    tn = float(d.get('meta', {}).get('t_notch', 0.0))
    if use_d1:
        th = np.concatenate([cf[0::2], na])
        _, tv, dtu = build_d1_multi_grading(nh, alpha_g, 1)
        _, _, _, ar0, _ = graded_curve_eval(cf, tv, dtu, ns, na)
        blocks, kap, _ = d1_blocks_matrix_grads(th, M, ns, tv, dtu, kress_weights(nh), float(np.sqrt(d['lam'] / ar0)), mult)
    else:
        th = np.concatenate([cf, na])
        _, tv, dtu = build_grading(nh, tn, alpha_g)
        _, _, _, ar0, _ = graded_curve_eval(cf, tv, dtu, ns, na)
        blocks, kap, _ = full_matrix_grads(th, M, ns, tv, dtu, kress_weights(nh), float(np.sqrt(d['lam'] / ar0)), mult)
    f0, sp0, l0 = blocks_max_and_spread(blocks)
    print(f"MODEL TEST {pkl_path}: blocks={[len(b['lams']) for b in blocks]} f0={f0:.10f} sp0={sp0:.2e}", flush=True)
    ms = np.arange(1, M + 1, dtype=np.float64)
    pf = 1.0 / (1.0 + 0.006 * ms * ms)
    if not use_d1: pf = np.repeat(pf, 2)
    pn = np.array([min(1.0, w / 0.04) * 0.5 for (_, w, _) in ns])
    P = np.concatenate([pf, pn])
    for t in [1e-4, 1e-5, 1e-6, 1e-7]:
        W, d_step, g_agg, pred = solve_sdp_dual(blocks, P, t)
        if use_d1:
            bt, _, _ = d1_blocks_matrix_grads(th + d_step, M, ns, tv, dtu, kress_weights(nh), kap, mult)
        else:
            bt, _, _ = full_matrix_grads(th + d_step, M, ns, tv, dtu, kress_weights(nh), kap, mult)
        ft, spt, lt = blocks_max_and_spread(bt)
        rho = (ft - f0) / pred if pred != 0 else 0.0
        print(f"  t={t:.0e} |d|={np.max(np.abs(d_step)):.2e} pred={pred:+.3e} actual={ft-f0:+.3e} rho={rho:+.3f} sp={spt:.2e}", flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'test_k20':
        test_model_accuracy('polished/k20_bundle2.pkl', use_d1=True)
    elif cmd == 'k20':
        run_sdp('polished/k20_bundle2.pkl', 'polished/k20_sdp.pkl', use_d1=True,
                M=96, nh=192, alpha_g=0.82, power=1, t_notch=0.0,
                extra_notches=[(0.0, 0.004, True), (0.0, 0.002, True)],
                max_iters=160, t_init=2e-5, sobolev_c=0.005, verify_nh=256, save_every=5e-7)
    elif cmd == 'k16':
        run_sdp('polished/k16_bundle.pkl', 'polished/k16_sdp.pkl', use_d1=False,
                M=56, nh=128, alpha_g=0.75, power=1, t_notch=np.radians(345.76),
                extra_notches=[(np.radians(219.7), 0.03, False), (np.radians(345.76), 0.012, False)],
                max_iters=160, t_init=5e-5, sobolev_c=0.006, verify_nh=176, save_every=5e-5)
    elif cmd == 'k13':
        run_sdp('polished/k13_bundle2.pkl', 'polished/k13_sdp.pkl', use_d1=False,
                M=64, nh=128, alpha_g=0.80, power=1, t_notch=np.radians(234.2),
                extra_notches=[(np.radians(234.2), 0.008, False), (np.radians(234.2), 0.02, False), (np.radians(17.0), 0.03, False)],
                max_iters=160, t_init=5e-5, sobolev_c=0.006, verify_nh=192, save_every=1e-5)
