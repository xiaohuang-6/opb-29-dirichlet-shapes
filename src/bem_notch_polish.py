"""Notch-resolved graded-Kress spectral BEM polisher!

Uses the exact C^inf periodic angle grading t(u) = u - alpha * sin(u - t0) (0 <= alpha < 1)
to cluster collocation points up to 8x-10x denser around sharp inward notches (kappa = -50..-500),
while keeping Kress's exponential spectral convergence intact!

Also parameterizes the boundary with:
  - Fourier modes cos(m t), sin(m t) up to M
  - Optional localized notch basis functions -exp(-2*(1 - cos(t - t_i)) / w^2)
  - Exact Rellich-Hadamard gradients + Sobolev-preconditioned epigraph SLSQP with best-iterate tracking!
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Polygon

from bem_polish import kress_weights, single_layer_matrix, EULER_GAMMA
from mesh_p2 import ensure_ccw, mesh_domain
from fem_p2 import solve_p2_eigs


def graded_curve_eval(c_f: np.ndarray, t_vals: np.ndarray, dt_du: np.ndarray,
                      notch_specs=None, notch_amps=None):
    """Evaluate polar curve r(t) = exp(sum_m (a_m cos mt + b_m sin mt) + sum_q amp_q * notch_q(t))
    at arbitrary graded angles t_vals with Jacobian dt_du.
    Returns (pts, speed_u, nrm, area, r, ds_dlogr_basis_eval).
    """
    M = len(c_f) // 2
    N = len(t_vals)
    s = np.zeros(N, dtype=np.float64)
    ds_dt = np.zeros(N, dtype=np.float64)
    for m in range(1, M + 1):
        am, bm = c_f[2 * m - 2], c_f[2 * m - 1]
        if am == 0.0 and bm == 0.0:
            continue
        cm = np.cos(m * t_vals)
        sm = np.sin(m * t_vals)
        s += am * cm + bm * sm
        ds_dt += m * (-am * sm + bm * cm)
    if notch_specs is not None and notch_amps is not None:
        for (t0, w, sym_pair), amp in zip(notch_specs, notch_amps):
            if amp == 0.0:
                continue
            def add_g(ang, a_):
                nonlocal s, ds_dt
                c1 = 1.0 - np.cos(t_vals - ang)
                g = -np.exp(-2.0 * c1 / (w * w))
                dg = g * (-2.0 * np.sin(t_vals - ang) / (w * w))
                s += a_ * g
                ds_dt += a_ * dg
            add_g(t0, amp)
            if sym_pair and abs(np.sin(t0)) > 1e-8:
                add_g(-t0, amp)
    r = np.exp(s)
    dr_dt = r * ds_dt
    ct, st = np.cos(t_vals), np.sin(t_vals)
    x = r * ct
    y = r * st
    dx_dt = dr_dt * ct - r * st
    dy_dt = dr_dt * st + r * ct
    speed_t = np.hypot(dx_dt, dy_dt)
    speed_u = speed_t * dt_du
    nrm = np.column_stack([dy_dt / speed_t, -dx_dt / speed_t])
    du = 2.0 * np.pi / N
    area = 0.5 * du * float(np.sum((x * dy_dt - y * dx_dt) * dt_du))
    pts = np.column_stack([x, y])
    return pts, speed_u, nrm, area, r


def build_grading(n_half: int, t0: float, alpha: float):
    N = 2 * n_half
    u = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    t_vals = u - alpha * np.sin(u - t0)
    dt_du = 1.0 - alpha * np.cos(u - t0)
    return u, t_vals, dt_du


def notch_bem_modes_and_grads(theta: np.ndarray, M: int, sym_d1: bool, notch_specs,
                              t_vals: np.ndarray, dt_du: np.ndarray, R: np.ndarray,
                              kap_center: float, mult: int, win_lam: float = 3.0):
    n_f = M if sym_d1 else 2 * M
    c_f = np.zeros(2 * M, dtype=np.float64)
    if sym_d1:
        c_f[0::2] = theta[:n_f]
    else:
        c_f = theta[:n_f].copy()
    n_amps = theta[n_f:] if notch_specs else None

    pts, speed_u, nrm, area, r = graded_curve_eval(c_f, t_vals, dt_du, notch_specs, n_amps)
    N = len(t_vals)
    du = 2.0 * np.pi / N

    kap_c = kap_center
    for pass_i in range(2):
        dk = 1e-5 * kap_c
        S0 = single_layer_matrix(pts, speed_u, kap_c, R)
        Sp = (single_layer_matrix(pts, speed_u, kap_c + dk, R)
              - single_layer_matrix(pts, speed_u, kap_c - dk, R)) / (2.0 * dk)
        try:
            A_lin = np.linalg.solve(-Sp, S0)
        except np.linalg.LinAlgError:
            return None, None, kap_c, area
        vals, vecs = np.linalg.eig(A_lin)
        wkap = max(0.015 * kap_c, win_lam / max(1e-6, 2.0 * kap_c * area))
        keep = [i for i, z in enumerate(vals) if abs(z.real) < wkap and abs(z.imag) < 0.005 * kap_c]
        if len(keep) < mult:
            return None, None, kap_c, area
        keep_m = sorted(keep, key=lambda i: abs((kap_c + vals[i].real) - kap_center))[:mult]
        if pass_i == 0:
            kap_c = kap_c + float(np.mean([vals[i].real for i in keep_m]))
    keep_m.sort(key=lambda i: vals[i].real)
    lams = np.array([(kap_c + float(vals[i].real)) ** 2 * area for i in keep_m])

    # Build basis of d(log r)/d(theta_p) evaluated at t_vals
    n_p = len(theta)
    basis = np.empty((n_p, N), dtype=np.float64)
    if sym_d1:
        for m in range(1, M + 1):
            basis[m - 1] = np.cos(m * t_vals)
    else:
        for m in range(1, M + 1):
            basis[2 * m - 2] = np.cos(m * t_vals)
            basis[2 * m - 1] = np.sin(m * t_vals)
    if notch_specs:
        for qi, (t0, w, sym_pair) in enumerate(notch_specs):
            g = -np.exp(-2.0 * (1.0 - np.cos(t_vals - t0)) / (w * w))
            if sym_pair and abs(np.sin(t0)) > 1e-8:
                g = g - np.exp(-2.0 * (1.0 - np.cos(t_vals + t0)) / (w * w))
            basis[n_f + qi] = g

    x_dot_n = np.sum(pts * nrm, axis=1)
    # V_n ds = (dr/dp) * r * dt = r^2 * basis_p * dt_du * du
    r2_dt = (r * r) * dt_du * du
    wt_r = x_dot_n * speed_u * du

    grads = np.zeros((mult, n_p), dtype=np.float64)
    for a in range(mult):
        psi = vecs[:, keep_m[a]]
        ph = np.sum(psi * psi)
        if abs(ph) > 0:
            psi = psi * np.exp(-0.5j * np.angle(ph))
        psi_r = np.real(psi)
        denom = float(np.sum(wt_r * psi_r * psi_r))
        lam_a = lams[a] / area
        rho_g = lam_a * (1.0 - (2.0 * area * psi_r * psi_r) / max(denom, 1e-30))
        grads[a] = basis @ (rho_g * r2_dt)
    return lams, grads, kap_c, area


def polish_notch(pkl_in: str, pkl_out: str, M: int = 44, sym_d1: bool = True,
                 alpha: float = 0.78, n_half: int = 112, t_notch: float = 0.0,
                 extra_notch_angles=(), maxiter: int = 60, rounds: int = 4,
                 lim: float = 0.012, verbose: bool = True):
    with open(pkl_in, 'rb') as f:
        rec = pickle.load(f)
    k = int(rec['k'])
    c0 = rec['fourier_c'].copy()
    mult = int(rec.get('meta', {}).get('mult', 5))
    lam_init = float(rec['lam'])

    # Build localized notch basis at primary notch t_notch and any extra concave peaks
    notch_specs = []
    for w in (0.015, 0.03, 0.06, 0.12):
        notch_specs.append((t_notch, w, sym_d1))
    for ang in extra_notch_angles:
        for w in (0.03, 0.07):
            notch_specs.append((ang, w, sym_d1))

    n_f = M if sym_d1 else 2 * M
    theta = np.zeros(n_f + len(notch_specs), dtype=np.float64)
    if sym_d1:
        nm = min(M, len(c0) // 2)
        theta[:nm] = c0[0:2 * nm:2]
    else:
        nm = min(2 * M, len(c0))
        theta[:nm] = c0[:nm]

    _, t_vals, dt_du = build_grading(n_half, t_notch, alpha)
    R = kress_weights(n_half)
    _, _, _, area0, _ = graded_curve_eval(
        (np.zeros(2 * M) if False else (lambda: np.hstack([theta[:n_f, None], np.zeros((n_f, 1))]).ravel() if sym_d1 else theta[:n_f])()),
        t_vals, dt_du, notch_specs, theta[n_f:]
    )
    kap = float(np.sqrt(lam_init / area0))
    l0, _, kap, _ = notch_bem_modes_and_grads(theta, M, sym_d1, notch_specs, t_vals, dt_du, R, kap, mult)
    if verbose:
        print(f"[NOTCH-BEM] {pkl_in}: k={k} d1={sym_d1} M={M} n_notch={len(notch_specs)} N={2*n_half} alpha={alpha} t0={np.degrees(t_notch):.1f}d", flush=True)
        print(f"  init lams={np.round(l0, 8)}", flush=True)

    # Check grading accuracy against higher N=320!
    _, t_hi, dt_hi = build_grading(160, t_notch, alpha)
    R_hi = kress_weights(160)
    l_hi0, _, _, _ = notch_bem_modes_and_grads(theta, M, sym_d1, notch_specs, t_hi, dt_hi, R_hi, kap, mult)
    if verbose:
        print(f"  init N=320 check={np.round(l_hi0, 8)} diff={abs(l0[-1]-l_hi0[-1]):.2e}", flush=True)

    # Scaling weights (mild Sobolev for Fourier, unit/small for notch modes!)
    ms = np.arange(1, M + 1, dtype=np.float64)
    ws_f = (1.0 + 0.04 * ms * ms) if sym_d1 else np.repeat(1.0 + 0.04 * ms * ms, 2)
    ws_n = np.array([1.0 / max(0.02, w) * 0.25 for (_, w, _) in notch_specs], dtype=np.float64)
    ws = np.concatenate([ws_f, ws_n])
    n_p = len(theta)

    best_th = theta.copy()
    best_l = float(l0[-1])
    best_kap = kap

    for rd in range(rounds):
        t0_clk = time.time()
        l_cur, _, kap, _ = notch_bem_modes_and_grads(theta, M, sym_d1, notch_specs, t_vals, dt_du, R, kap, mult)
        if l_cur is None:
            break
        # Track best iterate inside SLSQP!
        state = {'x': None, 'l': None, 'g': None, 'kap': kap, 'best_th': theta.copy(), 'best_l': float(l_cur[-1]), 'best_kap': kap}

        def ev(xa):
            if state['x'] is not None and np.allclose(xa, state['x'], rtol=0, atol=1e-15):
                return
            tv = xa / ws
            l, g, kc, _ = notch_bem_modes_and_grads(tv, M, sym_d1, notch_specs, t_vals, dt_du, R, state['kap'], mult)
            state['x'] = xa.copy()
            state['l'] = l
            state['g'] = (g / ws[None, :]) if g is not None else None
            if l is not None:
                state['kap'] = kc
                if float(l[-1]) < state['best_l']:
                    # Validate non-self-intersection quickly on 512 graded pts
                    state['best_l'] = float(l[-1])
                    state['best_th'] = tv.copy()
                    state['best_kap'] = kc

        x0 = np.concatenate([theta * ws, [float(l_cur[-1])]])
        cons = []
        for i in range(mult):
            def mk(ii):
                return {
                    'type': 'ineq',
                    'fun': lambda x: (ev(x[:-1]), -1e6 if state['l'] is None else x[-1] - float(state['l'][ii]))[1],
                    'jac': lambda x: (ev(x[:-1]), np.concatenate([np.zeros(n_p) if state['g'] is None else -state['g'][ii], [1.0]]))[1],
                }
            cons.append(mk(i))
        lims = np.concatenate([np.full(n_f, lim), np.full(len(notch_specs), 0.08)])
        bnds = [(float((theta[j] - lims[j]) * ws[j]), float((theta[j] + lims[j]) * ws[j])) for j in range(n_p)]
        bnds.append((float(l_cur[-1]) - 1.0, float(l_cur[-1]) + 1.0))
        res = minimize(lambda x: x[-1], x0, jac=lambda x: np.concatenate([np.zeros(n_p), [1.0]]),
                       method='SLSQP', constraints=cons, bounds=bnds,
                       options={'maxiter': maxiter, 'ftol': 1e-12, 'disp': False})

        # Take best iterate seen (check validity on fine polygon)
        cand_th = state['best_th']
        c_f = np.zeros(2 * M)
        if sym_d1:
            c_f[0::2] = cand_th[:n_f]
        else:
            c_f = cand_th[:n_f].copy()
        _, t_val_chk, dt_val_chk = build_grading(512, t_notch, alpha)
        pts_chk, _, _, area_chk, _ = graded_curve_eval(c_f, t_val_chk, dt_val_chk, notch_specs, cand_th[n_f:])
        if Polygon(ensure_ccw(pts_chk)).is_valid and state['best_l'] < best_l - 1e-10:
            gain = best_l - state['best_l']
            theta = cand_th.copy()
            kap = state['best_kap']
            best_l = state['best_l']
            best_th = cand_th.copy()
            best_kap = kap
            l_show, _, _, _ = notch_bem_modes_and_grads(theta, M, sym_d1, notch_specs, t_vals, dt_du, R, kap, mult)
            if verbose:
                print(f"  rd={rd} nit={res.nit:2d} ({time.time()-t0_clk:4.1f}s ok={res.success}) "
                      f"Lam={l_show[-1]:.11f} gain={gain:.2e} lams={np.round(l_show, 8)}", flush=True)
            if gain < 1e-9:
                break
        else:
            if verbose:
                print(f"  rd={rd} no valid gain (nit={res.nit}, {time.time()-t0_clk:4.1f}s, best_l={state['best_l']:.8f})")
            break

    # Verify at N=320 AND build ultra-high-res graded polygon (4096 pts) for P2 meshing!
    c_f = np.zeros(2 * M)
    if sym_d1:
        c_f[0::2] = best_th[:n_f]
    else:
        c_f = best_th[:n_f].copy()
    l_fin, _, _, _ = notch_bem_modes_and_grads(best_th, M, sym_d1, notch_specs, t_hi, dt_hi, R_hi, best_kap, mult)
    _, t_poly, dt_poly = build_grading(2048, t_notch, alpha)
    pts_poly, _, _, area_poly, _ = graded_curve_eval(c_f, t_poly, dt_poly, notch_specs, best_th[n_f:])
    sc = 1.0 / np.sqrt(area_poly)
    pts_poly = pts_poly * sc
    pts_poly -= pts_poly.mean(axis=0)
    dom_out = Polygon(ensure_ccw(pts_poly))
    # Curvature check
    nxt, prv = np.roll(pts_poly, -1, 0), np.roll(pts_poly, 1, 0)
    v1, v2 = pts_poly - prv, nxt - pts_poly
    cr = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dt_ = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    kap_geom = np.arctan2(cr, dt_) / (0.5 * (np.linalg.norm(v1, axis=1) + np.linalg.norm(v2, axis=1)))
    print(f"  [VERIFY N=320] Lam_{k}={l_fin[-1]:.12f} cluster={np.round(l_fin, 9)}", flush=True)
    print(f"  notch amps={np.round(best_th[n_f:], 5)}, kap_min={kap_geom.min():.2f} kap_max={kap_geom.max():.2f}", flush=True)
    # Full P2 FEM sanity check
    Vf, Tf, _, infof = mesh_domain(dom_out, h=0.024, smooth_iters=8, curv_adapt=1.5)
    Lf, _, _ = solve_p2_eigs(Vf, Tf, k, n_extra=2)
    print(f"  [FEM CHECK nT={infof['nT']}] Lam_{k}={Lf[k-1]:.6f} tail={np.round(Lf[max(0,k-6):k], 5)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(pkl_out)), exist_ok=True)
    with open(pkl_out, 'wb') as f:
        pickle.dump({'k': k, 'lam': float(l_fin[-1]), 'dom': dom_out, 'fourier_c': c_f,
                     'notch_specs': notch_specs, 'notch_amps': best_th[n_f:],
                     'meta': {'bem_lams': l_fin.tolist(), 'M': M, 'd1': sym_d1, 'alpha': alpha, 't_notch': t_notch, 'mult': mult}}, f)
    return float(l_fin[-1])


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'k20':
        polish_notch('polished/k20_d3.pkl', 'polished/k20_notch.pkl',
                     M=48, sym_d1=True, alpha=0.80, n_half=112, t_notch=0.0,
                     extra_notch_angles=(np.radians(38.67), np.pi), maxiter=55, rounds=4)
    elif mode == 'k09':
        polish_notch('polished/k09_d1_clean.pkl', 'polished/k09_notch.pkl',
                     M=44, sym_d1=True, alpha=0.80, n_half=96, t_notch=0.0, maxiter=55, rounds=4)
    elif mode == 'k13':
        polish_notch('polished/k13_best.pkl', 'polished/k13_notch.pkl',
                     M=48, sym_d1=False, alpha=0.78, n_half=112, t_notch=np.radians(231.0), maxiter=55, rounds=4)
    elif mode == 'k16':
        polish_notch('polished/k16_d3.pkl', 'polished/k16_notch.pkl',
                     M=48, sym_d1=False, alpha=0.75, n_half=112, t_notch=np.radians(345.6), maxiter=55, rounds=4)
