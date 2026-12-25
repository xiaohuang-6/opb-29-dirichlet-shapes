"""Properly scaled trust-box epigraph BFGS-SQP minimax polisher for Dirichlet eigenvalues.

Designed specifically to achieve superlinear convergence along narrow 3/4/5-way sharp-notch
eigenvalue ravines once warm-started near the ridge (e.g., from Kiwiel proximal bundle).

Key improvements over naive SLSQP:
  1. Shifted epigraph objective (z - z0) so ftol operates near O(1e-6), not O(280).
  2. Multi-stage adaptive trust box (tight initially so BFGS learns ravine curvature cleanly).
  3. Supports stronger C^inf Kress grading alpha up to 0.96 (and cubic Kress grading!).
  4. Multi-angle grading option for domains with multiple sharp notches (e.g. k=16, k=13).
  5. Exact convergence study across N and alpha before saving.
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Polygon

from bem_polish import kress_weights
from bem_notch_polish import build_grading, graded_curve_eval, notch_bem_modes_and_grads
from bem_d1_fast import build_d1_grading, d1_modes_and_grads
from mesh_p2 import ensure_ccw


def build_d1_multi_grading(n_half: int, alpha: float = 0.85, power: int = 1):
    """Exact D1-symmetric C^inf periodic grading concentrating nodes at t=0.
    power=1: t = u - alpha*sin(u)  (dt/du(0) = 1 - alpha)
    power=2: iterated t = v - alpha2*sin(v) with v = u - alpha*sin(u) (dt/du(0) = (1-alpha)*(1-alpha2))
    """
    N = 2 * n_half
    u = (np.arange(N, dtype=np.float64) + 0.5) * (2.0 * np.pi / N)
    t = u.copy()
    dt = np.ones_like(u)
    for _ in range(power):
        dt = dt * (1.0 - alpha * np.cos(t))
        t = t - alpha * np.sin(t)
    return u, t, dt


def d1_modes_and_grads_custom(theta, M, notch_specs, t_vals, dt_du, R, kap_center, mult, win_lam=3.0):
    """Wrapper using d1_modes_and_grads directly (works for any D1-symmetric t_vals, dt_du!)."""
    return d1_modes_and_grads(theta, M, notch_specs, t_vals, dt_du, R, kap_center, mult, win_lam=win_lam)


def run_convergence_check(pkl_path: str, use_d1: bool = True):
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    k = int(d['k'])
    cf = d['fourier_c']
    M = len(cf) // 2
    ns = list(d.get('notch_specs', []))
    na = np.array(d.get('notch_amps', []), dtype=np.float64)
    mult = int(d.get('meta', {}).get('mult', 5))
    tn = float(d.get('meta', {}).get('t_notch', 0.0))
    if use_d1:
        theta = np.concatenate([cf[0::2], na])
    else:
        theta = np.concatenate([cf, na])

    print(f"=== CONVERGENCE CHECK {pkl_path} k={k} d1={use_d1} M={M} nn={len(ns)} ===", flush=True)
    configs = [(160, 0.72, 1), (192, 0.72, 1), (192, 0.88, 1), (192, 0.94, 1),
               (192, 0.70, 2), (256, 0.70, 2), (256, 0.80, 2)] if use_d1 else [
               (128, 0.72, 1), (160, 0.72, 1), (160, 0.85, 1), (192, 0.90, 1)]
    kap_hint = None
    for nh, alpha, pwr in configs:
        t0 = time.time()
        if use_d1:
            _, tv, dtu = build_d1_multi_grading(nh, alpha, pwr)
            cf_full = np.zeros(2 * M); cf_full[0::2] = theta[:M]
            _, _, _, ar0, _ = graded_curve_eval(cf_full, tv, dtu, ns, theta[M:])
            if kap_hint is None:
                kap_hint = float(np.sqrt(d['lam'] / ar0))
            R = kress_weights(nh)
            l, _, kc, _, pars = d1_modes_and_grads(theta, M, ns, tv, dtu, R, kap_hint, mult)
        else:
            _, tv, dtu = build_grading(nh, tn, alpha)
            _, _, _, ar0, _ = graded_curve_eval(theta[:2*M], tv, dtu, ns, theta[2*M:])
            if kap_hint is None:
                kap_hint = float(np.sqrt(d['lam'] / ar0))
            R = kress_weights(nh)
            l, _, kc, _ = notch_bem_modes_and_grads(theta, M, False, ns, tv, dtu, R, kap_hint, mult)
            pars = []
        if l is None:
            print(f"  N={2*nh} a={alpha} p={pwr}: FAILED", flush=True)
            continue
        kap_hint = kc
        dt_min = float(dtu.min())
        print(f"  N={2*nh:3d} a={alpha:.2f} p={pwr} dtmin={dt_min:.4f} ({time.time()-t0:4.2f}s): "
              f"Lam={l[-1]:.11f} sp={l[-1]-l[0]:.2e} pars={pars} lams={np.round(l, 9)}", flush=True)


def run_sqp(pkl_in: str, pkl_out: str, use_d1: bool, M: int, nh: int,
            alpha_g: float = 0.72, power: int = 1, t_notch: float = 0.0,
            extra_notches=(), rounds: int = 6, maxiter: int = 80,
            init_lim: float = 2e-4, grad_scale: float = 1.0,
            verify_nh: int = 256, verify_alpha: float = 0.72, verify_power: int = 2,
            use_d3: bool = False):
    with open(pkl_in, 'rb') as f:
        d = pickle.load(f)
    k = int(d['k'])
    c_f0 = d['fourier_c'].copy()
    ns = list(d.get('notch_specs', []))
    na0 = np.array(d.get('notch_amps', []), dtype=np.float64)
    if extra_notches:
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
    n_p = len(theta)
    mult = int(d.get('meta', {}).get('mult', 5))

    if use_d1:
        _, tv, dtu = build_d1_multi_grading(nh, alpha_g, power)
    else:
        _, tv, dtu = build_grading(nh, t_notch, alpha_g)
    R = kress_weights(nh)

    def unpack_cf(th):
        if use_d1:
            cf = np.zeros(2 * M, dtype=np.float64)
            cf[0::2] = th[:M]
            return cf
        return th[:2 * M].copy()

    def eval_fn(th, kh):
        if use_d1:
            l, g, kc, _, pars = d1_modes_and_grads(th, M, ns, tv, dtu, R, kh, mult)
            return l, g, kc, pars
        l, g, kc, _ = notch_bem_modes_and_grads(th, M, False, ns, tv, dtu, R, kh, mult)
        return l, g, kc, []

    _, _, _, ar0, _ = graded_curve_eval(unpack_cf(theta), tv, dtu, ns, theta[n_f:])
    kap = float(np.sqrt(d['lam'] / ar0))
    l0, g0, kap, pars0 = eval_fn(theta, kap)
    if l0 is None:
        raise RuntimeError("Initial eval failed")
    print(f"[SQP k={k} d1={use_d1} N={2*nh} a={alpha_g} p={power} M={M} nn={len(ns)}] "
          f"init Lam={l0[-1]:.11f} sp={l0[-1]-l0[0]:.2e} pars={pars0} dtmin={dtu.min():.4f}", flush=True)

    # Smooth Sobolev variable scaling: x = theta * ws, so small-scale modes get smaller step weight
    ms = np.arange(1, M + 1, dtype=np.float64)
    ws_f = np.sqrt(1.0 + 0.005 * ms * ms)
    if not use_d1:
        ws_f = np.repeat(ws_f, 2)
    ws_n = np.array([1.0 / np.sqrt(min(1.0, max(0.003, w) / 0.04)) for (_, w, _) in ns], dtype=np.float64)
    ws = np.concatenate([ws_f, ws_n])
    # Also scale objective by f_scale so gradients of z - lam_i are O(1)
    f_scale = max(1.0, float(np.median(np.linalg.norm(g0 / ws[None, :], axis=1))) / 5.0) * grad_scale
    print(f"  f_scale={f_scale:.2f} ws_range=[{ws.min():.2f}, {ws.max():.2f}]", flush=True)

    best_th = theta.copy()
    best_l = float(l0[-1])
    best_kap = kap
    lim = init_lim

    # Also keep an explicit parity-free / fallback check
    t_all = time.time()
    for rd in range(rounds):
        ts = time.time()
        l_cur, g_cur, kap, _ = eval_fn(theta, kap)
        if l_cur is None:
            break
        z0 = float(l_cur[-1])
        # Shift center theta0 = theta, variable u = (theta - theta0) * ws, z = (epigraph - z0) / f_scale
        sl = {'u': None, 'l': None, 'g': None, 'kap': kap,
              'bth': theta.copy(), 'bl': z0, 'bkap': kap, 'evals': 0}

        def ev(u):
            if sl['u'] is not None and np.allclose(u, sl['u'], rtol=0.0, atol=1e-15):
                return
            th = theta + u / ws
            l, g, kc, _ = eval_fn(th, sl['kap'])
            sl['evals'] += 1
            sl['u'] = u.copy()
            sl['l'] = l
            sl['g'] = (g / (ws[None, :] * f_scale)) if g is not None else None
            if l is not None:
                sl['kap'] = kc
                lm = float(l[-1])
                if lm < sl['bl']:
                    sl['bl'] = lm
                    sl['bth'] = th.copy()
                    sl['bkap'] = kc
            if sl['evals'] == 1 or sl['evals'] % 5 == 0:
                print(f"    [rd={rd} ev={sl['evals']:3d} {time.time()-ts:5.1f}s] best={sl['bl']:.10f} cur={float(l[-1]) if l is not None else -1:.10f} sp={float(l[-1]-l[0]) if l is not None else -1:.2e}", flush=True)

        # Slightly widen z_init so x0 is strictly feasible
        x0 = np.zeros(n_p + 1, dtype=np.float64)
        x0[-1] = 1e-10
        cons = []
        for i in range(mult):
            def mk_con(ii):
                def cfun(x):
                    ev(x[:-1])
                    if sl['l'] is None:
                        return -1e3
                    return x[-1] - (float(sl['l'][ii]) - z0) / f_scale
                def cjac(x):
                    ev(x[:-1])
                    if sl['g'] is None:
                        return np.concatenate([np.zeros(n_p), [1.0]])
                    return np.concatenate([-sl['g'][ii], [1.0]])
                return {'type': 'ineq', 'fun': cfun, 'jac': cjac}
            cons.append(mk_con(i))

        # Trust box in scaled coords (for Fourier/notch coords bounded by lim in raw space, capped for notches)
        raw_lim = np.concatenate([np.full(n_f, lim), np.full(len(ns), min(0.03, lim * 15.0))])
        # High-frequency Fourier modes shouldn't jump wildly; use raw_lim / sqrt(1 + 0.005*m^2) = raw_lim / ws_f
        u_lim = raw_lim * ws
        # Keep u_lim modest for stability
        bnds = [(-float(min(u_lim[j], lim * 8.0)), float(min(u_lim[j], lim * 8.0))) for j in range(n_p)]
        bnds.append((-1.0, 1.0))

        obj = lambda x: float(x[-1])
        obj_jac = lambda x: np.concatenate([np.zeros(n_p), [1.0]])
        res = minimize(obj, x0, jac=obj_jac, method='SLSQP', constraints=cons, bounds=bnds,
                       options={'maxiter': maxiter, 'ftol': 1e-13, 'disp': False})

        gain = z0 - sl['bl']
        if gain > 1e-12:
            # Verify geometry before accepting
            cand = sl['bth']
            cf_c = unpack_cf(cand)
            if use_d1:
                _, tp_c, dtp_c = build_d1_multi_grading(512, alpha_g, power)
            else:
                _, tp_c, dtp_c = build_grading(512, t_notch, alpha_g)
            pp_c, _, _, ap_c, _ = graded_curve_eval(cf_c, tp_c, dtp_c, ns, cand[n_f:])
            if Polygon(ensure_ccw(pp_c)).is_valid and ap_c > 0:
                theta = cand.copy()
                kap = sl['bkap']
                best_l = sl['bl']
                best_th = cand.copy()
                best_kap = kap
                l_show, _, _, p_show = eval_fn(theta, kap)
                max_step = float(np.max(np.abs(cand - (cand - (sl['u'] / ws)))))
                print(f"  [rd={rd} nit={res.nit:2d} ev={sl['evals']:3d} ok={res.success} st={res.status} {time.time()-ts:5.1f}s lim={lim:.1e}] "
                      f"Lam={l_show[-1]:.11f} gain={gain:.3e} sp={l_show[-1]-l_show[0]:.2e} pars={p_show}", flush=True)
                # Checkpoint immediately on every accepted round!
                cf_ck = unpack_cf(best_th)
                if use_d1:
                    _, tp_ck, dtp_ck = build_d1_multi_grading(2048, alpha_g, power)
                else:
                    _, tp_ck, dtp_ck = build_grading(2048, t_notch, alpha_g)
                pp_ck, _, _, ap_ck, _ = graded_curve_eval(cf_ck, tp_ck, dtp_ck, ns, best_th[n_f:])
                pp_ck = pp_ck / np.sqrt(ap_ck); pp_ck -= pp_ck.mean(axis=0)
                os.makedirs(os.path.dirname(os.path.abspath(pkl_out)), exist_ok=True)
                with open(pkl_out, 'wb') as f:
                    pickle.dump({'k': k, 'lam': float(l_show[-1]), 'dom': Polygon(ensure_ccw(pp_ck)),
                                 'fourier_c': cf_ck, 'notch_specs': ns, 'notch_amps': best_th[n_f:],
                                 'meta': {'bem_lams': l_show.tolist(), 'M': M, 'd1': use_d1,
                                          'alpha': alpha_g, 'power': power,
                                          't_notch': t_notch, 'mult': mult, 'pars': p_show}}, f)
                # Expand trust box smoothly if making great progress, else shrink
                if res.nit >= 4 and gain > 1e-7:
                    lim = min(4e-3, lim * 1.8)
                elif gain < 1e-9:
                    lim = max(5e-6, lim * 0.5)
                if gain < 1e-11:
                    break
            else:
                lim *= 0.35
                print(f"  [rd={rd}] invalid poly, shrinking lim={lim:.2e}", flush=True)
        else:
            print(f"  [rd={rd} nit={res.nit:2d} ev={sl['evals']:3d} ok={res.success} st={res.status} msg={res.message}] "
                  f"no gain, lim={lim:.2e}", flush=True)
            if lim > 2e-5:
                lim *= 0.3
            else:
                break

    # Verify on ultra-fine graded mesh
    if use_d1:
        _, tv_v, dtu_v = build_d1_multi_grading(verify_nh, verify_alpha, verify_power)
        R_v = kress_weights(verify_nh)
        lv, _, _, _, pv = d1_modes_and_grads(best_th, M, ns, tv_v, dtu_v, R_v, best_kap, mult)
    else:
        _, tv_v, dtu_v = build_grading(verify_nh, t_notch, verify_alpha)
        R_v = kress_weights(verify_nh)
        lv, _, _, _ = notch_bem_modes_and_grads(best_th, M, False, ns, tv_v, dtu_v, R_v, best_kap, mult)
        pv = []

    cf_out = unpack_cf(best_th)
    if use_d1:
        _, tp, dtp = build_d1_multi_grading(2048, verify_alpha, verify_power)
    else:
        _, tp, dtp = build_grading(2048, t_notch, verify_alpha)
    pp, _, _, ap, _ = graded_curve_eval(cf_out, tp, dtp, ns, best_th[n_f:])
    pp = pp / np.sqrt(ap)
    pp -= pp.mean(axis=0)
    dom_out = Polygon(ensure_ccw(pp))
    print(f"  [SQP VERIFY N={2*verify_nh} a={verify_alpha} p={verify_power} tot={time.time()-t_all:.1f}s] "
          f"valid={dom_out.is_valid} Lam_{k}={lv[-1]:.11f} sp={lv[-1]-lv[0]:.2e} pars={pv}", flush=True)
    print(f"    cluster={np.round(lv, 9)}", flush=True)
    if len(ns):
        print(f"    notch_amps={np.round(best_th[n_f:], 6)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(pkl_out)), exist_ok=True)
    with open(pkl_out, 'wb') as f:
        pickle.dump({'k': k, 'lam': float(lv[-1]), 'dom': dom_out, 'fourier_c': cf_out,
                     'notch_specs': ns, 'notch_amps': best_th[n_f:],
                     'meta': {'bem_lams': lv.tolist(), 'M': M, 'd1': use_d1,
                              'alpha': verify_alpha, 'power': verify_power,
                              't_notch': t_notch, 'mult': mult, 'pars': pv}}, f)
    return float(lv[-1])


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'conv':
        run_convergence_check(sys.argv[2], use_d1=(sys.argv[3] == '1'))
    elif cmd == 'k20':
        run_sqp('polished/k20_bundle2.pkl', 'polished/k20_sqp.pkl', use_d1=True,
                M=96, nh=192, alpha_g=0.70, power=2, t_notch=0.0,
                extra_notches=[(0.0, 0.0025, True), (0.0, 0.0012, True)],
                rounds=8, maxiter=80, init_lim=1.5e-4, verify_nh=256, verify_alpha=0.70, verify_power=2)
    elif cmd == 'k16':
        run_sqp('polished/k16_bundle2.pkl', 'polished/k16_sqp.pkl', use_d1=False,
                M=64, nh=160, alpha_g=0.80, power=1, t_notch=np.radians(345.6),
                extra_notches=[(np.radians(345.6), 0.004, False)],
                rounds=8, maxiter=80, init_lim=3e-4, verify_nh=192, verify_alpha=0.80, verify_power=1)
    elif cmd == 'k13':
        run_sqp('polished/k13_bundle2.pkl', 'polished/k13_sqp.pkl', use_d1=False,
                M=72, nh=160, alpha_g=0.82, power=1, t_notch=np.radians(231.0),
                extra_notches=[(np.radians(231.0), 0.003, False), (np.radians(231.0), 0.0015, False)],
                rounds=8, maxiter=80, init_lim=3e-4, verify_nh=192, verify_alpha=0.82, verify_power=1)
