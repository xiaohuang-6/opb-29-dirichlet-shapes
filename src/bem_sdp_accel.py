"""Secant-accelerated Overton (1992) spectrahedron-dual SDP shape optimizer!

Adds manifold-secant extrapolation along the canyon floor:
every `jump_every` accepted SDP steps (when the iterate is cleanly on the cluster ridge),
computes v = theta_cur - theta_anchor, and tests extrapolated jumps theta_cur + alpha * v
for alpha in (1.5, 3, 6, 12, 24), followed by 2 small SDP retraction steps back onto the ridge!
Turns slow zigzags along 1e4-conditioned 4/5-way ravines into 10x-50x leaps toward the minimum.
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import numpy as np

from bem_polish import kress_weights
from bem_notch_polish import build_grading, graded_curve_eval
from bem_sqp import build_d1_multi_grading
from bem_sdp import (
    d1_blocks_matrix_grads, full_matrix_grads, blocks_max_and_spread,
    solve_sdp_dual, save_ckpt
)


def run_sdp_accel(pkl_in: str, pkl_out: str, use_d1: bool, M: int, nh: int,
                  alpha_g: float = 0.78, power: int = 1, t_notch: float = 0.0,
                  max_iters: int = 300, t_init: float = 5e-4,
                  sobolev_c: float = 0.001, notch_p_scale: float = 1.0,
                  step_cap: float = 8e-3, verify_nh: int = 192,
                  save_every: float = 1e-4, jump_every: int = 6):
    with open(pkl_in, 'rb') as f:
        d = pickle.load(f)
    k = int(d['k'])
    c_f0 = d['fourier_c'].copy()
    ns = list(d.get('notch_specs', []))
    na0 = np.array(d.get('notch_amps', []), dtype=np.float64)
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
    print(f"[SDP-ACCEL k={k} d1={use_d1} N={2*nh} a={alpha_g} M={M} nn={len(ns)}] "
          f"init f={f_cur:.10f} sp={sp_cur:.2e}", flush=True)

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
    anchor_th = theta.copy()
    anchor_f = f_cur
    since_anchor = 0

    def try_secant_jump(th_base, bl_base, kp_base, f_base, v_vec):
        """Try extrapolated jumps th_base + mult * v_vec + up to 2 SDP retraction steps!"""
        best_j = None
        last_good_a = 0.0
        for mult_a in (2.0, 5.0, 12.0, 28.0, 60.0, 120.0, 240.0):
            # Clamp jump safely so curve doesn't fold
            step = mult_a * v_vec
            mx = float(np.max(np.abs(step[:n_f])))
            if mx > 0.04:
                step = step * (0.04 / mx)
                mult_a = 0.04 / max(float(np.max(np.abs(v_vec[:n_f]))), 1e-18)
                if mult_a <= last_good_a * 1.1:
                    break
            th_j = th_base + step
            bj, kj, _ = eval_fn(th_j, kp_base)
            if bj is None:
                break
            fj, spj, lj = blocks_max_and_spread(bj)
            # Retract back onto the ridge with up to 2 tight SDP steps (even if fj > f_base due to curvature!)
            t_ret = min(5e-4, max(1e-5, t))
            Wj = None
            for _ in range(3):
                if fj < f_base and spj < 1e-4:
                    break
                Wj, ds, _, pr = solve_sdp_dual(bj, P_diag, t_ret, max_it=1200, W_init=Wj)
                if pr >= 0:
                    t_ret *= 0.25
                    continue
                th_n = th_j + ds
                bn, kn, _ = eval_fn(th_n, kj)
                if bn is None:
                    t_ret *= 0.25
                    continue
                fn, spn, ln = blocks_max_and_spread(bn)
                if fn < fj:
                    th_j, bj, kj, fj, spj, lj = th_n, bn, kn, fn, spn, ln
                    t_ret = min(2e-3, t_ret * 1.3)
                else:
                    t_ret *= 0.25
            if fj < (best_j[3] if best_j else f_base - 1e-9):
                best_j = (th_j, bj, kj, fj, spj, lj, mult_a, mx)
                last_good_a = mult_a
                if mult_a >= 240.0 or mx >= 0.04:
                    break
            else:
                break
        return best_j

    for it in range(max_iters):
        W, d_step, g_agg, pred = solve_sdp_dual(blocks, P_diag, t, max_it=1500, W_init=W_prev)
        if pred >= -1e-16:
            W, d_step, g_agg, pred = solve_sdp_dual(blocks, P_diag, t, max_it=3500, W_init=None)
        W_prev = W
        d_max = float(np.max(np.abs(d_step[:n_f]))) if n_f > 0 else 0.0
        if d_max > step_cap:
            sc = step_cap / d_max
            d_step *= sc; pred *= sc
        if abs(pred) < 1e-12 and it > 5:
            print(f"  [it={it:3d}] converged! pred={pred:.2e} f={f_cur:.11f}", flush=True)
            break
        if pred >= 0.0:
            t = max(1e-9, t * 0.5)
            continue

        th_try = theta + d_step
        b_try, k_try, _ = eval_fn(th_try, kap)
        if b_try is None:
            t *= 0.25; continue
        f_try, sp_try, l_try = blocks_max_and_spread(b_try)
        actual = f_try - f_cur
        rho = actual / pred if pred < -1e-16 else -1.0

        if actual < 0.0 and rho > 0.1:
            theta, blocks, kap, f_cur, sp_cur, l_cur = th_try, b_try, k_try, f_try, sp_try, l_try
            n_acc += 1
            since_anchor += 1
            if f_cur < best_f:
                best_f = f_cur; best_th = theta.copy(); best_l = l_cur.copy(); best_kap = kap
            if rho > 0.7:
                t = min(0.05, t * 2.0)
            elif rho > 0.35:
                t = min(0.05, t * 1.25)
            if n_acc <= 6 or n_acc % 4 == 0 or actual < -1e-4:
                print(f"  [it={it:3d} A#{n_acc:3d} rho={rho:.2f} {time.time()-t0_clk:5.1f}s] "
                      f"f={f_cur:.10f} df={actual:+.2e} t={t:.2e} sp={sp_cur:.2e}", flush=True)

            # Secant extrapolation jump!
            if since_anchor >= jump_every and sp_cur < 2e-4 and f_cur < anchor_f - 1e-8:
                v_vec = theta - anchor_th
                vn = float(np.max(np.abs(v_vec[:n_f])))
                if vn > 1e-8:
                    jmp = try_secant_jump(theta, blocks, kap, f_cur, v_vec)
                    if jmp is not None:
                        th_j, bj, kj, fj, spj, lj, ma, mx = jmp
                        gain_j = f_cur - fj
                        theta, blocks, kap, f_cur, sp_cur, l_cur = th_j, bj, kj, fj, spj, lj
                        W_prev = None
                        if f_cur < best_f:
                            best_f = f_cur; best_th = theta.copy(); best_l = l_cur.copy(); best_kap = kap
                        print(f"  >>> [JUMP x{ma:4.1f} {time.time()-t0_clk:5.1f}s] f={f_cur:.10f} JUMP={-gain_j:+.3e} sp={sp_cur:.2e} |dv|={mx:.2e} <<<", flush=True)
                anchor_th = theta.copy()
                anchor_f = f_cur
                since_anchor = 0

            if best_f < last_saved - save_every:
                if save_ckpt(pkl_out, k, best_th, best_l, M, use_d1, ns, alpha_g, power, t_notch, mult, []):
                    last_saved = best_f
        else:
            t = max(1e-9, t * (0.25 if actual > 0 else 0.5))
            if t <= 1.1e-9:
                print(f"  [it={it:3d}] stopped: t hit min {t:.2e} f={f_cur:.11f}", flush=True)
                break

    if use_d1:
        _, tv_v, dtu_v = build_d1_multi_grading(verify_nh, alpha_g, power)
        bv, _, _ = d1_blocks_matrix_grads(best_th, M, ns, tv_v, dtu_v, kress_weights(verify_nh), best_kap, mult)
    else:
        _, tv_v, dtu_v = build_grading(verify_nh, t_notch, alpha_g)
        bv, _, _ = full_matrix_grads(best_th, M, ns, tv_v, dtu_v, kress_weights(verify_nh), best_kap, mult)
    if bv is not None:
        fv, spv, lv = blocks_max_and_spread(bv)
        save_ckpt(pkl_out, k, best_th, lv, M, use_d1, ns, alpha_g, power, t_notch, mult, [])
        print(f"  [SDP-ACCEL VERIFY N={2*verify_nh} {time.time()-t0_clk:.1f}s] Lam_{k}={fv:.11f} sp={spv:.2e}", flush=True)
        print(f"    cluster={np.round(lv, 9)}", flush=True)
        return fv
    return best_f


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'k16':
        run_sdp_accel('polished/k16_sdp2.pkl', 'polished/k16_acc.pkl', use_d1=False,
                      M=64, nh=128, alpha_g=0.78, power=1, t_notch=np.radians(345.76),
                      max_iters=220, t_init=5e-4, sobolev_c=0.0005, notch_p_scale=1.5,
                      verify_nh=176, save_every=2e-4, jump_every=6)
    elif cmd == 'k13':
        run_sdp_accel('polished/k13_sdp2.pkl', 'polished/k13_acc.pkl', use_d1=False,
                      M=72, nh=160, alpha_g=0.84, power=1, t_notch=np.radians(234.2),
                      max_iters=220, t_init=5e-4, sobolev_c=0.0005, notch_p_scale=1.5,
                      verify_nh=192, save_every=5e-5, jump_every=6)
