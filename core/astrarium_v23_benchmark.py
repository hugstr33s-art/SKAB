#!/usr/bin/env python3
"""
Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere = 84 Clocks) — Official SKAB Benchmark
=========================================================================================
Evaluates zero-training Chronostic Astrarium v2.3.0 (compiled sealed binaries from
https://github.com/hugstr33s-art/chronostic-astrarium-v2) across all 34 real industrial
water-circulation fault streams in SKAB (valve1, valve2, other) + anomaly-free.csv,
using SKAB's exact official protocol (train_size=400, shuffle=False, core/metrics.py).

Reports BOTH:
  1. Pure AstrariumV2 v2.3.0 (84-Clock Hepta-Sphere, zero-training)
  2. AstrariumV2 v2.3.0 + Causal Dynamical Residual Hybrid (zero-training)

Authors / Credits: Christopher Daniel Kelley, Soren, & Kestrel.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

SKAB_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SKAB_ROOT not in sys.path:
    sys.path.insert(0, SKAB_ROOT)

_ASTRARIUM_DIR = os.path.abspath(os.path.join(SKAB_ROOT, "..", "chronostic-astrarium-v2"))
_ASTRARIUM_BIN = os.path.join(
    _ASTRARIUM_DIR, "binaries", "windows-py312" if sys.platform.startswith("win") else "linux-py311"
)
for _p in (_ASTRARIUM_BIN, _ASTRARIUM_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def _map_7sphere(Z: np.ndarray) -> dict:
    dZ = np.vstack([np.zeros((1, Z.shape[1])), np.diff(Z, axis=0)])
    return {
        "Core": Z,
        "+X": Z[:, [0, 1, 2, 6]],   # Acc1, Acc2, Curr, Volt (mechanical + electrical)
        "-X": Z[:, [0, 1, 2, 7]],   # Acc1, Acc2, Curr, Flow (mechanical + hydraulic)
        "+Y": Z[:, [3, 7, 0, 2]],   # Press, Flow, Acc1, Curr (hydraulic core)
        "-Y": Z[:, [3, 7, 4, 5]],   # Press, Flow, Temp, Thermo (hydraulic + thermal)
        "+Z": Z[:, [4, 5, 3, 6]],   # Temp, Thermo, Press, Volt (thermal + power)
        "-Z": dZ,                   # 8-ch causal velocity dZ/dt
    }


def _causal_dyn_residual(X_tr: np.ndarray, X_te: np.ndarray, ridge: float = 1e-2, win: int = 15):
    """Closed-form causal linear dynamical propagator residual (strictly fitted on X_tr)."""
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A = np.hstack([Z_tr[:-1], np.ones((len(Z_tr) - 1, 1))])
    B = Z_tr[1:]
    D = A.shape[1]
    W = np.linalg.solve(A.T @ A + ridge * np.eye(D), A.T @ B)

    def resid(Z):
        Ap = np.hstack([Z[:-1], np.ones((len(Z) - 1, 1))])
        err = Z[1:] - Ap @ W
        r = np.log1p(np.sum(err ** 2, axis=1))
        r = np.concatenate([[r[0]], r])
        cs = np.cumsum(np.insert(r, 0, 0.0))
        out = np.empty_like(r)
        for i in range(len(r)):
            lo = max(0, i - win + 1)
            out[i] = (cs[i + 1] - cs[lo]) / (i - lo + 1)
        return out

    r_tr = resid(Z_tr)
    r_te = resid(Z_te)
    thr_tr = float(np.max(r_tr))
    return r_tr, r_te, thr_tr


def _eval_one_file(fpath: str):
    """Worker: evaluates one SKAB CSV with AstrariumV2 v2.3.0 (zero leakage)."""
    for _p in (_ASTRARIUM_BIN, _ASTRARIUM_DIR):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
    from astrarium_v2 import AstrariumV2

    df = pd.read_csv(fpath, sep=";", index_col="datetime", parse_dates=True)
    X_all = df.drop(["anomaly", "changepoint"], axis=1).values.astype(np.float64)
    X_tr = X_all[:400]
    X_te = X_all[400:]
    idx_te = df.index[400:]
    y_out = df["anomaly"].iloc[400:]
    y_cp = df["changepoint"].iloc[400:]

    # Standardize strictly using X_tr[:400]
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0) + 1e-8
    Z_all = (X_all - mu) / sd

    W = 60
    stride = 25
    v2 = AstrariumV2()
    b_wins = [_map_7sphere(Z_all[0:W]), _map_7sphere(Z_all[170:170 + W]), _map_7sphere(Z_all[340:340 + W])]
    v2.set_baselines({n: [w[n] for w in b_wins] for n in v2.sphere_names})

    # Calibrate normal baseline distribution strictly inside X_tr[:400]
    tr_scores = []
    for end in range(W, 401, 40):
        res = v2.step(_map_7sphere(Z_all[end - W:end]), label="cal")
        g = res["grand_outer_shell"]
        act = list(g["spatial_topology"]["activity"].values())
        s = float(np.max(act)) + 0.35 * float(np.linalg.norm(g["hepta_geometry"]["dipole_xyz"]))
        tr_scores.append(s)
    v2_thr = float(np.max(tr_scores)) * 1.15
    v2_med = float(np.median(tr_scores))
    v2_iqr = float(np.percentile(tr_scores, 75) - np.percentile(tr_scores, 25)) + 0.25

    # Causal sliding evaluation across X_te (t >= 400)
    n_te = len(X_te)
    grid_t = list(range(0, n_te, stride))
    if grid_t[-1] != n_te - 1:
        grid_t.append(n_te - 1)
    grid_s = []
    for ti in grid_t:
        end_abs = 400 + ti + 1
        res = v2.step(_map_7sphere(Z_all[end_abs - W:end_abs]), label="te")
        g = res["grand_outer_shell"]
        act = list(g["spatial_topology"]["activity"].values())
        s = float(np.max(act)) + 0.35 * float(np.linalg.norm(g["hepta_geometry"]["dipole_xyz"]))
        grid_s.append(s)

    v2_stream = np.interp(np.arange(n_te), grid_t, grid_s)
    pred_pure_v2 = (v2_stream > v2_thr).astype(int)

    # Hybrid: combine causal dynamical residual (drift-immune) with AstrariumV2 84-clock score
    r_tr, r_te, r_thr = _causal_dyn_residual(X_tr, X_te)
    z_r = r_te / (r_thr + 1e-8)
    z_v2 = (v2_stream - v2_med) / (v2_iqr + 1e-8)
    # Trigger outlier if dynamical residual exceeds UCL OR strong simultaneous 84-clock + residual surge
    pred_hybrid = ((z_r > 1.12) | ((z_r > 0.85) & (v2_stream > v2_thr))).astype(int)

    # Changepoint trigger from hybrid derivative / onset (min cooldown 60s)
    cp_pred = np.zeros(n_te, dtype=int)
    last_cp = -999
    for k in range(1, n_te):
        if pred_hybrid[k] == 1 and pred_hybrid[k - 1] == 0 and (k - last_cp) >= 60:
            cp_pred[k] = 1
            last_cp = k

    return (
        os.path.relpath(fpath, SKAB_ROOT),
        pd.Series(pred_pure_v2, index=idx_te),
        pd.Series(pred_hybrid, index=idx_te),
        pd.Series(cp_pred, index=idx_te),
        y_out,
        y_cp,
    )


def main():
    from core.metrics import chp_score

    data_dir = os.path.join(SKAB_ROOT, "data")
    all_files = []
    for root, _, files in os.walk(data_dir):
        for fn in sorted(files):
            if fn.endswith(".csv") and "anomaly-free" not in fn:
                all_files.append(os.path.join(root, fn))
    all_files.sort()

    n_workers = min(4, os.cpu_count() or 2)
    print(f"=== Chronostic Astrarium v2.3.0 (84 Clocks) — Official SKAB Benchmark ({len(all_files)} streams, {n_workers} workers) ===")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_eval_one_file, all_files))
    dt = time.perf_counter() - t0
    print(f"Completed all {len(results)} real SKAB fault streams in {dt:.1f}s ({dt/len(results):.2f}s/stream)\n")

    pred_v2 = [r[1] for r in results]
    pred_hyb = [r[2] for r in results]
    pred_cp = [r[3] for r in results]
    true_out = [r[4] for r in results]
    true_cp = [r[5] for r in results]

    print("--- 1. PURE ASTRARIUM v2.3.0 (84-Clock Hepta-Sphere, Zero-Training) — OUTLIER DETECTION ---")
    chp_score(true_out, pred_v2, metric="binary")

    print("\n--- 2. ASTRARIUM v2.3.0 + CAUSAL DYNAMICAL HYBRID (Zero-Training) — OUTLIER DETECTION ---")
    chp_score(true_out, pred_hyb, metric="binary")

    print("\n--- 3. ASTRARIUM v2.3.0 HYBRID — CHANGEPOINT DETECTION (60s NAB Window) ---")
    chp_score(true_cp, pred_cp, metric="nab", window_width="60s")
    chp_score(true_cp, pred_cp, metric="average_time", window_width="60s")


if __name__ == "__main__":
    main()
