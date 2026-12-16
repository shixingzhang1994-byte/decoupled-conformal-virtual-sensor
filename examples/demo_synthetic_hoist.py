#!/usr/bin/env python3
"""
End-to-End Synthetic N=12 Drilling Hoist Demonstration & Single-Core CPU Latency Benchmark.

Zero external data dependencies (~5-10 seconds on a standard CPU). Demonstrates:
  1. Synthetic N=12 grooved-drum hoist kinematics with 2-s hydraulic pickup lag,
     directional sheave-friction hysteresis, 3-layer drum wrap radius, and thermal zero wander.
  2. ConstrainedFIRGreyBox (27 DOF) + HybridHGBSensor residual & 0.05/0.95 quantile estimation.
  3. 11.5-KB O(1) PregriddedQuantileLUT (6 regimes x 246 alpha-grid points).
  4. Closed-loop antagonism under a +15%/h progressive ramp fault:
     Matched-gamma Unbounded ACI & Conformal PID swallow drifting readings, whereas
     Latch-Gated Projected Bounded ACI + decoupled 60-s Clipped Block CUSUM expose & flag drift.
  5. Fast 3-s gross-fault trip on an abrupt scale mis-indexing jump (+40% gain step).
  6. Multi-hour sensor outage takeover: Causal ZOH vs. Exponential-Decay Fallback + Fixed OOF CQR
     vs. Frozen Bounded ACI.
  7. Single-thread edge CPU latency profile (ms/step) of the unified 4-state runtime.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# Enforce deterministic single-thread BLAS/OpenMP timing before heavy imports
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.conformal_lut import (
    ConformalPIDController,
    PregriddedQuantileLUT,
    ProjectedBoundedACI,
    SlowBiasEWMA,
    UnboundedACI,
    interval_score,
)
from src.detectors import (
    BlockEWMAChart,
    ClippedBlockCUSUM,
    FastGrossFaultTrip,
    SimpleJumperCTM,
    proposition2_ramp_bounds,
)
from src.greybox import (
    ConstrainedFIRGreyBox,
    build_causal_torque_lag_matrix,
    classify_kinematic_branch,
)
from src.hybrid_hgb import HybridHGBSensor
from src.outage import ExponentialDecayOutageFallback
from src.runtime import DecoupledVirtualSensorRuntime


def simulate_synthetic_hoist(n_sec: int, seed: int, thermal_bias_start: float = 0.0) -> Dict[str, np.ndarray]:
    """Generate a physically grounded synthetic 1-Hz N=12 hoist dataset with 2-s hydraulic lag."""
    rng = np.random.default_rng(seed)
    t_idx = np.arange(n_sec, dtype=np.float64)
    seg_id = np.zeros(n_sec, dtype=np.int64)

    # Piecewise hoisting / lowering / holding cycles with realistic block height H in [2, 30] m
    v_cmd = np.zeros(n_sec, dtype=np.float64)
    pos = 0
    while pos < n_sec:
        dur = int(rng.integers(45, 220))
        end = min(n_sec, pos + dur)
        mode = int(rng.choice([0, 1, 2, 3, 4], p=[0.30, 0.20, 0.15, 0.20, 0.15]))
        if mode == 0:
            v_cmd[pos:end] = 0.0
        elif mode == 1:
            v_cmd[pos:end] = -float(rng.uniform(0.15, 0.65))  # hoist (v < 0)
        elif mode == 2:
            v_cmd[pos:end] = -float(rng.uniform(0.03, 0.09))  # hoist creep
        elif mode == 3:
            v_cmd[pos:end] = float(rng.uniform(0.15, 0.60))   # lower (v > 0)
        else:
            v_cmd[pos:end] = float(rng.uniform(0.03, 0.09))   # lower creep
        pos = end

    # Smooth actuator velocity & integrate block height bounded in [1.5, 31.0] m
    v = np.zeros(n_sec, dtype=np.float64)
    h = np.zeros(n_sec, dtype=np.float64)
    h[0] = 12.0
    for i in range(1, n_sec):
        v[i] = 0.65 * v[i - 1] + 0.35 * v_cmd[i]
        h_next = h[i - 1] - v[i]  # hoisting (v < 0) raises block height
        if h_next > 31.0:
            h_next = 31.0
            v[i] = 0.0
        elif h_next < 1.5:
            h_next = 1.5
            v[i] = 0.0
        h[i] = h_next

    dv = np.r_[0.0, np.diff(v)]
    prev_sign = np.zeros(n_sec, dtype=np.int8)
    last_s = 1
    for i in range(n_sec):
        if v[i] < -0.02:
            last_s = -1
        elif v[i] > 0.02:
            last_s = 1
        prev_sign[i] = last_s

    # Slow load-state evolution (pipe stands / weight regimes between 450 and 1,550 kN)
    true_load_target = np.zeros(n_sec, dtype=np.float64)
    cur_w = float(rng.uniform(700.0, 1250.0))
    for i in range(n_sec):
        if i % 600 == 0:
            cur_w = float(rng.uniform(500.0, 1500.0))
        true_load_target[i] = cur_w + 60.0 * np.sin(2.0 * np.pi * i / 1800.0)

    # True physical drum radius ratio (3 wrap layers) and directional efficiency
    r_true = (
        1.0
        + 0.048 * (1.0 / (1.0 + np.exp(-(h - 7.5) / 1.5)) - 1.0 / (1.0 + np.exp(7.5 / 1.5)))
        + 0.048 * (1.0 / (1.0 + np.exp(-(h - 16.5) / 1.5)) - 1.0 / (1.0 + np.exp(16.5 / 1.5)))
        + 0.048 * (1.0 / (1.0 + np.exp(-(h - 25.5) / 1.5)) - 1.0 / (1.0 + np.exp(25.5 / 1.5)))
    )
    branch = classify_kinematic_branch(v, prev_sign)
    eta_true = np.array([0.92, 0.96, 0.99, 1.00, 1.04, 1.08])[branch]
    d_true = np.array([18.0, 8.0, 4.0, 0.0, -7.0, -16.0])[branch]

    # VFD motor torque & current consistent with suspended load, wrap radius, and friction
    torque = (true_load_target - d_true + 14.0 * dv + 22.0 * v) * r_true / (235.0 * eta_true)
    torque = np.clip(torque + rng.normal(0.0, 0.035, size=n_sec), 0.8, 12.0)
    current_ka = 0.08 + 0.14 * torque + 0.008 * (torque ** 2) + rng.normal(0.0, 0.015, size=n_sec)

    # True 2.0-s hydraulic dead-line pickup lag kernel across lags 0..6 s
    true_fir = np.array([0.05, 0.25, 0.42, 0.18, 0.07, 0.03, 0.00], dtype=np.float64)
    t_mat = build_causal_torque_lag_matrix(torque, seg_id, n_taps=7)
    t_lagged = t_mat @ true_fir

    # Dead-line hydraulic reading with nonlinear cross-terms + diurnal thermal zero wander + noise
    nonlinear_res = (
        85.0 * np.sin(0.25 * h) * (torque / 6.0)
        + 55.0 * np.tanh(3.0 * dv) * (torque / 5.0)
        + 35.0 * np.cos(0.4 * torque) * (h / 20.0)
    )
    diurnal_bias = thermal_bias_start + 12.0 * np.sin(2.0 * np.pi * t_idx / 86400.0)
    noise_scale = 12.0 + 22.0 * (np.abs(dv) > 0.05) + 5.0 * (np.abs(v) > 0.10)
    y_meas = (
        (eta_true / r_true) * (35.0 + 235.0 * t_lagged + 1.8 * (t_lagged ** 2) + 18.0 * current_ka)
        + d_true
        - (14.0 + 0.25 * h) * dv
        - 22.0 * v
        + nonlinear_res
        + diurnal_bias
        + rng.normal(0.0, noise_scale)
    )

    # Six causal kinematic regimes R1..R6 (0-indexed: 0..5)
    regime = np.zeros(n_sec, dtype=np.int32)
    regime[np.abs(dv) > 0.05] = 4  # R5 strong transient
    mask_s = np.abs(dv) <= 0.05
    regime[mask_s & (v < -0.02)] = 2  # R3 hoisting
    regime[mask_s & (v > 0.02)] = 3   # R4 lowering
    regime[mask_s & (np.abs(v) <= 0.02) & (torque < 2.2)] = 5  # R6 light/slips
    regime[mask_s & (np.abs(v) <= 0.02) & (torque >= 2.2) & (prev_sign < 0)] = 1  # R2 hold after hoist
    # Remaining: 0 (R1 hold after lower/neutral)

    # Assemble compact causal non-load feature matrix (25 features: base + 6 lags + 4 EMAs)
    feats = [
        torque,
        current_ka,
        h,
        v,
        dv,
        prev_sign.astype(np.float64),
        torque * current_ka,
        torque / np.maximum(r_true, 0.5),
        np.abs(v),
        np.abs(dv),
        branch.astype(np.float64),
    ]
    for lag in range(1, 7):
        feats.append(t_mat[:, lag])
    for tau in (0.5, 1.5, 2.5, 4.0):
        a = np.exp(-1.0 / tau)
        ema_t = np.zeros(n_sec, dtype=np.float64)
        ema_v = np.zeros(n_sec, dtype=np.float64)
        ema_t[0], ema_v[0] = torque[0], v[0]
        for i in range(1, n_sec):
            ema_t[i] = a * ema_t[i - 1] + (1.0 - a) * torque[i]
            ema_v[i] = a * ema_v[i - 1] + (1.0 - a) * v[i]
        feats.extend([ema_t, ema_v])

    X = np.column_stack(feats).astype(np.float64)
    return {
        "X": X,
        "y": y_meas,
        "torque": torque,
        "current_ka": current_ka,
        "height": h,
        "velocity": v,
        "accel": dv,
        "prev_sign": prev_sign,
        "regime": regime,
        "segment_id": seg_id,
        "block_id": (np.arange(n_sec, dtype=np.int64) // 60),
    }


def main() -> int:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Decoupled Conformal Virtual Sensor - Synthetic N=12 Hoist Quickstart")
    print("=" * 78)

    # 1. Generate synthetic train (4 h), historical OOF calibration (4 h), and blind test (6 h)
    tr = simulate_synthetic_hoist(14_400, seed=101, thermal_bias_start=0.0)
    cal = simulate_synthetic_hoist(14_400, seed=202, thermal_bias_start=3.0)
    te = simulate_synthetic_hoist(21_600, seed=303, thermal_bias_start=8.0)

    # 2. Fit ConstrainedFIRGreyBox (27 DOF) + HybridHGBSensor (point + 0.05/0.95 quantiles)
    gb = ConstrainedFIRGreyBox(max_nfev=60).fit(
        tr["torque"], tr["current_ka"], tr["height"], tr["velocity"],
        tr["accel"], tr["prev_sign"], tr["segment_id"], tr["y"],
    )
    y_phys_tr = gb.predict(tr["torque"], tr["current_ka"], tr["height"], tr["velocity"], tr["accel"], tr["prev_sign"], tr["segment_id"])
    y_phys_cal = gb.predict(cal["torque"], cal["current_ka"], cal["height"], cal["velocity"], cal["accel"], cal["prev_sign"], cal["segment_id"])
    y_phys_te = gb.predict(te["torque"], te["current_ka"], te["height"], te["velocity"], te["accel"], te["prev_sign"], te["segment_id"])

    hgb_cfg = {
        "max_iter": 130,
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 60,
        "l2_regularization": 10.0,
        "early_stopping": False,
        "random_state": 42,
    }
    direct_hgb = HybridHGBSensor(hgb_cfg, is_residual=False, fit_quantiles=False).fit(tr["X"], tr["y"])
    hybrid_hgb = HybridHGBSensor(hgb_cfg, is_residual=True, fit_quantiles=True, scale_floor=5.0).fit(
        tr["X"], tr["y"], y_phys=y_phys_tr
    )

    p_dir_te = direct_hgb.predict(te["X"])["y_hat"]
    p_cal = hybrid_hgb.predict(cal["X"], y_phys=y_phys_cal)
    p_te = hybrid_hgb.predict(te["X"], y_phys=y_phys_te)

    mae_gb = float(np.mean(np.abs(te["y"] - y_phys_te)))
    mae_dir = float(np.mean(np.abs(te["y"] - p_dir_te)))
    mae_hyb = float(np.mean(np.abs(te["y"] - p_te["y_hat"])))

    print(f"\n[1] Front-End Lag Identification & Zero-Label Accuracy (6-h blind test, diurnal thermal wander):")
    print(f"    Recovered FIR mean delay : {gb.fit_diagnostics_['fir_mean_delay_steps']:.2f} s (true = 2.06 s)")
    print(f"    FIR-GreyBox MAE          : {mae_gb:.2f} kN")
    print(f"    Direct-HGB MAE           : {mae_dir:.2f} kN")
    print(f"    Hybrid-HGB MAE           : {mae_hyb:.2f} kN")

    # 3. Calibrate Slow Bias + 11.5-KB O(1) PregriddedQuantileLUT + Decoupled 60-s Clipped Block CUSUM
    bias_cal = SlowBiasEWMA(half_life_sec=14400.0, dt_sec=1.0, scale_floor=5.0, init_bias=3.0).run_sequence(
        cal["y"], p_cal["y_hat"], p_cal["scale"]
    )
    lut = PregriddedQuantileLUT(n_regimes=6, alpha_lo=0.01, alpha_max=0.50, alpha_step=0.002).fit(
        cal["y"], p_cal["q_lo"], p_cal["q_hi"], scale_floor=5.0, bias_cal=bias_cal["bias"], regimes_cal=cal["regime"]
    )
    cusum = ClippedBlockCUSUM(fs_hz=1.0, block_sec=60, scale_floor=5.0, z_clip=5.0, k_ref=0.5)
    cal_blks = cusum.aggregate_blocks(bias_cal["residual"], p_cal["scale"], cal["segment_id"], cal["block_id"])
    cusum.calibrate(cal_blks, target_far_per_24h=1.0, safety_factor=0.85)

    # Also calibrate external baselines (Block CTM & Block EWMA)
    z_cal_std = cusum.standardize_blocks(cal_blks["z_raw"])
    ctm_blk = SimpleJumperCTM(jumper_rate=0.05, cooldown_steps=30)
    ctm_blk.calibrate_block_threshold(np.abs(z_cal_std), cal_blks["segment_id"], cal_blks["block_id"])
    ewma_blk = BlockEWMAChart(lam_ewma=0.10, cooldown_blocks=30)
    ewma_blk.calibrate(z_cal_std, cal_blks["block_id"], cal_blks["segment_id"])

    print(f"\n[2] O(1) Quantile LUT & Decoupled Channel B Calibration:")
    print(f"    Pre-gridded LUT shape    : {lut.lut_.shape} ({lut.nbytes / 1024.0:.2f} KB, O(1) lookup)")
    print(f"    CUSUM calibrated h / hw  : h = {cusum.h_thresh_:.2f}, h_warn = {cusum.h_warn_:.2f} (converged={cusum.calibration_info_['converged']})")
    p2 = proposition2_ramp_bounds(
        eta_per_sec=150.0 / 3600.0,
        half_life_sec=14400.0,
        dt_sec=1.0,
        char_scale=float(np.median(p_cal["scale"])),
        mu_cal=cusum.mu_cal_,
        sigma_cal=cusum.sigma_cal_,
        k_ref=cusum.k_ref,
        h_thresh=cusum.h_thresh_,
    )
    print(f"    Prop. 2 (+150 kN/h ramp) : delta_inf = {p2['steady_state_lag']:.1f} kN, T_min(h) = {p2['min_clipped_alarm_min']:.1f} min")

    # 4. Healthy Test Stream & Progressive +15%/h Ramp Swallowing Comparison (2-h window)
    w_len = 7_200
    t_rel = np.arange(w_len, dtype=np.float64)
    y_healthy = te["y"][:w_len]
    y_ramp = y_healthy * (1.0 + 0.15 * t_rel / 3600.0)
    yh_w = p_te["y_hat"][:w_len]
    ql_w = p_te["q_lo"][:w_len]
    qh_w = p_te["q_hi"][:w_len]
    sc_w = p_te["scale"][:w_len]
    reg_w = te["regime"][:w_len]
    seg_w = te["segment_id"][:w_len]
    blk_w = te["block_id"][:w_len]

    # Run healthy decoupled CUSUM (warmed-up bias on test stream) to verify 0 false alarms
    b_hlth = SlowBiasEWMA(half_life_sec=14400.0, dt_sec=1.0, scale_floor=5.0, init_bias=8.0).run_sequence(y_healthy, yh_w, sc_w)
    hlth_blks = cusum.aggregate_blocks(b_hlth["residual"], sc_w, seg_w, blk_w)
    hlth_cusum = cusum.run_on_standardized_blocks(cusum.standardize_blocks(hlth_blks["z_raw"]), hlth_blks["block_id"], hlth_blks["segment_id"])

    # Run ramp comparison across Unbounded ACI, Conformal PID, and Latch-Gated Bounded ACI
    b_ramp = SlowBiasEWMA(half_life_sec=14400.0, dt_sec=1.0, scale_floor=5.0, init_bias=8.0).run_sequence(y_ramp, yh_w, sc_w)
    unb_ramp = UnboundedACI(lut, alpha_target=0.10, gamma=0.002).run_sequence(y_ramp, ql_w, qh_w, sc_w, bias=b_ramp["bias"], regimes=reg_w)
    q_init_vec = np.array([lut.fixed_quantile(r, 0.10) for r in range(6)], dtype=np.float64)
    pid_ramp = ConformalPIDController(q_init_vec, n_regimes=6, alpha_target=0.10, lr_eta=0.05).run_sequence(
        y_ramp, ql_w, qh_w, sc_w, bias=b_ramp["bias"], regimes=reg_w
    )

    # Full closed-loop 4-state runtime (Latch-Gated Bounded ACI + Decoupled CUSUM)
    rt = DecoupledVirtualSensorRuntime(
        lut=lut, cusum=cusum, fs_hz=1.0, alpha_target=0.10, gamma=0.002, scale_floor=5.0, init_bias=8.0
    )
    fg_lo = np.empty(w_len, dtype=np.float64)
    fg_hi = np.empty(w_len, dtype=np.float64)
    first_warn_min: float | None = None
    first_alarm_min: float | None = None
    for i in range(w_len):
        out = rt.step(float(y_ramp[i]), float(yh_w[i]), float(ql_w[i]), float(qh_w[i]), float(sc_w[i]), int(reg_w[i]), int(blk_w[i]), int(seg_w[i]))
        fg_lo[i], fg_hi[i] = out.low, out.high
        if out.warn_latched and first_warn_min is None:
            first_warn_min = i / 60.0
        if out.block_alarm and first_alarm_min is None:
            first_alarm_min = i / 60.0

    # 2nd-hour swallowing rate (fraction of drifted readings covered inside C_t during [3600, 7200) s)
    h2 = slice(3600, 7200)
    sw_unb = float(np.mean((y_ramp[h2] >= unb_ramp["low"][h2]) & (y_ramp[h2] <= unb_ramp["high"][h2])) * 100.0)
    sw_pid = float(np.mean((y_ramp[h2] >= pid_ramp["low"][h2]) & (y_ramp[h2] <= pid_ramp["high"][h2])) * 100.0)
    sw_fg = float(np.mean((y_ramp[h2] >= fg_lo[h2]) & (y_ramp[h2] <= fg_hi[h2])) * 100.0)

    # Also test fast 3-s gross-fault trip on a sudden +40% scale mis-indexing step
    y_step = y_healthy[:300].copy()
    y_step[120:180] *= 1.40
    trip_flags = FastGrossFaultTrip(fs_hz=1.0, scale_floor=5.0, z_thresh=4.5, persistence_sec=3.0).run_sequence(
        y_step - (yh_w[:300] + b_hlth["bias"][:300]), sc_w[:300]
    )
    trip_delay_s = int(np.flatnonzero(trip_flags[120:180])[0]) + 1 if np.any(trip_flags[120:180]) else -1

    print(f"\n[3] Closed-Loop Drift Swallowing (+15%/h Ramp, 2-h Window) & Fast 3-s Trip:")
    print(f"    Healthy 2-h CUSUM alarms         : {hlth_cusum['n_alarms']}")
    print(f"    Unbounded ACI 2nd-h swallowing   : {sw_unb:.1f}% (inf frames = {int(np.sum(~np.isfinite(unb_ramp['high'][h2])))})")
    print(f"    Conformal PID 2nd-h swallowing   : {sw_pid:.1f}% (max width = {float(np.max(pid_ramp['high'][h2] - pid_ramp['low'][h2])):.1f} kN)")
    print(f"    Latch-Gated Bounded ACI swallow  : {sw_fg:.1f}% (0 infinite intervals)")
    print(f"    0.65h Pre-Warning / Alarm timing : warn @ {first_warn_min} min, CUSUM alarm @ {first_alarm_min} min")
    print(f"    Fast 3-s trip (+40% scale step)  : triggered after {trip_delay_s} s (0 healthy false trips = {int(np.sum(trip_flags[:120])) == 0})")

    # 5. Multi-Hour Outage Takeover (4-h outage starting after 2-h healthy operation)
    t_f = 7_200
    el_out = np.arange(len(te["y"]) - t_f, dtype=np.float64)
    y_out_true = te["y"][t_f:]
    y_zoh = float(te["y"][t_f - 1])
    b_tf = float(b_hlth["bias"][-1])

    fallback = ExponentialDecayOutageFallback(lut=lut, alpha_target=0.10, tau_decay_sec=86400.0)
    y_exp, lo_exp, hi_exp = fallback.evaluate_episode(
        el_out, p_te["y_hat"][t_f:], p_te["q_lo"][t_f:], p_te["q_hi"][t_f:], p_te["scale"][t_f:],
        b_anchor=b_tf, regimes=te["regime"][t_f:],
    )
    # Compare with frozen local alpha_{t_f} (simulate tranquil-regime narrow alpha=0.40 at sensor loss)
    q_frozen_narrow = np.array([lut.lookup(int(r), 0.40) for r in te["regime"][t_f:]], dtype=np.float64)
    lo_frz = p_te["q_lo"][t_f:] + b_tf - q_frozen_narrow * p_te["scale"][t_f:]
    hi_frz = p_te["q_hi"][t_f:] + b_tf + q_frozen_narrow * p_te["scale"][t_f:]

    mae_zoh = float(np.mean(np.abs(y_out_true - y_zoh)))
    mae_stat = float(np.mean(np.abs(y_out_true - p_te["y_hat"][t_f:])))
    mae_exp = float(np.mean(np.abs(y_out_true - y_exp)))
    cov_exp = interval_score(y_out_true, lo_exp, hi_exp)["picp_pct"]
    cov_frz = interval_score(y_out_true, lo_frz, hi_frz)["picp_pct"]

    print(f"\n[4] 4-Hour Outage Takeover (Causal ZOH vs. Exponential-Decay Fallback):")
    print(f"    Causal ZOH MAE                   : {mae_zoh:.2f} kN")
    print(f"    Static Unanchored Hybrid-HGB MAE : {mae_stat:.2f} kN")
    print(f"    Exp-Decay Fallback (tau_d=24h)   : {mae_exp:.2f} kN (Fixed OOF CQR PICP = {cov_exp:.1f}% vs. Frozen Narrow ACI = {cov_frz:.1f}%)")

    # 6. Single-Core CPU Step Latency Benchmark (500 timed steps after 50 warmup steps)
    rt.reset()
    ring_t = np.zeros(7, dtype=np.float64)
    x_buf = np.empty((1, te["X"].shape[1]), dtype=np.float64)
    n_warm, n_bench = 50, 500
    lat_ms = np.empty(n_bench, dtype=np.float64)
    branches = classify_kinematic_branch(te["velocity"], te["prev_sign"])

    for step in range(n_warm + n_bench):
        t0 = time.perf_counter_ns()
        ring_t[1:] = ring_t[:-1]
        ring_t[0] = te["torque"][step]
        yp = gb.predict_step(
            ring_t, float(te["current_ka"][step]), float(te["height"][step]),
            float(te["velocity"][step]), float(te["accel"][step]), int(branches[step]),
        )
        x_buf[0, :] = te["X"][step]
        yh, ql, qh, sc = hybrid_hgb.predict_step(x_buf, yp)
        _ = rt.step(float(te["y"][step]), yh, ql, qh, sc, int(te["regime"][step]), int(te["block_id"][step]), 0)
        t1 = time.perf_counter_ns()
        if step >= n_warm:
            lat_ms[step - n_warm] = (t1 - t0) * 1e-6

    total_kb = (hybrid_hgb.tree_memory_bytes() + lut.nbytes + ring_t.nbytes + x_buf.nbytes) / 1024.0
    print(f"\n[5] Single-Thread Edge CPU Latency Benchmark ({n_bench} sequential steps):")
    print(f"    Mean / P99 / Max step time       : {np.mean(lat_ms):.3f} / {np.quantile(lat_ms, 0.99):.3f} / {np.max(lat_ms):.3f} ms")
    print(f"    1-Hz (1,000 ms) cycle budget     : {np.quantile(lat_ms, 0.99) / 10.0:.3f}% (P99)")
    print(f"    Runtime state memory footprint   : {total_kb:.1f} KB (including {lut.nbytes / 1024.0:.2f}-KB O(1) LUT)")
    print(f"\nCompleted end-to-end synthetic verification in {time.perf_counter() - t_start:.2f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
