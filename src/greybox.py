"""
Constrained physical front-end baselines:
  1. ConstrainedFIRGreyBox: 27-DOF constrained electromechanical hoist baseline
     (7-tap convex unit-sum FIR torque-lag kernel + 3-layer smooth drum wrap radius
      + 6 directional/hysteresis branches + quadratic drive curve + linear dynamics).
  2. ThermalFilterBankGreyBox: 17-parameter physics-inspired signed multi-time-constant
     causal linear filter bank for electric-drive rotor thermal reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import lfilter


def compute_segment_slices(segment_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return [seg_starts, seg_ends) and 0-indexed frame age within each contiguous segment."""
    n = len(segment_ids)
    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty
    seg_starts = np.flatnonzero(np.r_[True, segment_ids[1:] != segment_ids[:-1]]).astype(np.int32)
    seg_ends = np.r_[seg_starts[1:], n].astype(np.int32)
    lengths = seg_ends - seg_starts
    origins = np.repeat(seg_starts, lengths)
    ages = (np.arange(n, dtype=np.int32) - origins).astype(np.int32)
    return seg_starts, seg_ends, ages


def causal_ewma_per_segment(
    x: np.ndarray,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    tau_sec: float,
    dt_sec: float = 0.5,
    init_mode: str = "zero",
) -> np.ndarray:
    """
    Strictly causal first-order IIR filter reset at every segment boundary:
      - init_mode == "zero":  z[-1] = 0.0 -> z[t] = alpha * z[t-1] + (1 - alpha) * x[t]
      - init_mode == "first": z[0] = x[0] -> z[t] = alpha * z[t-1] + (1 - alpha) * x[t]
    """
    alpha = float(np.exp(-dt_sec / max(float(tau_sec), 1e-3)))
    b_coef = np.array([1.0 - alpha], dtype=np.float64)
    a_coef = np.array([1.0, -alpha], dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty(len(x64), dtype=np.float64)

    if init_mode == "zero":
        for s0, s1 in zip(seg_starts.tolist(), seg_ends.tolist()):
            out[s0:s1] = lfilter(b_coef, a_coef, x64[s0:s1])
    elif init_mode == "first":
        for s0, s1 in zip(seg_starts.tolist(), seg_ends.tolist()):
            x0 = x64[s0]
            out[s0:s1] = x0 + lfilter(b_coef, a_coef, x64[s0:s1] - x0)
    else:
        raise ValueError(f"Unsupported init_mode: {init_mode!r}")
    return out


def classify_kinematic_branch(v_mps: np.ndarray, prev_motion_sign: np.ndarray) -> np.ndarray:
    """
    Six directional velocity / static-hysteresis branches j(t) in {0, ..., 5}:
      0: hoist fast       (v < -0.10 m/s)
      1: hoist creep      (-0.10 <= v <= -0.02 m/s)
      2: hold after hoist (|v| < 0.02 m/s & prev_motion_sign < 0)
      3: hold reference   (|v| < 0.02 m/s & prev_motion_sign >= 0; eta_3 === 1, d_3 === 0)
      4: lower creep      (0.02 <= v <= 0.10 m/s)
      5: lower fast       (v > 0.10 m/s)
    """
    v = np.asarray(v_mps, dtype=np.float64)
    sp = np.asarray(prev_motion_sign, dtype=np.int8)
    b = np.full(len(v), 3, dtype=np.int8)
    b[v < -0.10] = 0
    b[(v >= -0.10) & (v <= -0.02)] = 1
    b[(np.abs(v) < 0.02) & (sp < 0)] = 2
    b[(np.abs(v) < 0.02) & (sp >= 0)] = 3
    b[(v >= 0.02) & (v <= 0.10)] = 4
    b[v > 0.10] = 5
    return b


def build_causal_torque_lag_matrix(
    torque_knm: np.ndarray,
    segment_ids: np.ndarray,
    n_taps: int = 7,
) -> np.ndarray:
    """Build (N, n_taps) causal torque lag matrix [T_t, T_{t-1}, ..., T_{t-n_taps+1}] within segments."""
    t = np.asarray(torque_knm, dtype=np.float64)
    seg = np.asarray(segment_ids, dtype=np.int64)
    n = len(t)
    mat = np.empty((n, n_taps), dtype=np.float64)
    mat[:, 0] = t
    for lag in range(1, n_taps):
        shifted = np.empty(n, dtype=np.float64)
        shifted[:lag] = t[:lag]
        same = seg[lag:] == seg[:-lag]
        shifted[lag:] = np.where(same, t[:-lag], mat[lag:, lag - 1])
        mat[:, lag] = shifted
    return mat


@dataclass
class ConstrainedFIRGreyBox:
    """
    27-DOF constrained electromechanical FIR-GreyBox front-end (Section III-B, Eqs. (2)-(3)):
      - Stage 1: 7-tap non-negative unit-sum FIR torque lag kernel (6 free DOF) fitted via bounded
                 least squares on dynamic torque/velocity frames.
      - Stage 2: 21 box-constrained nonlinear parameters fitted via smooth-l1 TRF:
                 * Quadratic drive curve g(T_tilde, I_kA) = c0 + c1*T + c2*T^2 + c3*I + c4*I^2
                 * Smooth 3-layer drum wrap radius R_tilde(H) >= 1
                 * Six directional efficiency ratios eta_j and offsets d_j (eta_3 = 1, d_3 = 0)
                 * Linear dynamic terms -(m0 + m1 * H) * dv - fv * v
    """

    wrap_heights_m: Tuple[float, float, float] = (7.5, 16.5, 25.5)
    wrap_width_m: float = 1.5
    n_taps: int = 7
    smooth_l1_scale: float = 35.0
    max_nfev: int = 80
    fir_weights_: np.ndarray | None = None
    theta_: np.ndarray | None = None
    fit_diagnostics_: Dict[str, object] | None = None

    def _drum_radius_ratio(self, h_m: np.ndarray, deltas: np.ndarray) -> np.ndarray:
        r = np.ones_like(h_m, dtype=np.float64)
        for delta, h_l in zip(deltas, self.wrap_heights_m):
            sig_h = 1.0 / (1.0 + np.exp(-np.clip((h_m - h_l) / self.wrap_width_m, -30.0, 30.0)))
            sig_0 = 1.0 / (1.0 + np.exp(h_l / self.wrap_width_m))
            r = r + delta * (sig_h - sig_0)
        return r

    def _eval_stage2(
        self,
        theta: np.ndarray,
        t_lag: np.ndarray,
        i_ka: np.ndarray,
        h_m: np.ndarray,
        v_mps: np.ndarray,
        dv_mps2: np.ndarray,
        branch: np.ndarray,
    ) -> np.ndarray:
        c0, c1, c2, c3, c4 = theta[0:5]
        deltas = theta[5:8]
        eta_vec = np.array([theta[8], theta[9], theta[10], 1.0, theta[11], theta[12]], dtype=np.float64)
        d_vec = np.array([theta[13], theta[14], theta[15], 0.0, theta[16], theta[17]], dtype=np.float64)
        m0, m1, fv = theta[18:21]

        r_tilde = self._drum_radius_ratio(h_m, deltas)
        g_val = c0 + c1 * t_lag + c2 * (t_lag ** 2) + c3 * i_ka + c4 * (i_ka ** 2)
        return (eta_vec[branch] / r_tilde) * g_val + d_vec[branch] - (m0 + m1 * h_m) * dv_mps2 - fv * v_mps

    def fit(
        self,
        torque_knm: np.ndarray,
        current_ka: np.ndarray,
        height_m: np.ndarray,
        velocity_mps: np.ndarray,
        accel_mps2: np.ndarray,
        prev_motion_sign: np.ndarray,
        segment_ids: np.ndarray,
        y_kn: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> "ConstrainedFIRGreyBox":
        t_mat_all = build_causal_torque_lag_matrix(torque_knm, segment_ids, n_taps=self.n_taps)
        dt_all = np.r_[0.0, np.diff(torque_knm)]
        dt_all[np.r_[True, segment_ids[1:] != segment_ids[:-1]]] = 0.0

        m = np.isfinite(y_kn) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(y_kn))
        t_mat = t_mat_all[m]
        i_ka = np.asarray(current_ka, dtype=np.float64)[m]
        h = np.asarray(height_m, dtype=np.float64)[m]
        v = np.asarray(velocity_mps, dtype=np.float64)[m]
        dv = np.nan_to_num(np.asarray(accel_mps2, dtype=np.float64)[m], nan=0.0)
        sp = np.asarray(prev_motion_sign, dtype=np.int8)[m]
        dt = dt_all[m]
        y = np.asarray(y_kn, dtype=np.float64)[m]

        # Stage 1: Convex non-negative unit-sum FIR torque-lag kernel on dynamic frames
        dyn = (np.abs(dt) > 0.04) | (np.abs(v) > 0.03)
        if int(np.sum(dyn)) < 200:
            dyn = np.ones(len(y), dtype=bool)

        a_mat = np.column_stack([
            t_mat[dyn],
            np.ones(int(np.sum(dyn)), dtype=np.float64),
            h[dyn],
            v[dyn],
            np.sign(v[dyn]),
            dv[dyn],
        ])
        lb_fir = np.array([0.0] * self.n_taps + [-np.inf] * 5, dtype=np.float64)
        ub_fir = np.array([np.inf] * (self.n_taps + 5), dtype=np.float64)
        res_fir = lsq_linear(a_mat, y[dyn], bounds=(lb_fir, ub_fir), lsmr_tol="auto")
        beta = np.maximum(res_fir.x[: self.n_taps], 0.0)
        s_beta = float(np.sum(beta))
        if s_beta <= 1e-8:
            self.fir_weights_ = np.ones(self.n_taps, dtype=np.float64) / self.n_taps
        else:
            self.fir_weights_ = beta / s_beta

        # Stage 2: 21 box-constrained parameters under smooth-l1 loss
        t_lag = t_mat @ self.fir_weights_
        branch = classify_kinematic_branch(v, sp)

        x0 = np.array(
            [
                60.0, 220.0, 0.0, 10.0, 0.0,          # c0..c4
                0.04, 0.04, 0.04,                     # delta1..delta3
                0.96, 0.98, 1.00, 1.02, 1.05,         # eta_0,1,2,4,5
                0.0, 0.0, 0.0, 0.0, 0.0,              # d_0,1,2,4,5
                5.0, 0.1, 0.0,                        # m0, m1, fv
            ],
            dtype=np.float64,
        )
        lb = np.array(
            [
                -200.0, 20.0, -50.0, -300.0, -100.0,
                0.0, 0.0, 0.0,
                0.70, 0.70, 0.70, 0.70, 0.70,
                -250.0, -250.0, -250.0, -250.0, -250.0,
                0.0, 0.0, -200.0,
            ],
            dtype=np.float64,
        )
        ub = np.array(
            [
                400.0, 600.0, 50.0, 500.0, 100.0,
                0.15, 0.15, 0.15,
                1.35, 1.35, 1.35, 1.35, 1.35,
                250.0, 250.0, 250.0, 250.0, 250.0,
                150.0, 5.0, 200.0,
            ],
            dtype=np.float64,
        )

        # Subsample only if dataset is very large for fast bounded TRF fitting
        stride = max(1, len(y) // 40000)
        idx = np.arange(0, len(y), stride, dtype=np.int64)

        def _residuals(th: np.ndarray) -> np.ndarray:
            return self._eval_stage2(th, t_lag[idx], i_ka[idx], h[idx], v[idx], dv[idx], branch[idx]) - y[idx]

        opt = least_squares(
            _residuals,
            x0,
            bounds=(lb, ub),
            loss="soft_l1",
            f_scale=self.smooth_l1_scale,
            method="trf",
            max_nfev=self.max_nfev,
        )
        self.theta_ = opt.x.copy()
        mean_lag = float(np.dot(np.arange(self.n_taps, dtype=np.float64), self.fir_weights_))
        self.fit_diagnostics_ = {
            "fir_weights": [round(float(w), 5) for w in self.fir_weights_],
            "fir_mean_delay_steps": round(mean_lag, 3),
            "optimizer_success": bool(opt.success),
            "optimizer_nfev": int(opt.nfev),
        }
        return self

    def predict(
        self,
        torque_knm: np.ndarray,
        current_ka: np.ndarray,
        height_m: np.ndarray,
        velocity_mps: np.ndarray,
        accel_mps2: np.ndarray,
        prev_motion_sign: np.ndarray,
        segment_ids: np.ndarray,
    ) -> np.ndarray:
        if self.fir_weights_ is None or self.theta_ is None:
            raise RuntimeError("ConstrainedFIRGreyBox must be fitted before predict().")
        t_mat = build_causal_torque_lag_matrix(torque_knm, segment_ids, n_taps=self.n_taps)
        t_lag = t_mat @ self.fir_weights_
        branch = classify_kinematic_branch(velocity_mps, prev_motion_sign)
        return self._eval_stage2(
            self.theta_,
            t_lag,
            np.asarray(current_ka, dtype=np.float64),
            np.asarray(height_m, dtype=np.float64),
            np.asarray(velocity_mps, dtype=np.float64),
            np.nan_to_num(np.asarray(accel_mps2, dtype=np.float64), nan=0.0),
            branch,
        )

    def predict_step(
        self,
        torque_ring_buf: np.ndarray,
        current_ka: float,
        height_m: float,
        velocity_mps: float,
        accel_mps2: float,
        branch_id: int,
    ) -> float:
        """O(1) single-sample step evaluation for real-time edge IPC deployment."""
        if self.fir_weights_ is None or self.theta_ is None:
            raise RuntimeError("ConstrainedFIRGreyBox must be fitted before predict_step().")
        th = self.theta_
        t_lag = float(np.dot(torque_ring_buf, self.fir_weights_))
        r_tilde = 1.0
        for delta, h_l in zip(th[5:8], self.wrap_heights_m):
            sig_h = 1.0 / (1.0 + float(np.exp(-np.clip((height_m - h_l) / self.wrap_width_m, -30.0, 30.0))))
            sig_0 = 1.0 / (1.0 + float(np.exp(h_l / self.wrap_width_m)))
            r_tilde += float(delta) * (sig_h - sig_0)

        eta_tbl = (th[8], th[9], th[10], 1.0, th[11], th[12])
        d_tbl = (th[13], th[14], th[15], 0.0, th[16], th[17])
        g_val = th[0] + th[1] * t_lag + th[2] * t_lag * t_lag + th[3] * current_ka + th[4] * current_ka * current_ka
        return float((eta_tbl[branch_id] / r_tilde) * g_val + d_tbl[branch_id] - (th[18] + th[19] * height_m) * accel_mps2 - th[20] * velocity_mps)


class ThermalFilterBankGreyBox:
    """
    17-parameter physics-inspired signed multi-time-constant causal linear filter bank
    for PMSM rotor magnet temperature reconstruction (Section V, Table VII):
      - 3 learnable thermal time constants (tau_1, tau_2, tau_3) in seconds
      - 13 ridge-regularized causal filter slopes + 1 intercept (14 linear weights)
      - Driven strictly by 7 electrical/cooling channels: (i_d, i_q, u_d, u_q, speed, coolant, ambient).
    """

    TAU_LOWER_SEC = np.array([10.0, 200.0, 1200.0], dtype=np.float64)
    TAU_UPPER_SEC = np.array([300.0, 1800.0, 10800.0], dtype=np.float64)
    TAU_INIT_SEC = np.array([60.0, 600.0, 3000.0], dtype=np.float64)

    def __init__(self, dt_sec: float = 0.5, ridge_alpha: float = 1e-3, fit_subsample_stride: int = 4):
        self.dt_sec = float(dt_sec)
        self.ridge_alpha = float(ridge_alpha)
        self.fit_subsample_stride = int(fit_subsample_stride)
        self.taus_sec_: np.ndarray = self.TAU_INIT_SEC.copy()
        self.weights_: np.ndarray | None = None
        self.fit_diagnostics_: Dict[str, object] = {}

    @staticmethod
    def _build_design_matrix(
        seg_starts: np.ndarray,
        seg_ends: np.ndarray,
        p_cu: np.ndarray,
        p_fe: np.ndarray,
        p_el: np.ndarray,
        cool: np.ndarray,
        amb: np.ndarray,
        taus_sec: np.ndarray,
        dt_sec: float,
    ) -> np.ndarray:
        n = len(cool)
        phi = np.empty((n, 14), dtype=np.float64)
        phi[:, 0] = 1.0
        phi[:, 1] = cool
        phi[:, 2] = amb
        phi[:, 3] = causal_ewma_per_segment(cool, seg_starts, seg_ends, float(taus_sec[1]), dt_sec, init_mode="first")
        phi[:, 4] = causal_ewma_per_segment(cool, seg_starts, seg_ends, float(taus_sec[2]), dt_sec, init_mode="first")
        col = 5
        for m in range(3):
            tau_m = float(taus_sec[m])
            phi[:, col] = causal_ewma_per_segment(p_cu, seg_starts, seg_ends, tau_m, dt_sec, init_mode="zero")
            phi[:, col + 1] = causal_ewma_per_segment(p_fe, seg_starts, seg_ends, tau_m, dt_sec, init_mode="zero")
            phi[:, col + 2] = causal_ewma_per_segment(p_el, seg_starts, seg_ends, tau_m, dt_sec, init_mode="zero")
            col += 3
        return phi

    def _solve_ridge(self, phi: np.ndarray, y: np.ndarray) -> np.ndarray:
        d = phi.shape[1]
        reg = np.eye(d, dtype=np.float64) * self.ridge_alpha
        reg[0, 0] = 1e-8
        return np.linalg.solve(phi.T @ phi + reg * max(len(y) * 1e-5, 1.0), phi.T @ y)

    def fit(
        self,
        profile_ids: np.ndarray,
        i_d: np.ndarray,
        i_q: np.ndarray,
        u_d: np.ndarray,
        u_q: np.ndarray,
        motor_speed: np.ndarray,
        coolant: np.ndarray,
        ambient: np.ndarray,
        target_pm_degc: np.ndarray,
    ) -> "ThermalFilterBankGreyBox":
        seg_starts, seg_ends, _ = compute_segment_slices(np.asarray(profile_ids, dtype=np.int32))
        i_d64 = np.asarray(i_d, dtype=np.float64)
        i_q64 = np.asarray(i_q, dtype=np.float64)
        u_d64 = np.asarray(u_d, dtype=np.float64)
        u_q64 = np.asarray(u_q, dtype=np.float64)
        spd64 = np.asarray(motor_speed, dtype=np.float64)
        cool64 = np.asarray(coolant, dtype=np.float64)
        amb64 = np.asarray(ambient, dtype=np.float64)
        y_all = np.asarray(target_pm_degc, dtype=np.float64)

        p_cu = (i_d64 * i_d64 + i_q64 * i_q64) * 1e-4
        p_fe = (spd64 * 1e-3) ** 2
        p_el = (u_d64 * i_d64 + u_q64 * i_q64) * 1e-4

        idx_sub = np.arange(0, len(y_all), max(1, self.fit_subsample_stride), dtype=np.int64)
        y_sub = y_all[idx_sub]
        lo_log = np.log(self.TAU_LOWER_SEC)
        hi_log = np.log(self.TAU_UPPER_SEC)
        x0_log = np.log(self.TAU_INIT_SEC)

        def _varpro_res(log_taus: np.ndarray) -> np.ndarray:
            taus = np.exp(log_taus)
            phi_full = self._build_design_matrix(seg_starts, seg_ends, p_cu, p_fe, p_el, cool64, amb64, taus, self.dt_sec)
            phi_s = phi_full[idx_sub]
            w = self._solve_ridge(phi_s, y_sub)
            return phi_s @ w - y_sub

        opt = least_squares(
            _varpro_res,
            x0_log,
            bounds=(lo_log, hi_log),
            method="trf",
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
            max_nfev=40,
        )
        self.taus_sec_ = np.exp(opt.x)
        phi_final = self._build_design_matrix(seg_starts, seg_ends, p_cu, p_fe, p_el, cool64, amb64, self.taus_sec_, self.dt_sec)
        self.weights_ = self._solve_ridge(phi_final, y_all)
        train_rmse = float(np.sqrt(np.mean((phi_final @ self.weights_ - y_all) ** 2)))
        self.fit_diagnostics_ = {
            "n_free_parameters": 17,
            "fitted_taus_sec": [round(float(t), 3) for t in self.taus_sec_],
            "optimizer_converged": bool(opt.success),
            "optimizer_nfev": int(opt.nfev),
            "train_rmse_degc": round(train_rmse, 4),
        }
        return self

    def predict(
        self,
        profile_ids: np.ndarray,
        i_d: np.ndarray,
        i_q: np.ndarray,
        u_d: np.ndarray,
        u_q: np.ndarray,
        motor_speed: np.ndarray,
        coolant: np.ndarray,
        ambient: np.ndarray,
    ) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("ThermalFilterBankGreyBox must be fitted before predict().")
        seg_starts, seg_ends, _ = compute_segment_slices(np.asarray(profile_ids, dtype=np.int32))
        i_d64 = np.asarray(i_d, dtype=np.float64)
        i_q64 = np.asarray(i_q, dtype=np.float64)
        u_d64 = np.asarray(u_d, dtype=np.float64)
        u_q64 = np.asarray(u_q, dtype=np.float64)
        spd64 = np.asarray(motor_speed, dtype=np.float64)
        cool64 = np.asarray(coolant, dtype=np.float64)
        amb64 = np.asarray(ambient, dtype=np.float64)

        p_cu = (i_d64 * i_d64 + i_q64 * i_q64) * 1e-4
        p_fe = (spd64 * 1e-3) ** 2
        p_el = (u_d64 * i_d64 + u_q64 * i_q64) * 1e-4
        phi = self._build_design_matrix(seg_starts, seg_ends, p_cu, p_fe, p_el, cool64, amb64, self.taus_sec_, self.dt_sec)
        return phi @ self.weights_
