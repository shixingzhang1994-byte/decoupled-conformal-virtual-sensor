"""
Channel A: Slow Bias Tracking, Pre-Gridded O(1) Quantile Lookup Table,
Projected Bounded ACI (Proposition 1), Matched-Gamma Unbounded ACI, and Conformal PID.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np


def finite_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """
    Exact finite-sample split-conformal order statistic:
      Q_{1-alpha} = S_{(k)},  k = ceil((n + 1) * (1 - alpha))
    Returns +inf if alpha <= 0 or k > n (rank overflow).
    """
    s = np.sort(scores[np.isfinite(scores)])
    return empirical_quantile_sorted(s, alpha)


def empirical_quantile_sorted(scores_sorted: np.ndarray, alpha: float) -> float:
    """Order-statistic lookup on an already-sorted finite nonconformity score array."""
    n = len(scores_sorted)
    if n == 0:
        return 0.0
    if alpha <= 0.0:
        return float("inf")
    if alpha >= 1.0:
        return float(scores_sorted[0])
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    if k <= 0:
        return float(scores_sorted[0])
    return float(scores_sorted[k - 1])


def interval_score(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    alpha_target: float = 0.10,
) -> Dict[str, Optional[float]]:
    """Compute empirical PICP (%), mean finite width, infinite fraction (%), and proper Winkler IS_alpha."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    m = np.isfinite(yt) & (~np.isnan(lo)) & (~np.isnan(hi))
    yt, lo, hi = yt[m], lo[m], hi[m]

    cov = (yt >= lo) & (yt <= hi)
    wid = hi - lo
    fin = np.isfinite(wid)
    is_vec = (
        wid
        + np.where(yt < lo, (2.0 / alpha_target) * (lo - yt), 0.0)
        + np.where(yt > hi, (2.0 / alpha_target) * (yt - hi), 0.0)
    )
    all_fin = bool(np.all(np.isfinite(is_vec)))
    return {
        "n_samples": int(len(yt)),
        "picp_pct": float(np.mean(cov) * 100.0) if len(yt) > 0 else 0.0,
        "mean_finite_width": float(np.mean(wid[fin])) if np.any(fin) else None,
        "interval_score": float(np.mean(is_vec)) if (len(yt) > 0 and all_fin) else None,
        "infinite_count": int(np.sum(~fin)),
        "infinite_pct": float(np.mean(~fin) * 100.0) if len(yt) > 0 else 0.0,
    }


class PregriddedQuantileLUT:
    """
    Pre-tabulated O(1) quantile lookup table over a discrete alpha-grid in [alpha_lo, alpha_max].

    Default 6 regimes x 246 grid points (alpha in [0.01, 0.50], step 0.002, float64)
    occupies exactly 6 * 246 * 8 = 11,808 bytes (11.53 KB), replacing multi-MB raw OOF pools.
    """

    def __init__(
        self,
        n_regimes: int = 6,
        alpha_lo: float = 0.01,
        alpha_max: float = 0.50,
        alpha_step: float = 0.002,
        min_regime_samples: int = 30,
    ) -> None:
        self.n_regimes = int(n_regimes)
        self.alpha_lo = float(alpha_lo)
        self.alpha_max = float(alpha_max)
        self.alpha_step = float(alpha_step)
        self.min_regime_samples = int(min_regime_samples)

        n_pts = int(round((self.alpha_max - self.alpha_lo) / self.alpha_step)) + 1
        self.alpha_grid_: np.ndarray = np.round(
            self.alpha_lo + np.arange(n_pts, dtype=np.float64) * self.alpha_step, 6
        )
        self.lut_: np.ndarray = np.zeros((self.n_regimes, n_pts), dtype=np.float64)
        self.pool_sizes_: np.ndarray = np.zeros(self.n_regimes, dtype=np.int64)
        self.alpha_min_per_regime_: np.ndarray = np.full(self.n_regimes, self.alpha_lo, dtype=np.float64)
        self.sorted_pools_: Dict[int, np.ndarray] = {}
        self.global_sorted_: np.ndarray = np.empty(0, dtype=np.float64)

    @property
    def nbytes(self) -> int:
        return int(self.lut_.nbytes)

    def fit(
        self,
        y_cal: np.ndarray,
        q_lo_cal: np.ndarray,
        q_hi_cal: np.ndarray,
        scale_floor: float = 5.0,
        bias_cal: Optional[np.ndarray] = None,
        regimes_cal: Optional[np.ndarray] = None,
    ) -> "PregriddedQuantileLUT":
        """Fit per-regime debiased normalized CQR calibration pools and populate the O(1) LUT."""
        y = np.asarray(y_cal, dtype=np.float64)
        ql = np.asarray(q_lo_cal, dtype=np.float64)
        qh = np.asarray(q_hi_cal, dtype=np.float64)
        b = np.zeros_like(y) if bias_cal is None else np.asarray(bias_cal, dtype=np.float64)
        m = np.isfinite(y) & np.isfinite(ql) & np.isfinite(qh) & np.isfinite(b)

        s = np.maximum(scale_floor, 0.5 * (qh[m] - ql[m]))
        y_deb = y[m] - b[m]
        scores_all = np.maximum((ql[m] - y_deb) / s, (y_deb - qh[m]) / s)
        self.global_sorted_ = np.sort(scores_all[np.isfinite(scores_all)])

        reg = None if regimes_cal is None else np.asarray(regimes_cal, dtype=np.int32)[m]
        for r in range(self.n_regimes):
            if reg is None:
                pool = self.global_sorted_
            else:
                mr = reg == r
                if int(np.sum(mr)) >= self.min_regime_samples:
                    pool = np.sort(scores_all[mr])
                else:
                    pool = self.global_sorted_

            n_r = len(pool)
            self.sorted_pools_[r] = pool
            self.pool_sizes_[r] = n_r
            a_min_r = max(self.alpha_lo, 1.0 / (n_r + 1.0)) if n_r > 0 else self.alpha_lo
            self.alpha_min_per_regime_[r] = a_min_r

            for j, a_val in enumerate(self.alpha_grid_):
                a_eff = max(float(a_val), a_min_r)
                q_val = empirical_quantile_sorted(pool, a_eff)
                if not math.isfinite(q_val) and n_r > 0:
                    q_val = float(pool[-1])
                self.lut_[r, j] = q_val
        return self

    def lookup(self, regime_id: int, alpha: float) -> float:
        """O(1) array lookup with rank-safe clamping to [alpha_min_r, alpha_max]."""
        r = min(max(int(regime_id), 0), self.n_regimes - 1)
        a_clamped = min(max(float(alpha), float(self.alpha_min_per_regime_[r])), self.alpha_max)
        idx = int(round((a_clamped - self.alpha_lo) / self.alpha_step))
        idx = min(max(idx, 0), self.lut_.shape[1] - 1)
        return float(self.lut_[r, idx])

    def fixed_quantile(self, regime_id: int, alpha_target: float = 0.10) -> float:
        """Return static debiased OOF CQR quantile for outage fallback (State S4)."""
        return self.lookup(regime_id, alpha_target)


class SlowBiasEWMA:
    """
    Causal slow EWMA bias tracker (Eq. (4)):
      b_{t+1} = b_t + lam * e_t * E_t * I(W_t == 0) * I(|e_t| / max(s_t, 2*s_floor) <= z_freeze)
    with exact physical half-life gain lam = 1 - 2^(-dt_sec / half_life_sec).
    """

    def __init__(
        self,
        half_life_sec: float = 14400.0,
        dt_sec: float = 1.0,
        scale_floor: float = 5.0,
        z_freeze: float = 2.8,
        init_bias: float = 0.0,
    ) -> None:
        self.half_life_sec = float(half_life_sec)
        self.dt_sec = float(dt_sec)
        self.scale_floor = float(scale_floor)
        self.z_freeze = float(z_freeze)
        self.init_bias = float(init_bias)
        self.lam: float = 1.0 - (2.0 ** (-self.dt_sec / max(self.half_life_sec, 1e-6)))
        self.bias: float = float(init_bias)

    def reset(self, init_bias: Optional[float] = None) -> None:
        self.bias = float(self.init_bias if init_bias is None else init_bias)

    def step(
        self,
        y_meas: float,
        y_hat: float,
        scale: float,
        admissible: bool = True,
        warn_latched: bool = False,
    ) -> Tuple[float, float, bool]:
        """
        Return (b_t used for prediction, parity residual e_t = y_t - (y_hat + b_t), was_frozen).
        Updates internal state strictly AFTER producing b_t (zero lookahead).
        """
        b_cur = self.bias
        if not (admissible and math.isfinite(y_meas) and math.isfinite(y_hat)):
            return b_cur, float("nan"), True
        e_t = float(y_meas - (y_hat + b_cur))
        s_gate = max(float(scale), 2.0 * self.scale_floor)
        if (not warn_latched) and (abs(e_t) / s_gate <= self.z_freeze):
            self.bias = b_cur + self.lam * e_t
            return b_cur, e_t, False
        return b_cur, e_t, True

    def run_sequence(
        self,
        y_meas: np.ndarray,
        y_hat: np.ndarray,
        scale: np.ndarray,
        admissible: Optional[np.ndarray] = None,
        warn_latch: Optional[np.ndarray] = None,
        reset_segments: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        n = len(y_hat)
        b_arr = np.empty(n, dtype=np.float64)
        e_arr = np.empty(n, dtype=np.float64)
        fz_arr = np.zeros(n, dtype=bool)
        self.reset()
        for i in range(n):
            if reset_segments is not None and i > 0 and reset_segments[i] != reset_segments[i - 1]:
                self.reset()
            adm = True if admissible is None else bool(admissible[i])
            w_l = False if warn_latch is None else bool(warn_latch[i])
            b_arr[i], e_arr[i], fz_arr[i] = self.step(float(y_meas[i]), float(y_hat[i]), float(scale[i]), adm, w_l)
        return {"bias": b_arr, "y_ref": y_hat + b_arr, "residual": e_arr, "frozen": fz_arr}


class ProjectedBoundedACI:
    """
    Channel A Projected Bounded ACI controller (Eq. (5), Proposition 1):
      alpha_{t+1,r} = Pi_{[alpha_{min,r}, alpha_max]}(alpha_{t,r} + gamma * (alpha* - m_t))
    with alpha_{min,r} = max(alpha_lo, 1 / (n_r + 1)) guaranteeing zero rank-overflow infinities.
    """

    def __init__(
        self,
        lut: PregriddedQuantileLUT,
        alpha_target: float = 0.10,
        gamma: float = 0.002,
        alpha_max: Optional[float] = None,
        use_lut: bool = True,
    ) -> None:
        self.lut = lut
        self.alpha_target = float(alpha_target)
        self.gamma = float(gamma)
        self.alpha_max = float(lut.alpha_max if alpha_max is None else alpha_max)
        self.use_lut = bool(use_lut)
        self.alphas = np.full(lut.n_regimes, self.alpha_target, dtype=np.float64)
        self.xi_minus_sum = np.zeros(lut.n_regimes, dtype=np.float64)
        self.xi_plus_sum = np.zeros(lut.n_regimes, dtype=np.float64)
        self.update_counts = np.zeros(lut.n_regimes, dtype=np.int64)
        self.upper_sat_counts = np.zeros(lut.n_regimes, dtype=np.int64)

    def reset(self, alpha_init: Optional[float] = None) -> None:
        val = self.alpha_target if alpha_init is None else float(alpha_init)
        self.alphas[:] = val
        self.xi_minus_sum[:] = 0.0
        self.xi_plus_sum[:] = 0.0
        self.update_counts[:] = 0
        self.upper_sat_counts[:] = 0

    def step(
        self,
        y_meas: float,
        q_lo: float,
        q_hi: float,
        scale: float,
        bias: float = 0.0,
        regime_id: int = 0,
        admissible: bool = True,
        warn_latched: bool = False,
    ) -> Tuple[float, float, float]:
        """Produce [L_t, U_t] causally, then project-update alpha_{t,r} if admissible & unlatched."""
        r = min(max(int(regime_id), 0), self.lut.n_regimes - 1)
        a_cur = float(self.alphas[r])
        a_min_r = float(self.lut.alpha_min_per_regime_[r])

        if self.use_lut and abs(self.alpha_max - self.lut.alpha_max) < 1e-9:
            q_hat = self.lut.lookup(r, a_cur)
        else:
            q_hat = empirical_quantile_sorted(self.lut.sorted_pools_[r], max(a_cur, a_min_r))

        lo = q_lo + bias - q_hat * scale
        hi = q_hi + bias + q_hat * scale
        if hi < lo:
            mid = 0.5 * (lo + hi)
            lo, hi = mid, mid

        if admissible and (not warn_latched) and math.isfinite(y_meas):
            miss = 0.0 if (lo <= y_meas <= hi) else 1.0
            a_tilde = a_cur + self.gamma * (self.alpha_target - miss)
            xi_m = max(0.0, a_min_r - a_tilde)
            xi_p = max(0.0, a_tilde - self.alpha_max)
            a_next = min(max(a_tilde, a_min_r), self.alpha_max)
            self.alphas[r] = a_next
            self.xi_minus_sum[r] += xi_m
            self.xi_plus_sum[r] += xi_p
            self.update_counts[r] += 1
            if a_next >= self.alpha_max - 1e-12:
                self.upper_sat_counts[r] += 1

        return lo, hi, a_cur

    def run_sequence(
        self,
        y_meas: np.ndarray,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        scale: np.ndarray,
        bias: Optional[np.ndarray] = None,
        regimes: Optional[np.ndarray] = None,
        admissible: Optional[np.ndarray] = None,
        warn_latch: Optional[np.ndarray] = None,
        reset_segments: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        n = len(q_lo)
        lo_out = np.empty(n, dtype=np.float64)
        hi_out = np.empty(n, dtype=np.float64)
        a_out = np.empty(n, dtype=np.float64)
        self.reset()
        for i in range(n):
            if reset_segments is not None and i > 0 and reset_segments[i] != reset_segments[i - 1]:
                self.reset()
            b_i = 0.0 if bias is None else float(bias[i])
            r_i = 0 if regimes is None else int(regimes[i])
            adm = True if admissible is None else bool(admissible[i])
            wl = False if warn_latch is None else bool(warn_latch[i])
            lo_out[i], hi_out[i], a_out[i] = self.step(float(y_meas[i]), float(q_lo[i]), float(q_hi[i]), float(scale[i]), b_i, r_i, adm, wl)
        return {"low": lo_out, "high": hi_out, "alpha_trace": a_out}


class UnboundedACI:
    """
    Matched-gamma Unbounded ACI comparator (Gibbs & Candes, NeurIPS 2021).
    Explicitly separates infinite-interval causes: alpha_t <= 0 vs finite-pool rank overflow.
    """

    def __init__(
        self,
        lut: PregriddedQuantileLUT,
        alpha_target: float = 0.10,
        gamma: float = 0.002,
    ) -> None:
        self.lut = lut
        self.alpha_target = float(alpha_target)
        self.gamma = float(gamma)
        self.alphas = np.full(lut.n_regimes, self.alpha_target, dtype=np.float64)

    def reset(self, alpha_init: Optional[float] = None) -> None:
        self.alphas[:] = self.alpha_target if alpha_init is None else float(alpha_init)

    def run_sequence(
        self,
        y_meas: np.ndarray,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        scale: np.ndarray,
        bias: Optional[np.ndarray] = None,
        regimes: Optional[np.ndarray] = None,
        admissible: Optional[np.ndarray] = None,
        reset_segments: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        n = len(q_lo)
        lo_out = np.empty(n, dtype=np.float64)
        hi_out = np.empty(n, dtype=np.float64)
        a_out = np.empty(n, dtype=np.float64)
        inf_ale0 = np.zeros(n, dtype=bool)
        inf_rank = np.zeros(n, dtype=bool)
        self.reset()

        for i in range(n):
            if reset_segments is not None and i > 0 and reset_segments[i] != reset_segments[i - 1]:
                self.reset()
            r = 0 if regimes is None else min(max(int(regimes[i]), 0), self.lut.n_regimes - 1)
            b_i = 0.0 if bias is None else float(bias[i])
            a_cur = float(self.alphas[r])
            a_out[i] = a_cur
            qv = empirical_quantile_sorted(self.lut.sorted_pools_[r], a_cur)
            if not math.isfinite(qv):
                if qv > 0:
                    lo_out[i], hi_out[i] = float("-inf"), float("inf")
                    if a_cur <= 0.0:
                        inf_ale0[i] = True
                    else:
                        inf_rank[i] = True
                else:
                    mid = 0.5 * (q_lo[i] + q_hi[i]) + b_i
                    lo_out[i], hi_out[i] = mid, mid
            else:
                lo_out[i] = q_lo[i] + b_i - qv * scale[i]
                hi_out[i] = q_hi[i] + b_i + qv * scale[i]

            adm = True if admissible is None else bool(admissible[i])
            if adm and math.isfinite(y_meas[i]):
                miss = 0.0 if (lo_out[i] <= y_meas[i] <= hi_out[i]) else 1.0
                self.alphas[r] = a_cur + self.gamma * (self.alpha_target - miss)

        return {
            "low": lo_out,
            "high": hi_out,
            "alpha_trace": a_out,
            "is_inf_alpha_le_0": inf_ale0,
            "is_inf_rank_overflow": inf_rank,
        }


class ConformalPIDController:
    """
    Canonical Score-Space Conformal PID / Quantile-Tracking baseline
    (Angelopoulos, Candes, Tibshirani, NeurIPS 2023):
      q_{t+1} = q_t + eta * (err_t - alpha*)
      q_t^{PID} = q_t + c_sat * (2 / pi) * atan(E_t / (c_int * sqrt(t) * log(t + 2)))
    """

    def __init__(
        self,
        q_init: np.ndarray | float,
        n_regimes: int = 1,
        alpha_target: float = 0.10,
        lr_eta: float = 0.05,
        use_pi_integrator: bool = True,
        c_sat: float = 1.5,
        c_int: float = 2.0,
    ) -> None:
        self.n_regimes = int(n_regimes)
        if np.ndim(q_init) == 0:
            self.q_init = np.full(self.n_regimes, float(q_init), dtype=np.float64)
        else:
            self.q_init = np.asarray(q_init, dtype=np.float64).copy()
        self.alpha_target = float(alpha_target)
        self.lr_eta = float(lr_eta)
        self.use_pi_integrator = bool(use_pi_integrator)
        self.c_sat = float(c_sat)
        self.c_int = float(c_int)
        self.q_cur = self.q_init.copy()
        self.err_sum = np.zeros(self.n_regimes, dtype=np.float64)
        self.n_steps = np.zeros(self.n_regimes, dtype=np.int64)

    def reset(self) -> None:
        self.q_cur[:] = self.q_init
        self.err_sum[:] = 0.0
        self.n_steps[:] = 0

    def run_sequence(
        self,
        y_meas: np.ndarray,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        scale: np.ndarray,
        bias: Optional[np.ndarray] = None,
        regimes: Optional[np.ndarray] = None,
        admissible: Optional[np.ndarray] = None,
        reset_segments: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        n = len(q_lo)
        lo_out = np.empty(n, dtype=np.float64)
        hi_out = np.empty(n, dtype=np.float64)
        q_trace = np.empty(n, dtype=np.float64)
        self.reset()

        for i in range(n):
            if reset_segments is not None and i > 0 and reset_segments[i] != reset_segments[i - 1]:
                self.reset()
            r = 0 if regimes is None else min(max(int(regimes[i]), 0), self.n_regimes - 1)
            b_i = 0.0 if bias is None else float(bias[i])
            ns = int(self.n_steps[r])
            i_term = 0.0
            if self.use_pi_integrator and ns > 0:
                denom = self.c_int * math.sqrt(ns) * math.log(ns + 2.0)
                i_term = self.c_sat * (2.0 / math.pi) * math.atan(self.err_sum[r] / max(denom, 1e-6))
            q_eff = float(self.q_cur[r]) + i_term
            q_trace[i] = q_eff

            lo = q_lo[i] + b_i - q_eff * scale[i]
            hi = q_hi[i] + b_i + q_eff * scale[i]
            if hi < lo:
                mid = 0.5 * (lo + hi)
                lo, hi = mid, mid
            lo_out[i], hi_out[i] = lo, hi

            adm = True if admissible is None else bool(admissible[i])
            if adm and math.isfinite(y_meas[i]):
                err = 0.0 if (lo <= y_meas[i] <= hi) else 1.0
                self.q_cur[r] += self.lr_eta * (err - self.alpha_target)
                self.err_sum[r] += (err - self.alpha_target)
                self.n_steps[r] += 1

        return {"low": lo_out, "high": hi_out, "q_trace": q_trace}
