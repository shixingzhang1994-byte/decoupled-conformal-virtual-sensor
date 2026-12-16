"""
Channel B: Decoupled Two-Timescale Sequential Parity Fault Detection
and External Baseline Comparators.

Includes:
  1. FastGrossFaultTrip: 3-s consecutive gross-fault / scale-jump trip detector.
  2. ClippedBlockCUSUM: Decoupled 60-s clipped block two-sided CUSUM (Eq. (7)),
     historical OOF threshold calibrator, unreset 0.65h pre-warning latch (15 blocks),
     and Proposition 2 ramp lag / blind-zone / minimum-delay analytical helper.
  3. SimpleJumperCTM: Raw-stream and 60-s block Conformal Test Martingale (Vovk et al., 2021).
  4. BlockEWMAChart: Classical two-sided 60-s block EWMA control chart (Lucas & Saccucci, 1990).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def proposition2_ramp_bounds(
    eta_per_sec: float,
    half_life_sec: float,
    dt_sec: float,
    char_scale: float,
    mu_cal: float,
    sigma_cal: float,
    k_ref: float = 0.5,
    h_thresh: float = 100.0,
    z_clip: float = 5.0,
    block_sec: float = 60.0,
) -> Dict[str, float]:
    """
    Analytical bounds from Proposition 2 (Ramp Lag, Blind Zone, and Minimum Delay):
      1) Steady-state escaping drift delta_inf = eta * dt_s / lam  (~ eta * tau_{1/2} / ln 2)
      2) Identifiability blind-zone slope eta_min = lam * s_bar * (mu_cal + k * sigma_cal) / dt_s
      3) Minimum clipped alarm delay T_min(h) = (floor(h / (z_clip - k)) + 1) * dt_B
    """
    lam = 1.0 - (2.0 ** (-dt_sec / max(half_life_sec, 1e-6)))
    delta_inf = (eta_per_sec * dt_sec) / max(lam, 1e-12)
    eta_min = (lam * char_scale * (mu_cal + k_ref * sigma_cal)) / dt_sec
    t_min_sec = (math.floor(h_thresh / max(z_clip - k_ref, 1e-6)) + 1) * block_sec
    return {
        "ewma_lambda": lam,
        "steady_state_lag": delta_inf,
        "blind_zone_slope_per_sec": eta_min,
        "blind_zone_slope_per_hour": eta_min * 3600.0,
        "min_clipped_alarm_sec": float(t_min_sec),
        "min_clipped_alarm_min": float(t_min_sec / 60.0),
    }


class FastGrossFaultTrip:
    """
    Fast 3-s gross-fault trip detector (Section III-D):
      Trips when |y_t - y_ref_t| / max(s_t, 2 * s_floor) > z_thresh
      for ceil(3 * fs_hz) consecutive admissible samples.
    """

    def __init__(
        self,
        fs_hz: float = 1.0,
        scale_floor: float = 5.0,
        z_thresh: float = 4.5,
        persistence_sec: float = 3.0,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.scale_floor = float(scale_floor)
        self.z_thresh = float(z_thresh)
        self.min_consec = int(math.ceil(persistence_sec * self.fs_hz))
        self._streak = 0

    def reset(self) -> None:
        self._streak = 0

    def step(self, residual: float, scale: float, admissible: bool = True) -> bool:
        if not (admissible and math.isfinite(residual)):
            self._streak = 0
            return False
        s_gate = max(float(scale), 2.0 * self.scale_floor)
        if abs(residual) / s_gate > self.z_thresh:
            self._streak += 1
        else:
            self._streak = 0
        return self._streak >= self.min_consec

    def run_sequence(
        self,
        residuals: np.ndarray,
        scales: np.ndarray,
        admissible: Optional[np.ndarray] = None,
        segment_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n = len(residuals)
        tripped = np.zeros(n, dtype=bool)
        self.reset()
        for i in range(n):
            if segment_ids is not None and i > 0 and segment_ids[i] != segment_ids[i - 1]:
                self.reset()
            adm = True if admissible is None else bool(admissible[i])
            tripped[i] = self.step(float(residuals[i]), float(scales[i]), adm)
        return tripped


class ClippedBlockCUSUM:
    """
    Decoupled 60-s Clipped Block Two-Sided CUSUM + Unreset 0.65h Pre-Warning Latch (Section III-D).

    Standardizes 60-s block means of clipped static-scale parity scores against frozen OOF
    parameters (mu_cal, sigma_cal) and tracks:
      - Alarm sums S_m^+/- (resetting with 30-block cooldown after crossing h_thresh)
      - Unreset warning sums S_{m,warn}^+/- asserting a 15-block latch W_t = 1 when > max(4.0, 0.65 * h_thresh).
    """

    def __init__(
        self,
        fs_hz: float = 1.0,
        block_sec: int = 60,
        min_valid_ratio: float = 0.50,
        scale_floor: float = 5.0,
        z_clip: float = 5.0,
        k_ref: float = 0.5,
        cooldown_blocks: int = 30,
        warn_ratio: float = 0.65,
        warn_min_thresh: float = 4.0,
        latch_blocks: int = 15,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.block_sec = int(block_sec)
        self.frames_per_block = int(round(self.fs_hz * self.block_sec))
        self.min_valid_frames = int(round(self.frames_per_block * min_valid_ratio))
        self.scale_floor = float(scale_floor)
        self.z_clip = float(z_clip)
        self.k_ref = float(k_ref)
        self.cooldown_blocks = int(cooldown_blocks)
        self.warn_ratio = float(warn_ratio)
        self.warn_min_thresh = float(warn_min_thresh)
        self.latch_blocks = int(latch_blocks)

        self.mu_cal_: float = 0.0
        self.sigma_cal_: float = 1.0
        self.h_thresh_: float = 15.0
        self.h_warn_: float = max(self.warn_min_thresh, self.warn_ratio * self.h_thresh_)
        self.calibration_info_: Dict[str, object] = {}

    def aggregate_blocks(
        self,
        residuals: np.ndarray,
        scales: np.ndarray,
        segment_ids: np.ndarray,
        block_ids: np.ndarray,
        admissible: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Aggregate clipped static-scale scores into non-overlapping 60-s blocks strictly inside segments."""
        res = np.asarray(residuals, dtype=np.float64)
        sc = np.maximum(np.asarray(scales, dtype=np.float64), self.scale_floor)
        seg = np.asarray(segment_ids, dtype=np.int64)
        blk = np.asarray(block_ids, dtype=np.int64)
        adm = np.ones(len(res), dtype=bool) if admissible is None else np.asarray(admissible, dtype=bool)
        valid = adm & np.isfinite(res) & np.isfinite(sc)

        z_clipped = np.clip(res / sc, -self.z_clip, self.z_clip)
        out_seg: List[int] = []
        out_blk: List[int] = []
        out_z: List[float] = []
        out_n: List[int] = []

        if len(res) == 0:
            return {
                "segment_id": np.empty(0, dtype=np.int64),
                "block_id": np.empty(0, dtype=np.int64),
                "z_raw": np.empty(0, dtype=np.float64),
                "n_valid": np.empty(0, dtype=np.int32),
            }

        change = np.flatnonzero(np.r_[True, (seg[1:] != seg[:-1]) | (blk[1:] != blk[:-1])])
        ends = np.r_[change[1:], len(res)]
        for s0, s1 in zip(change.tolist(), ends.tolist()):
            mv = valid[s0:s1]
            cnt = int(np.sum(mv))
            if cnt >= self.min_valid_frames:
                out_seg.append(int(seg[s0]))
                out_blk.append(int(blk[s0]))
                out_z.append(float(np.mean(z_clipped[s0:s1][mv])))
                out_n.append(cnt)

        return {
            "segment_id": np.asarray(out_seg, dtype=np.int64),
            "block_id": np.asarray(out_blk, dtype=np.int64),
            "z_raw": np.asarray(out_z, dtype=np.float64),
            "n_valid": np.asarray(out_n, dtype=np.int32),
        }

    def run_on_standardized_blocks(
        self,
        z_std: np.ndarray,
        block_id: np.ndarray,
        segment_id: np.ndarray,
        h_thresh: Optional[float] = None,
    ) -> Dict[str, object]:
        """Run resetting alarm CUSUM and unreset warning CUSUM over standardized 60-s block scores."""
        h = self.h_thresh_ if h_thresh is None else float(h_thresh)
        h_w = max(self.warn_min_thresh, self.warn_ratio * h)
        n = len(z_std)
        sp_trace = np.zeros(n, dtype=np.float64)
        sn_trace = np.zeros(n, dtype=np.float64)
        wp_trace = np.zeros(n, dtype=np.float64)
        wn_trace = np.zeros(n, dtype=np.float64)
        warn_blocks = np.zeros(n, dtype=bool)
        alarm_indices: List[int] = []

        gp = gn = 0.0
        wp = wn = 0.0
        cd = 0
        warn_rem = 0

        for i in range(n):
            if i == 0 or segment_id[i] != segment_id[i - 1] or (block_id[i] - block_id[i - 1]) > 2:
                gp = gn = 0.0
                wp = wn = 0.0
                cd = 0
                warn_rem = 0

            z = float(z_std[i])
            # Unreset warning track
            wp = max(0.0, wp + z - self.k_ref)
            wn = max(0.0, wn - z - self.k_ref)
            wp_trace[i] = wp
            wn_trace[i] = wn
            if max(wp, wn) > h_w:
                warn_rem = self.latch_blocks
            elif warn_rem > 0:
                warn_rem -= 1
            warn_blocks[i] = warn_rem > 0

            # Alarm track with post-alarm cooldown
            if cd > 0:
                cd -= 1
                gp = gn = 0.0
            else:
                gp = max(0.0, gp + z - self.k_ref)
                gn = max(0.0, gn - z - self.k_ref)
                if gp > h or gn > h:
                    alarm_indices.append(i)
                    gp = gn = 0.0
                    cd = self.cooldown_blocks
            sp_trace[i] = gp
            sn_trace[i] = gn

        return {
            "n_alarms": len(alarm_indices),
            "alarm_indices": alarm_indices,
            "s_pos": sp_trace,
            "s_neg": sn_trace,
            "s_warn_pos": wp_trace,
            "s_warn_neg": wn_trace,
            "warn_blocks": warn_blocks,
        }

    def calibrate(
        self,
        cal_blocks: Dict[str, np.ndarray],
        target_far_per_24h: float = 1.0,
        safety_factor: float = 0.85,
        h_min: float = 4.0,
        h_max: float = 300.0,
        h_step: float = 0.25,
    ) -> "ClippedBlockCUSUM":
        """Calibrate (mu_cal, sigma_cal, h_thresh) on historical OOF 60-s blocks."""
        z_arr = np.asarray(cal_blocks["z_raw"], dtype=np.float64)
        blks = np.asarray(cal_blocks["block_id"], dtype=np.int64)
        segs = np.asarray(cal_blocks["segment_id"], dtype=np.int64)
        if len(z_arr) < 10:
            raise ValueError(f"Insufficient calibration blocks ({len(z_arr)} < 10).")

        mu_c = float(np.median(z_arr))
        mad_c = float(np.median(np.abs(z_arr - mu_c)) * 1.4826)
        sd_c = max(mad_c, float(np.std(z_arr)), 0.08)
        z_cal = np.clip((z_arr - mu_c) / sd_c, -self.z_clip, self.z_clip)

        cal_days = max(len(z_arr) / (86400.0 / self.block_sec), 1e-6)
        budget = target_far_per_24h * safety_factor

        chosen_h = float(h_max)
        converged = False
        cal_alarms = 0
        for h_cand in np.arange(h_min, h_max + 1e-9, h_step, dtype=np.float64):
            res = self.run_on_standardized_blocks(z_cal, blks, segs, h_thresh=float(h_cand))
            na = int(res["n_alarms"])
            if (na / cal_days) <= budget:
                chosen_h = float(h_cand)
                cal_alarms = na
                converged = True
                break
        if not converged:
            res = self.run_on_standardized_blocks(z_cal, blks, segs, h_thresh=float(h_max))
            cal_alarms = int(res["n_alarms"])

        self.mu_cal_ = mu_c
        self.sigma_cal_ = sd_c
        self.h_thresh_ = chosen_h
        self.h_warn_ = max(self.warn_min_thresh, self.warn_ratio * chosen_h)
        self.calibration_info_ = {
            "converged": converged,
            "n_cal_blocks": int(len(z_arr)),
            "mu_cal": mu_c,
            "sigma_cal": sd_c,
            "h_thresh": chosen_h,
            "h_warn": self.h_warn_,
            "cal_alarms": cal_alarms,
            "cal_far_per_24h": round(cal_alarms / cal_days, 4),
        }
        return self

    def standardize_blocks(self, z_raw: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(z_raw, dtype=np.float64) - self.mu_cal_) / max(self.sigma_cal_, 1e-6), -self.z_clip, self.z_clip)


class SimpleJumperCTM:
    """
    Simple Jumper Conformal Test Martingale baseline (Vovk et al., 2021).
    Supports both raw-stream testing (theoretical Ville threshold M_t > 100)
    and calibrated 60-s block testing.
    """

    def __init__(
        self,
        eps_grid: Tuple[float, ...] = (0.2, 0.5, 0.8),
        jumper_rate: float = 0.05,
        cooldown_steps: int = 30,
        seed: int = 202609,
    ) -> None:
        self.eps_grid = np.asarray(eps_grid, dtype=np.float64)
        self.jumper_rate = float(jumper_rate)
        self.cooldown_steps = int(cooldown_steps)
        self.seed = int(seed)
        self.abs_cal_sorted_: np.ndarray = np.empty(0, dtype=np.float64)
        self.log_h_thresh_: float = math.log(100.0)

    def fit_reference(self, abs_cal_scores: np.ndarray) -> "SimpleJumperCTM":
        s = np.asarray(abs_cal_scores, dtype=np.float64)
        self.abs_cal_sorted_ = np.sort(s[np.isfinite(s)])
        return self

    def compute_pvalues(self, abs_query: np.ndarray) -> np.ndarray:
        n_cal = len(self.abs_cal_sorted_)
        if n_cal == 0:
            raise RuntimeError("SimpleJumperCTM.fit_reference() must be called first.")
        rng = np.random.default_rng(self.seed)
        q = np.asarray(abs_query, dtype=np.float64)
        u = rng.uniform(0.0, 1.0, size=len(q))
        idx_hi = np.searchsorted(self.abs_cal_sorted_, q, side="right")
        idx_lo = np.searchsorted(self.abs_cal_sorted_, q, side="left")
        pvals = ((n_cal - idx_hi) + u * ((idx_hi - idx_lo) + 1.0)) / (n_cal + 1.0)
        return np.clip(pvals, 1e-12, 1.0)

    def run_stream(
        self,
        abs_query: np.ndarray,
        segment_id: np.ndarray,
        step_id: Optional[np.ndarray] = None,
        max_step_gap: int = 2,
        log_h_thresh: Optional[float] = None,
    ) -> Tuple[int, List[int]]:
        pvals = self.compute_pvalues(abs_query)
        thresh = self.log_h_thresh_ if log_h_thresh is None else float(log_h_thresh)
        k_m = len(self.eps_grid)
        log_w = np.full(k_m, -math.log(k_m), dtype=np.float64)
        alarms: List[int] = []
        cd = 0

        for i in range(len(pvals)):
            gap_break = (
                step_id is not None
                and i > 0
                and (int(step_id[i]) - int(step_id[i - 1])) > max_step_gap
            )
            if i == 0 or segment_id[i] != segment_id[i - 1] or gap_break:
                log_w[:] = -math.log(k_m)
                cd = 0
            if cd > 0:
                cd -= 1
                log_w[:] = -math.log(k_m)
                continue

            max_lw = float(np.max(log_w))
            tot_w = max_lw + math.log(float(np.sum(np.exp(log_w - max_lw))))
            w_mix = (1.0 - self.jumper_rate) * np.exp(log_w - tot_w) + (self.jumper_rate / k_m)
            log_w = tot_w + np.log(w_mix) + np.log(self.eps_grid) + (self.eps_grid - 1.0) * math.log(float(pvals[i]))

            max_lw2 = float(np.max(log_w))
            log_mart = max_lw2 + math.log(float(np.sum(np.exp(log_w - max_lw2))))
            if log_mart > thresh:
                alarms.append(i)
                log_w[:] = -math.log(k_m)
                cd = self.cooldown_steps
        return len(alarms), alarms

    def calibrate_block_threshold(
        self,
        abs_cal_blocks: np.ndarray,
        segment_id: np.ndarray,
        block_id: np.ndarray,
        target_far_per_24h: float = 1.0,
        safety_factor: float = 0.85,
        grid: Optional[np.ndarray] = None,
    ) -> float:
        self.fit_reference(abs_cal_blocks)
        cand_grid = np.arange(2.0, 60.01, 0.25) if grid is None else grid
        cal_days = max(len(abs_cal_blocks) / 1440.0, 1e-6)
        budget = target_far_per_24h * safety_factor
        chosen = float(cand_grid[-1])
        for lh in cand_grid:
            na, _ = self.run_stream(abs_cal_blocks, segment_id, step_id=block_id, log_h_thresh=float(lh))
            if (na / cal_days) <= budget:
                chosen = float(lh)
                break
        self.log_h_thresh_ = chosen
        return chosen


class BlockEWMAChart:
    """Classical two-sided 60-s block EWMA control chart baseline (Lucas & Saccucci, 1990)."""

    def __init__(self, lam_ewma: float = 0.10, cooldown_blocks: int = 30) -> None:
        self.lam_ewma = float(lam_ewma)
        self.cooldown_blocks = int(cooldown_blocks)
        self.h_ewma_: float = 1.0

    def run_blocks(
        self,
        z_std: np.ndarray,
        block_id: np.ndarray,
        segment_id: np.ndarray,
        h_ewma: Optional[float] = None,
    ) -> Tuple[int, List[int]]:
        h = self.h_ewma_ if h_ewma is None else float(h_ewma)
        z_ew = 0.0
        cd = 0
        alarms: List[int] = []
        for i in range(len(z_std)):
            if i == 0 or segment_id[i] != segment_id[i - 1] or (block_id[i] - block_id[i - 1]) > 2:
                z_ew = 0.0
                cd = 0
            if cd > 0:
                cd -= 1
                z_ew = 0.0
                continue
            z_ew = (1.0 - self.lam_ewma) * z_ew + self.lam_ewma * float(z_std[i])
            if abs(z_ew) > h:
                alarms.append(i)
                z_ew = 0.0
                cd = self.cooldown_blocks
        return len(alarms), alarms

    def calibrate(
        self,
        z_cal_std: np.ndarray,
        block_id: np.ndarray,
        segment_id: np.ndarray,
        target_far_per_24h: float = 1.0,
        safety_factor: float = 0.85,
        grid: Optional[np.ndarray] = None,
    ) -> float:
        cand_grid = np.arange(0.30, 5.01, 0.05) if grid is None else grid
        cal_days = max(len(z_cal_std) / 1440.0, 1e-6)
        budget = target_far_per_24h * safety_factor
        chosen = float(cand_grid[-1])
        for h_cand in cand_grid:
            na, _ = self.run_blocks(z_cal_std, block_id, segment_id, h_ewma=float(h_cand))
            if (na / cal_days) <= budget:
                chosen = float(h_cand)
                break
        self.h_ewma_ = chosen
        return chosen
