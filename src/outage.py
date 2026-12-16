"""
State S4: Exponential-Decay Outage Takeover and Fixed Debiased OOF CQR Fallback (Eq. (8)).

Upon physical sensor loss at t_f:
  y_out(t | t_f) = y_hat(t) + b_{t_f} * exp(-(t - t_f) / tau_d)
  C_out(t | t_f) = [q_lo(t) + b_{t|t_f} - Q_{1-alpha*}^{OOF} * s(t),
                    q_hi(t) + b_{t|t_f} + Q_{1-alpha*}^{OOF} * s(t)]

Matching tau_d to offset persistence unifies persistent hydraulic zero shifts (tau_d >= 24 h or inf)
with mean-reverting motor thermal residuals (tau_d = 15-30 min). Includes a 30-min causal ring-buffer
rollback option if an outage follows suspected pre-alarm sensor drift.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Deque, Optional, Tuple

import numpy as np

from .conformal_lut import PregriddedQuantileLUT


class ExponentialDecayOutageFallback:
    """Causal outage takeover controller with exponential bias decay and ring-buffer rollback."""

    def __init__(
        self,
        lut: PregriddedQuantileLUT,
        alpha_target: float = 0.10,
        tau_decay_sec: Optional[float] = 86400.0,
        rollback_horizon_sec: float = 1800.0,
        dt_sec: float = 1.0,
    ) -> None:
        self.lut = lut
        self.alpha_target = float(alpha_target)
        self.tau_decay_sec = None if (tau_decay_sec is None or math.isinf(tau_decay_sec)) else float(tau_decay_sec)
        self.dt_sec = float(dt_sec)
        self.ring_len = max(1, int(round(rollback_horizon_sec / max(self.dt_sec, 1e-6))))
        self._bias_ring: Deque[float] = deque(maxlen=self.ring_len)
        self._active: bool = False
        self._anchor_bias: float = 0.0
        self._elapsed_sec: float = 0.0

    def reset(self) -> None:
        self._bias_ring.clear()
        self._active = False
        self._anchor_bias = 0.0
        self._elapsed_sec = 0.0

    def record_healthy_bias(self, bias_val: float) -> None:
        """Push current healthy slow-bias value into the causal 30-min rollback ring buffer."""
        self._bias_ring.append(float(bias_val))

    def engage(self, current_bias: float, use_rollback: bool = False) -> float:
        """Enter State S4 outage takeover, optionally rolling back b_{t_f} by 30 min."""
        if use_rollback and len(self._bias_ring) > 0:
            self._anchor_bias = float(self._bias_ring[0])
        else:
            self._anchor_bias = float(current_bias)
        self._active = True
        self._elapsed_sec = 0.0
        return self._anchor_bias

    def step(
        self,
        y_hat: float,
        q_lo: float,
        q_hi: float,
        scale: float,
        regime_id: int = 0,
        elapsed_sec: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Return (y_out, lo_out, hi_out, b_decayed) using fixed debiased OOF CQR half-widths."""
        dt = self._elapsed_sec if elapsed_sec is None else float(elapsed_sec)
        if self.tau_decay_sec is None:
            b_dec = self._anchor_bias
        else:
            b_dec = self._anchor_bias * math.exp(-dt / max(self.tau_decay_sec, 1e-6))

        q_fix = self.lut.fixed_quantile(regime_id, self.alpha_target)
        y_out = float(y_hat + b_dec)
        lo_out = float(q_lo + b_dec - q_fix * scale)
        hi_out = float(q_hi + b_dec + q_fix * scale)
        if elapsed_sec is None:
            self._elapsed_sec += self.dt_sec
        return y_out, lo_out, hi_out, b_dec

    def evaluate_episode(
        self,
        elapsed_sec: np.ndarray,
        y_hat: np.ndarray,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        scale: np.ndarray,
        b_anchor: float,
        regimes: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized evaluation of Eq. (8) over an entire outage horizon."""
        el = np.asarray(elapsed_sec, dtype=np.float64)
        if self.tau_decay_sec is None:
            b_vec = np.full(len(el), float(b_anchor), dtype=np.float64)
        else:
            b_vec = float(b_anchor) * np.exp(-el / max(self.tau_decay_sec, 1e-6))

        if regimes is None:
            q_vec = np.full(len(el), self.lut.fixed_quantile(0, self.alpha_target), dtype=np.float64)
        else:
            q_vec = np.array([self.lut.fixed_quantile(int(r), self.alpha_target) for r in regimes], dtype=np.float64)

        y_out = np.asarray(y_hat, dtype=np.float64) + b_vec
        lo_out = np.asarray(q_lo, dtype=np.float64) + b_vec - q_vec * np.asarray(scale, dtype=np.float64)
        hi_out = np.asarray(q_hi, dtype=np.float64) + b_vec + q_vec * np.asarray(scale, dtype=np.float64)
        return y_out, lo_out, hi_out
