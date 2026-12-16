"""
Unified Four-State Decoupled Virtual Sensor Runtime (Fig. 1, Zone III).

States:
  - S1 (HEALTHY): Channel A updates slow bias b_t and Projected Bounded ACI alpha_{t,r} via O(1) LUT;
                  Channel B monitors 3-s gross-fault trip and 60-s Clipped Block CUSUM.
  - S2 (PRE_WARNING_LATCH): Unreset warning sum S_{m,warn}^+/- > max(4.0, 0.65 * h) freezes (b_t, alpha_{t,r})
                            for 15 blocks ahead of full alarm confirmation.
  - S3 (PARITY_ALARM): Fast 3-s trip or 60-s block CUSUM crossing h raises operator verification alarm.
  - S4 (OUTAGE_TAKEOVER): Hardware/telemetry loss engages Exponential-Decay Outage Fallback + fixed OOF CQR.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import List, Optional

import numpy as np

from .conformal_lut import PregriddedQuantileLUT, ProjectedBoundedACI, SlowBiasEWMA
from .detectors import ClippedBlockCUSUM, FastGrossFaultTrip
from .outage import ExponentialDecayOutageFallback


class SensorState(IntEnum):
    S1_HEALTHY = 1
    S2_PRE_WARNING_LATCH = 2
    S3_PARITY_ALARM = 3
    S4_OUTAGE_TAKEOVER = 4


@dataclass
class StepOutput:
    state: SensorState
    y_ref: float
    low: float
    high: float
    bias: float
    alpha_t: float
    fast_trip: bool
    block_alarm: bool
    warn_latched: bool


class DecoupledVirtualSensorRuntime:
    """Single-step causal supervisory runtime for real-time edge IPC execution."""

    def __init__(
        self,
        lut: PregriddedQuantileLUT,
        cusum: ClippedBlockCUSUM,
        fs_hz: float = 1.0,
        alpha_target: float = 0.10,
        gamma: float = 0.002,
        scale_floor: float = 5.0,
        bias_half_life_sec: float = 14400.0,
        outage_tau_decay_sec: Optional[float] = 86400.0,
        init_bias: float = 0.0,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.dt_sec = 1.0 / self.fs_hz
        self.scale_floor = float(scale_floor)
        self.lut = lut
        self.cusum = cusum

        self.bias_tracker = SlowBiasEWMA(
            half_life_sec=bias_half_life_sec,
            dt_sec=self.dt_sec,
            scale_floor=scale_floor,
            init_bias=init_bias,
        )
        self.aci = ProjectedBoundedACI(lut=lut, alpha_target=alpha_target, gamma=gamma, use_lut=True)
        self.fast_trip = FastGrossFaultTrip(fs_hz=fs_hz, scale_floor=scale_floor)
        self.outage = ExponentialDecayOutageFallback(
            lut=lut,
            alpha_target=alpha_target,
            tau_decay_sec=outage_tau_decay_sec,
            dt_sec=self.dt_sec,
        )

        # Online 60-s block accumulator state
        self._cur_block_id: int = -1
        self._cur_seg_id: int = -1
        self._prev_valid_block_id: int = -999999
        self._z_buf: List[float] = []
        self._gp: float = 0.0
        self._gn: float = 0.0
        self._wp: float = 0.0
        self._wn: float = 0.0
        self._cd_blocks: int = 0
        self._warn_rem_blocks: int = 0
        self._in_outage: bool = False

    def reset(self) -> None:
        self.bias_tracker.reset()
        self.aci.reset()
        self.fast_trip.reset()
        self.outage.reset()
        self._cur_block_id = -1
        self._cur_seg_id = -1
        self._prev_valid_block_id = -999999
        self._z_buf.clear()
        self._gp = self._gn = 0.0
        self._wp = self._wn = 0.0
        self._cd_blocks = 0
        self._warn_rem_blocks = 0
        self._in_outage = False

    def _close_block(self) -> bool:
        """Close the previous 60-s block and return True if Channel B CUSUM crossed h."""
        alarm_fired = False
        if len(self._z_buf) >= self.cusum.min_valid_frames:
            if self._prev_valid_block_id >= 0 and (self._cur_block_id - self._prev_valid_block_id) > 2:
                self._gp = self._gn = 0.0
                self._wp = self._wn = 0.0
                self._cd_blocks = 0
                self._warn_rem_blocks = 0

            z_raw = float(sum(self._z_buf) / len(self._z_buf))
            z_std = max(
                -self.cusum.z_clip,
                min(self.cusum.z_clip, (z_raw - self.cusum.mu_cal_) / max(self.cusum.sigma_cal_, 1e-6)),
            )
            self._wp = max(0.0, self._wp + z_std - self.cusum.k_ref)
            self._wn = max(0.0, self._wn - z_std - self.cusum.k_ref)
            if max(self._wp, self._wn) > self.cusum.h_warn_:
                self._warn_rem_blocks = self.cusum.latch_blocks
            elif self._warn_rem_blocks > 0:
                self._warn_rem_blocks -= 1

            if self._cd_blocks > 0:
                self._cd_blocks -= 1
                self._gp = self._gn = 0.0
            else:
                self._gp = max(0.0, self._gp + z_std - self.cusum.k_ref)
                self._gn = max(0.0, self._gn - z_std - self.cusum.k_ref)
                if self._gp > self.cusum.h_thresh_ or self._gn > self.cusum.h_thresh_:
                    alarm_fired = True
                    self._gp = self._gn = 0.0
                    self._cd_blocks = self.cusum.cooldown_blocks
            self._prev_valid_block_id = self._cur_block_id
        self._z_buf.clear()
        return alarm_fired

    def step(
        self,
        y_meas: float,
        y_hat: float,
        q_lo: float,
        q_hi: float,
        scale: float,
        regime_id: int,
        block_id: int,
        segment_id: int = 0,
        admissible: bool = True,
        sensor_outage: bool = False,
    ) -> StepOutput:
        """Execute one causal online step (predict first, then update internal states)."""
        block_alarm = False
        if segment_id != self._cur_seg_id:
            if self._cur_seg_id >= 0:
                block_alarm = self._close_block()
            self._cur_seg_id = segment_id
            self._cur_block_id = block_id
            self._gp = self._gn = 0.0
            self._wp = self._wn = 0.0
            self._cd_blocks = 0
            self._warn_rem_blocks = 0
            self._prev_valid_block_id = -999999
            self.fast_trip.reset()
        elif block_id != self._cur_block_id:
            if self._cur_block_id >= 0:
                block_alarm = self._close_block()
            self._cur_block_id = block_id

        # State S4: Physical telemetry loss / operator-confirmed outage takeover
        if sensor_outage or (not math.isfinite(y_meas)):
            if not self._in_outage:
                use_rb = self._warn_rem_blocks > 0
                self.outage.engage(self.bias_tracker.bias, use_rollback=use_rb)
                self._in_outage = True
            y_out, lo_out, hi_out, b_dec = self.outage.step(y_hat, q_lo, q_hi, scale, regime_id=regime_id)
            return StepOutput(
                state=SensorState.S4_OUTAGE_TAKEOVER,
                y_ref=y_out,
                low=lo_out,
                high=hi_out,
                bias=b_dec,
                alpha_t=float(self.aci.alphas[min(max(regime_id, 0), self.lut.n_regimes - 1)]),
                fast_trip=False,
                block_alarm=block_alarm,
                warn_latched=self._warn_rem_blocks > 0,
            )

        self._in_outage = False
        warn_latched = self._warn_rem_blocks > 0

        # Channel A: Slow bias + O(1) LUT Projected Bounded ACI
        b_t, e_t, _ = self.bias_tracker.step(y_meas, y_hat, scale, admissible=admissible, warn_latched=warn_latched)
        self.outage.record_healthy_bias(b_t)
        lo_t, hi_t, alpha_t = self.aci.step(
            y_meas, q_lo, q_hi, scale, bias=b_t, regime_id=regime_id, admissible=admissible, warn_latched=warn_latched
        )

        # Channel B: Decoupled fast 3-s gross-fault trip + 60-s block CUSUM accumulation
        fast_tripped = self.fast_trip.step(e_t, scale, admissible=admissible)
        if admissible and math.isfinite(e_t):
            s_safe = max(float(scale), self.scale_floor)
            self._z_buf.append(max(-self.cusum.z_clip, min(self.cusum.z_clip, e_t / s_safe)))

        if fast_tripped or block_alarm:
            state = SensorState.S3_PARITY_ALARM
        elif warn_latched:
            state = SensorState.S2_PRE_WARNING_LATCH
        else:
            state = SensorState.S1_HEALTHY

        return StepOutput(
            state=state,
            y_ref=float(y_hat + b_t),
            low=lo_t,
            high=hi_t,
            bias=b_t,
            alpha_t=alpha_t,
            fast_trip=fast_tripped,
            block_alarm=block_alarm,
            warn_latched=warn_latched,
        )
