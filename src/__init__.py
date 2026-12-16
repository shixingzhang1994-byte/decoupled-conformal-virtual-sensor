"""
Decoupled Conformal Virtual Sensor Framework.

Reference implementation accompanying:
  S. Zhang, P. Wei, P. Zhang, X. Yu, L. Luo, and X. Zhou,
  "Analytical-Redundancy Virtual Sensing, Bounded Conformal Adaptation,
  and Decoupled Drift Monitoring for Drilling Weight Indicators,"
  IEEE Transactions on Instrumentation and Measurement (submitted).
"""

from .conformal_lut import (
    ConformalPIDController,
    PregriddedQuantileLUT,
    ProjectedBoundedACI,
    SlowBiasEWMA,
    UnboundedACI,
    finite_conformal_quantile,
    interval_score,
)
from .detectors import (
    BlockEWMAChart,
    ClippedBlockCUSUM,
    FastGrossFaultTrip,
    SimpleJumperCTM,
    proposition2_ramp_bounds,
)
from .greybox import (
    ConstrainedFIRGreyBox,
    ThermalFilterBankGreyBox,
    causal_ewma_per_segment,
)
from .hybrid_hgb import HybridHGBSensor
from .outage import ExponentialDecayOutageFallback
from .runtime import DecoupledVirtualSensorRuntime, SensorState

__all__ = [
    "BlockEWMAChart",
    "ClippedBlockCUSUM",
    "ConformalPIDController",
    "ConstrainedFIRGreyBox",
    "DecoupledVirtualSensorRuntime",
    "ExponentialDecayOutageFallback",
    "FastGrossFaultTrip",
    "HybridHGBSensor",
    "PregriddedQuantileLUT",
    "ProjectedBoundedACI",
    "SensorState",
    "SimpleJumperCTM",
    "SlowBiasEWMA",
    "ThermalFilterBankGreyBox",
    "UnboundedACI",
    "causal_ewma_per_segment",
    "finite_conformal_quantile",
    "interval_score",
    "proposition2_ramp_bounds",
]
