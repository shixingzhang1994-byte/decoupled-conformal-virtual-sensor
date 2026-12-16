# Decoupled Conformal Virtual Sensor

Official open-source Python implementation accompanying the manuscript:

> **Analytical-Redundancy Virtual Sensing, Bounded Conformal Adaptation, and Decoupled Drift Monitoring for Drilling Weight Indicators**  
> Shixing Zhang\*, Pengchong Wei, Pangfei Zhang, Xingjun Yu, Lei Luo, and Xiaojun Zhou  
> *CNPC National Oil and Gas Drilling Equipment Engineering Technology Research Center Co., Ltd., Xi'an, China*  
> Submitted to *IEEE Transactions on Instrumentation and Measurement*

---

## Overview

Industrial analytical-redundancy virtual instruments must simultaneously perform **zero-label estimation**, **distribution-free uncertainty calibration**, **low-false-alarm progressive drift monitoring**, and **multi-hour sensor-outage takeover** inside a single causal loop. Naively coupling these duties introduces three closed-loop antagonisms:

1. **Coverage-Tracking vs. Drift-Visibility Antagonism (Fault Swallowing):** Unconstrained online conformal controllers (unbounded ACI and score-space Conformal PID) expand prediction intervals under progressive sensor ramps until roughly 90% of drifted readings are swallowed, blinding detectors normalized by live interval width.
2. **Baseline Re-Anchoring vs. Ramp-Identifiability Trade-Off:** Fast online bias tracking removes diurnal thermal zero drift but absorbs incipient sensor ramps before sequential alarms can trigger.
3. **Local Adaptation vs. Multi-Hour Outage Coverage:** Freezing online-adapted miscoverage levels at sensor loss locks tranquil-regime narrow widths into multi-hour regime transitions.

This repository provides a clean, lightweight, pure-CPU implementation of the proposed **Decoupled Supervisory Virtual Sensor Architecture**:

- **Constrained Physical Front-End (`src/greybox.py`):** 27-DOF constrained `ConstrainedFIRGreyBox` (convex 7-tap FIR torque-lag kernel + 3-layer smooth drum wrap radius + 6 directional/hysteresis branches) for hoisting systems, and 17-parameter `ThermalFilterBankGreyBox` (3 learnable time constants + 13 ridge filter slopes + intercept) for electric-drive thermal estimation.
- **Boosted Residual & Quantile Trees (`src/hybrid_hgb.py`):** `HybridHGBSensor` combining physical front-ends with point (MSE) and conditional `0.05/0.95` quantile histogram gradient-boosted trees (`HistGradientBoostingRegressor`).
- **Channel A — Slow Bias & Projected Bounded ACI (`src/conformal_lut.py`):** Slow EWMA bias tracker (`SlowBiasEWMA`), `11.5-KB` $O(1)$ pre-gridded quantile lookup table (`PregriddedQuantileLUT`, 6 regimes $\times$ 246 discrete $\alpha$-grid points), rank-safe `ProjectedBoundedACI` (Proposition 1), plus matched-$\gamma$ `UnboundedACI` and `ConformalPIDController` comparators.
- **Channel B — Decoupled Two-Timescale Parity Detection (`src/detectors.py`):** Fast `3-s` gross-fault trip (`FastGrossFaultTrip`), frozen-scale `60-s` `ClippedBlockCUSUM` with unreset `0.65h` pre-warning latch and Proposition 2 ramp-bound helpers, plus `SimpleJumperCTM` and `BlockEWMAChart` comparators.
- **State S4 — Exponential-Decay Outage Takeover (`src/outage.py`):** `ExponentialDecayOutageFallback` implementing $b_{t|t_f} = b_{t_f} e^{-(t - t_f)/\tau_d}$ paired with fixed debiased OOF CQR intervals and a causal 30-min ring-buffer rollback.
- **Unified Four-State Edge Runtime (`src/runtime.py`):** `DecoupledVirtualSensorRuntime` (`S1: Healthy`, `S2: Pre-Warning Latch`, `S3: Parity Alarm`, `S4: Outage Takeover`) achieving ~1 ms single-core CPU step latency.

---

## Repository Structure

```text
decoupled-conformal-virtual-sensor/
├── src/
│   ├── __init__.py
│   ├── greybox.py          # ConstrainedFIRGreyBox (27 DOF) & ThermalFilterBankGreyBox (17p)
│   ├── hybrid_hgb.py       # HybridHGBSensor (point MSE + 0.05/0.95 conditional quantiles)
│   ├── conformal_lut.py    # 11.5-KB O(1) LUT, ProjectedBoundedACI, UnboundedACI, Conformal PID, SlowBiasEWMA
│   ├── detectors.py        # Fast 3-s Trip, 60-s ClippedBlockCUSUM + 0.65h Latch, SimpleJumperCTM, BlockEWMA
│   ├── outage.py           # ExponentialDecayOutageFallback + 30-min ring-buffer rollback
│   └── runtime.py          # Unified 4-state causal edge IPC runtime
├── examples/
│   └── demo_synthetic_hoist.py       # Zero-dependency 10-s synthetic N=12 hoist end-to-end demo & CPU benchmark
├── benchmarks/
│   └── reproduce_paderborn_pmsm.py   # Public Paderborn PMSM Table III & Table VII reproduction script
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

Python 3.10+ on CPU is sufficient (no GPU required):

```bash
git clone https://github.com/shixingzhang1994-byte/decoupled-conformal-virtual-sensor.git
cd decoupled-conformal-virtual-sensor
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 10-Second Quickstart (Zero External Data)

Run the self-contained synthetic $N=12$ drilling hoist simulation and single-core CPU latency benchmark:

```bash
python examples/demo_synthetic_hoist.py
```

The script verifies:
1. Recovery of the 2-s hydraulic pickup lag via the constrained 7-tap FIR kernel and residual MAE reduction via `HybridHGBSensor`;
2. `11.5-KB` $O(1)$ pre-gridded quantile LUT construction and decoupled `60-s` Clipped Block CUSUM calibration;
3. Progressive `+15%/h` ramp drift swallowing comparison (`UnboundedACI` vs. `ConformalPIDController` vs. `Latch-Gated ProjectedBoundedACI` + `0.65h` pre-warning latch) and fast `3-s` trip on a `+40%` scale step;
4. Multi-hour outage takeover (`Causal ZOH` vs. `ExponentialDecayOutageFallback` + fixed OOF CQR vs. frozen narrow ACI);
5. Single-thread edge CPU step latency (`ms/step`).

---

## Reproducing the Public Paderborn PMSM Benchmark (Table III & Table VII)

1. Download the public Paderborn University PMSM rotor-temperature dataset (`measures_v2.csv`, 2.0 Hz, 69 sessions) from Kaggle:
   - **Dataset:** *Electric Motor Temperature* (Kirchgässner et al.)
   - **DOI:** `10.34740/KAGGLE/DSV/2161054`
   - **URL:** https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature

2. Run the standalone reproduction script (uses strictly the 7 drive-side electrical/cooling channels `[i_d, i_q, u_d, u_q, motor_speed, coolant, ambient]` with zero stator/rotor thermocouple or torque leakage):

```bash
python benchmarks/reproduce_paderborn_pmsm.py \
  --csv-path /path/to/measures_v2.csv \
  --benchmark-cpu \
  --output-json pmsm_reproduction_summary.json
```

For a rapid smoke test using the 11 held-out calibration sessions instead of full 5-fold session-disjoint Profile-OOF cross-fitting, add `--skip-oof`.

---

## Data Availability

- The **Paderborn PMSM dataset** (`measures_v2.csv`) is publicly available on Kaggle under DOI `10.34740/KAGGLE/DSV/2161054`.
- Proprietary CNPC field drilling-rig PLC logs are excluded from this repository and are available from the corresponding author (`shixingzhang1994@gmail.com`) upon reasonable request.

---

## Citation

If you find this framework useful in your research, please cite:

```bibtex
@article{zhang2026decoupled,
  author  = {Zhang, Shixing and Wei, Pengchong and Zhang, Pangfei and Yu, Xingjun and Luo, Lei and Zhou, Xiaojun},
  title   = {Analytical-Redundancy Virtual Sensing, Bounded Conformal Adaptation, and Decoupled Drift Monitoring for Drilling Weight Indicators},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2026},
  note    = {Submitted; code available at \url{https://github.com/shixingzhang1994-byte/decoupled-conformal-virtual-sensor}}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
