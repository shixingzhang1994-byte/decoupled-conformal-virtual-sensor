#!/usr/bin/env python3
"""
Standalone Reproduction Benchmark for the Public Paderborn University PMSM Rotor-Temperature Dataset
(Kirchgassner et al., Kaggle DOI: 10.34740/KAGGLE/DSV/2161054, `measures_v2.csv`, 2.0 Hz).

Reproduces Table III (PMSM 1-core CPU latency) and Table VII (Panels A, B, and C) strictly from
drive-side electrical and cooling channels: [i_d, i_q, u_d, u_q, motor_speed, coolant, ambient]
with zero stator/rotor thermocouple inputs and zero current-induced torque leakage.

Usage:
    python benchmarks/reproduce_paderborn_pmsm.py --csv-path /path/to/measures_v2.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.conformal_lut import (
    ConformalPIDController,
    PregriddedQuantileLUT,
    ProjectedBoundedACI,
    SlowBiasEWMA,
    UnboundedACI,
    interval_score,
)
from src.detectors import BlockEWMAChart, ClippedBlockCUSUM, SimpleJumperCTM
from src.greybox import (
    ThermalFilterBankGreyBox,
    causal_ewma_per_segment,
    compute_segment_slices,
)
from src.hybrid_hgb import DEFAULT_PMSM_HGB_CONFIG, HybridHGBSensor
from src.outage import ExponentialDecayOutageFallback

DT_SEC = 0.5
FS_HZ = 2.0
FRAMES_PER_MIN = 120
FRAMES_PER_2H = 14_400
SCALE_FLOOR_DEGC = 0.50
FULL_SCALE_DEGC = 100.0
ALLOWED_DRIVE_COLS = ["i_d", "i_q", "u_d", "u_q", "motor_speed", "coolant", "ambient"]
FORBIDDEN_COLS = ["pm", "torque", "stator_winding", "stator_tooth", "stator_yoke"]
CANONICAL_4_TEST_PROFILES = [60, 62, 65, 72]
CANONICAL_2_TEST_PROFILES = [65, 72]
FIXED_EWMA_TAUS_SEC = (30.0, 180.0, 900.0, 2700.0)


def build_profile_split(df: pd.DataFrame, n_oof_folds: int = 5) -> Dict[str, object]:
    """Deterministic 43/11/15 session-disjoint partition matching Table VII."""
    all_pids = sorted(int(x) for x in df["profile_id"].unique())
    lit_set = set(CANONICAL_4_TEST_PROFILES)
    if not lit_set.issubset(set(all_pids)):
        raise ValueError("Expected canonical Paderborn test sessions {60, 62, 65, 72} in measures_v2.csv.")

    rem = [p for p in all_pids if p not in lit_set]
    extra_test = [p for idx, p in enumerate(rem) if idx % 6 == 3]
    cal_ids = sorted(p for idx, p in enumerate(rem) if idx % 6 == 1)
    test_ids = sorted(list(lit_set) + extra_test)
    used = set(test_ids) | set(cal_ids)
    train_ids = sorted(p for p in all_pids if p not in used)
    oof_fold_map = {pid: int(idx % n_oof_folds) for idx, pid in enumerate(train_ids)}
    return {
        "train_profiles": train_ids,
        "cal_profiles": cal_ids,
        "test_profiles": test_ids,
        "oof_fold_map": oof_fold_map,
    }


def build_pmsm_40_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
    """Build strictly causal 40-feature matrix solely from ALLOWED_DRIVE_COLS."""
    missing = [c for c in ["profile_id"] + ALLOWED_DRIVE_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in CSV: {missing}")

    pids = df["profile_id"].to_numpy(dtype=np.int32)
    seg_starts, seg_ends, ages = compute_segment_slices(pids)
    elapsed_sec = ages.astype(np.float64) * DT_SEC

    i_d = df["i_d"].to_numpy(dtype=np.float64)
    i_q = df["i_q"].to_numpy(dtype=np.float64)
    u_d = df["u_d"].to_numpy(dtype=np.float64)
    u_q = df["u_q"].to_numpy(dtype=np.float64)
    spd = df["motor_speed"].to_numpy(dtype=np.float64)
    cool = df["coolant"].to_numpy(dtype=np.float64)
    amb = df["ambient"].to_numpy(dtype=np.float64)

    i_sq = (i_d * i_d + i_q * i_q) * 1e-4
    i_mag = np.sqrt(np.maximum(i_d * i_d + i_q * i_q, 0.0)) * 1e-2
    u_mag = np.sqrt(np.maximum(u_d * u_d + u_q * u_q, 0.0)) * 1e-2
    p_elec = (u_d * i_d + u_q * i_q) * 1e-4
    q_elec = (u_q * i_d - u_d * i_q) * 1e-4
    abs_spd = np.abs(spd) * 1e-3
    spd_sq = abs_spd * abs_spd
    id_iq = (i_d * i_q) * 1e-4
    cool_minus_amb = cool - amb
    log_elapsed_min = np.log1p(elapsed_sec / 60.0)

    is_start = ages == 0
    di_sq = np.r_[0.0, np.diff(i_sq)]
    di_sq[is_start] = 0.0
    dspd = np.r_[0.0, np.diff(abs_spd)]
    dspd[is_start] = 0.0
    dcool = np.r_[0.0, np.diff(cool)]
    dcool[is_start] = 0.0

    feat_dict: Dict[str, np.ndarray] = {
        "f_id": i_d,
        "f_iq": i_q,
        "f_ud": u_d,
        "f_uq": u_q,
        "f_motor_speed": spd * 1e-3,
        "f_coolant": cool,
        "f_ambient": amb,
        "f_i_sq": i_sq,
        "f_i_mag": i_mag,
        "f_u_mag": u_mag,
        "f_p_elec": p_elec,
        "f_q_elec": q_elec,
        "f_abs_speed": abs_spd,
        "f_speed_sq": spd_sq,
        "f_id_iq": id_iq,
        "f_cool_minus_amb": cool_minus_amb,
        "f_log_elapsed_min": log_elapsed_min,
        "f_di_sq": di_sq,
        "f_dspeed": dspd,
        "f_dcoolant": dcool,
    }
    for tau in FIXED_EWMA_TAUS_SEC:
        tag = f"{int(tau)}s"
        feat_dict[f"f_ewma_isq_{tag}"] = causal_ewma_per_segment(i_sq, seg_starts, seg_ends, tau, DT_SEC, "zero")
        feat_dict[f"f_ewma_spdsq_{tag}"] = causal_ewma_per_segment(spd_sq, seg_starts, seg_ends, tau, DT_SEC, "zero")
        feat_dict[f"f_ewma_pelec_{tag}"] = causal_ewma_per_segment(p_elec, seg_starts, seg_ends, tau, DT_SEC, "zero")
        feat_dict[f"f_ewma_imag_{tag}"] = causal_ewma_per_segment(i_mag, seg_starts, seg_ends, tau, DT_SEC, "zero")
    for tau in (180.0, 900.0, 2700.0):
        tag = f"{int(tau)}s"
        feat_dict[f"f_ewma_cool_{tag}"] = causal_ewma_per_segment(cool, seg_starts, seg_ends, tau, DT_SEC, "first")
    feat_dict["f_ewma_amb_900s"] = causal_ewma_per_segment(amb, seg_starts, seg_ends, 900.0, DT_SEC, "first")

    fnames = list(feat_dict.keys())
    for fn in fnames:
        for bad in FORBIDDEN_COLS:
            if bad in fn.lower():
                raise AssertionError(f"Leakage guard blocked forbidden token {bad!r} in feature {fn!r}")

    X = np.column_stack([feat_dict[k].astype(np.float32) for k in fnames])
    blk_ids = (ages // FRAMES_PER_MIN).astype(np.int64)
    return X, fnames, ages, blk_ids


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_true - y_pred
    ae = np.abs(err)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "mae_degc": round(float(np.mean(ae)), 3),
        "mae_pct_fs": round(float(np.mean(ae) / FULL_SCALE_DEGC * 100.0), 2),
        "rmse_degc": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "p95_abs_err_degc": round(float(np.quantile(ae, 0.95)), 2),
        "p99_abs_err_degc": round(float(np.quantile(ae, 0.99)), 2),
        "r2": round(1.0 - ss_res / max(ss_tot, 1e-12), 4),
    }


def extract_clean_2h_windows(
    pids: np.ndarray,
    ages: np.ndarray,
    blk_ids: np.ndarray,
    res_hlth: np.ndarray,
    scale_hlth: np.ndarray,
    cusum: ClippedBlockCUSUM,
) -> List[Tuple[int, int, int]]:
    """Extract non-overlapping 2-h (14,400-frame) clean windows inside test profiles."""
    blks = cusum.aggregate_blocks(res_hlth, scale_hlth, pids, blk_ids)
    z_std = cusum.standardize_blocks(blks["z_raw"])
    wins: List[Tuple[int, int, int]] = []
    for pid in sorted(int(p) for p in np.unique(blks["segment_id"])):
        mp = blks["segment_id"] == pid
        b_p = blks["block_id"][mp]
        z_p = z_std[mp]
        s_p = blks["segment_id"][mp]
        i = 0
        while i + 120 <= len(b_p):
            if (b_p[i + 119] - b_p[i]) == 119:
                chk = cusum.run_on_standardized_blocks(z_p[i : i + 120], b_p[i : i + 120], s_p[i : i + 120])
                if int(chk["n_alarms"]) == 0:
                    f0 = int(b_p[i]) * FRAMES_PER_MIN
                    f1 = (int(b_p[i + 119]) + 1) * FRAMES_PER_MIN
                    wins.append((pid, f0, f1))
                i += 120
            else:
                i += 1
    return wins


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the Paderborn PMSM companion benchmark (Table III & Table VII) "
            "from public Kaggle measures_v2.csv using drive-side electrical/cooling channels only."
        )
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        required=True,
        help="Path to the public Kaggle Paderborn PMSM measures_v2.csv file.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full JSON summary of Panels A, B, C, and CPU latency.",
    )
    parser.add_argument(
        "--skip-oof",
        action="store_true",
        help="Fast smoke mode: calibrate on the 11 held-out calibration sessions instead of 5-fold Profile-OOF.",
    )
    parser.add_argument(
        "--benchmark-cpu",
        action="store_true",
        help="Run single-sample CPU step latency profiling over 1,000 test frames.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {args.csv_path}\n"
            "Download measures_v2.csv from Kaggle (DOI: 10.34740/KAGGLE/DSV/2161054) and pass --csv-path."
        )

    t0 = time.perf_counter()
    print(f"Loading Paderborn PMSM dataset from {args.csv_path} ...")
    req_cols = ["profile_id", "pm"] + ALLOWED_DRIVE_COLS
    df = pd.read_csv(args.csv_path, usecols=req_cols)
    split = build_profile_split(df, n_oof_folds=5)
    X_all, _, ages_all, blk_all = build_pmsm_40_features(df)
    y_all = df["pm"].to_numpy(dtype=np.float64)
    pids_all = df["profile_id"].to_numpy(dtype=np.int32)

    m_tr = np.isin(pids_all, split["train_profiles"])
    m_cal = np.isin(pids_all, split["cal_profiles"])
    m_te = np.isin(pids_all, split["test_profiles"])
    print(
        f"Split: {len(split['train_profiles'])} train / {len(split['cal_profiles'])} cal / "
        f"{len(split['test_profiles'])} test sessions ({int(np.sum(m_te)):,} test frames)."
    )

    def _fit_gb(mask: np.ndarray) -> ThermalFilterBankGreyBox:
        return ThermalFilterBankGreyBox(dt_sec=DT_SEC).fit(
            pids_all[mask],
            df["i_d"].to_numpy()[mask],
            df["i_q"].to_numpy()[mask],
            df["u_d"].to_numpy()[mask],
            df["u_q"].to_numpy()[mask],
            df["motor_speed"].to_numpy()[mask],
            df["coolant"].to_numpy()[mask],
            df["ambient"].to_numpy()[mask],
            y_all[mask],
        )

    def _pred_gb(gb: ThermalFilterBankGreyBox, mask: np.ndarray) -> np.ndarray:
        return gb.predict(
            pids_all[mask],
            df["i_d"].to_numpy()[mask],
            df["i_q"].to_numpy()[mask],
            df["u_d"].to_numpy()[mask],
            df["u_q"].to_numpy()[mask],
            df["motor_speed"].to_numpy()[mask],
            df["coolant"].to_numpy()[mask],
            df["ambient"].to_numpy()[mask],
        )

    # Panel A: Point generalization (17-param Thermal Filter Bank, Direct-HGB, Hybrid-HGB)
    gb_full = _fit_gb(m_tr)
    p_gb_tr = _pred_gb(gb_full, m_tr)
    p_gb_te = _pred_gb(gb_full, m_te)

    direct_hgb = HybridHGBSensor(DEFAULT_PMSM_HGB_CONFIG, is_residual=False, fit_quantiles=False).fit(X_all[m_tr], y_all[m_tr])
    hybrid_hgb = HybridHGBSensor(DEFAULT_PMSM_HGB_CONFIG, is_residual=True, fit_quantiles=True, scale_floor=SCALE_FLOOR_DEGC).fit(
        X_all[m_tr], y_all[m_tr], y_phys=p_gb_tr
    )

    p_dir_te = direct_hgb.predict(X_all[m_te])["y_hat"]
    p_hyb_te = hybrid_hgb.predict(X_all[m_te], y_phys=p_gb_te)

    y_te = y_all[m_te]
    pids_te = pids_all[m_te]
    ages_te = ages_all[m_te]
    blk_te = blk_all[m_te]
    m4 = np.isin(pids_te, CANONICAL_4_TEST_PROFILES)
    m2 = np.isin(pids_te, CANONICAL_2_TEST_PROFILES)

    panel_a = {
        "Thermal_Filter_Bank_17p": point_metrics(y_te, p_gb_te),
        "Direct_HGB_40f": point_metrics(y_te, p_dir_te),
        "Hybrid_HGB_Proposed": {
            **point_metrics(y_te, p_hyb_te["y_hat"]),
            "canonical_4_profiles_mae_degc": round(float(np.mean(np.abs(y_te[m4] - p_hyb_te["y_hat"][m4]))), 3),
            "canonical_2_profiles_mae_degc": round(float(np.mean(np.abs(y_te[m2] - p_hyb_te["y_hat"][m2]))), 3),
        },
    }
    print("\n[Panel A] 15-Session Test Generalization:")
    for name, m in panel_a.items():
        print(f"  {name:24s}: MAE={m['mae_degc']:.2f} degC ({m['mae_pct_fs']:.1f}% FS), RMSE={m['rmse_degc']:.2f}, R2={m['r2']:.4f}")

    # Calibration residuals (5-fold Profile-OOF by default, or 11 cal sessions with --skip-oof)
    if args.skip_oof:
        p_gb_cal = _pred_gb(gb_full, m_cal)
        p_cal = hybrid_hgb.predict(X_all[m_cal], y_phys=p_gb_cal)
        cal_y, cal_yh, cal_ql, cal_qh, cal_sc = y_all[m_cal], p_cal["y_hat"], p_cal["q_lo"], p_cal["q_hi"], p_cal["scale"]
        cal_pids, cal_blks = pids_all[m_cal], blk_all[m_cal]
    else:
        print("\nRunning 5-fold session-disjoint Profile-OOF calibration...")
        oof_yh = np.zeros(int(np.sum(m_tr)), dtype=np.float64)
        oof_ql = np.zeros_like(oof_yh)
        oof_qh = np.zeros_like(oof_yh)
        oof_sc = np.zeros_like(oof_yh)
        tr_idx = np.flatnonzero(m_tr)
        oof_map = split["oof_fold_map"]
        tr_folds = np.array([oof_map[int(p)] for p in pids_all[tr_idx]], dtype=np.int32)
        for fk in range(5):
            in_tr_mask = np.zeros(len(y_all), dtype=bool)
            in_va_mask = np.zeros(len(y_all), dtype=bool)
            in_tr_mask[tr_idx[tr_folds != fk]] = True
            in_va_mask[tr_idx[tr_folds == fk]] = True
            gb_k = _fit_gb(in_tr_mask)
            pgb_k_tr = _pred_gb(gb_k, in_tr_mask)
            pgb_k_va = _pred_gb(gb_k, in_va_mask)
            hgb_k = HybridHGBSensor(DEFAULT_PMSM_HGB_CONFIG, is_residual=True, fit_quantiles=True, scale_floor=SCALE_FLOOR_DEGC).fit(
                X_all[in_tr_mask], y_all[in_tr_mask], y_phys=pgb_k_tr
            )
            pk = hgb_k.predict(X_all[in_va_mask], y_phys=pgb_k_va)
            va_loc = tr_folds == fk
            oof_yh[va_loc], oof_ql[va_loc], oof_qh[va_loc], oof_sc[va_loc] = pk["y_hat"], pk["q_lo"], pk["q_hi"], pk["scale"]
        cal_y, cal_yh, cal_ql, cal_qh, cal_sc = y_all[m_tr], oof_yh, oof_ql, oof_qh, oof_sc
        cal_pids, cal_blks = pids_all[m_tr], blk_all[m_tr]

    # Panel B: Channel A & Channel B calibration (1-h slow bias, 0.50 degC floor, 2 Hz)
    b_cal = SlowBiasEWMA(half_life_sec=3600.0, dt_sec=DT_SEC, scale_floor=SCALE_FLOOR_DEGC).run_sequence(
        cal_y, cal_yh, cal_sc, reset_segments=cal_pids
    )
    lut = PregriddedQuantileLUT(n_regimes=1, alpha_lo=0.01, alpha_max=0.50, alpha_step=0.002).fit(
        cal_y, cal_ql, cal_qh, scale_floor=SCALE_FLOOR_DEGC, bias_cal=b_cal["bias"]
    )
    cusum = ClippedBlockCUSUM(fs_hz=FS_HZ, block_sec=60, scale_floor=SCALE_FLOOR_DEGC, z_clip=5.0, k_ref=0.5)
    c_blks = cusum.aggregate_blocks(b_cal["residual"], cal_sc, cal_pids, cal_blks)
    cusum.calibrate(c_blks, target_far_per_24h=1.0, safety_factor=0.85)

    b_te = SlowBiasEWMA(half_life_sec=3600.0, dt_sec=DT_SEC, scale_floor=SCALE_FLOOR_DEGC).run_sequence(
        y_te, p_hyb_te["y_hat"], p_hyb_te["scale"], reset_segments=pids_te
    )
    te_blks = cusum.aggregate_blocks(b_te["residual"], p_hyb_te["scale"], pids_te, blk_te)
    te_cusum = cusum.run_on_standardized_blocks(cusum.standardize_blocks(te_blks["z_raw"]), te_blks["block_id"], te_blks["segment_id"])

    unb = UnboundedACI(lut, alpha_target=0.10, gamma=0.002).run_sequence(
        y_te, p_hyb_te["q_lo"], p_hyb_te["q_hi"], p_hyb_te["scale"], bias=b_te["bias"], reset_segments=pids_te
    )
    pid_ctrl = ConformalPIDController(lut.fixed_quantile(0, 0.10), n_regimes=1, alpha_target=0.10, lr_eta=0.05).run_sequence(
        y_te, p_hyb_te["q_lo"], p_hyb_te["q_hi"], p_hyb_te["scale"], bias=b_te["bias"], reset_segments=pids_te
    )
    bnd50 = ProjectedBoundedACI(lut, alpha_target=0.10, gamma=0.002, alpha_max=0.50).run_sequence(
        y_te, p_hyb_te["q_lo"], p_hyb_te["q_hi"], p_hyb_te["scale"], bias=b_te["bias"], reset_segments=pids_te
    )
    bnd75 = ProjectedBoundedACI(lut, alpha_target=0.10, gamma=0.002, alpha_max=0.75, use_lut=False).run_sequence(
        y_te, p_hyb_te["q_lo"], p_hyb_te["q_hi"], p_hyb_te["scale"], bias=b_te["bias"], reset_segments=pids_te
    )

    panel_b = {
        "CUSUM_healthy_alarms": int(te_cusum["n_alarms"]),
        "CUSUM_h_thresh": cusum.h_thresh_,
        "Matched_Unbounded_g0p002": interval_score(y_te, unb["low"], unb["high"]),
        "Conformal_PID_eta0p05": interval_score(y_te, pid_ctrl["low"], pid_ctrl["high"]),
        "Bounded_ACI_amax0p50": interval_score(y_te, bnd50["low"], bnd50["high"]),
        "Bounded_ACI_amax0p75": interval_score(y_te, bnd75["low"], bnd75["high"]),
    }
    print("\n[Panel B] Healthy Conformal Calibration & Decoupled CUSUM:")
    print(f"  Decoupled 60-s CUSUM : h = {cusum.h_thresh_:.2f}, healthy alarms = {te_cusum['n_alarms']}")
    for k in ("Matched_Unbounded_g0p002", "Conformal_PID_eta0p05", "Bounded_ACI_amax0p50", "Bounded_ACI_amax0p75"):
        s = panel_b[k]
        print(f"  {k:26s}: PICP={s['picp_pct']:.2f}%, W_fin={s['mean_finite_width']:.2f} degC, IS90={s['interval_score']}, inf={s['infinite_count']}")

    # Panel C: Wireless rotor-telemetry outage takeover with exponential bias decay (tau_d in {inf, 15m, 30m})
    seg_starts, seg_ends, _ = compute_segment_slices(pids_te)
    stride_frames = 3600  # 30 min @ 2 Hz
    outage_summary: Dict[str, Dict[str, float]] = {}
    for label, tau_d in [("Frozen_inf", None), ("ExpDecay_15m", 900.0), ("ExpDecay_30m", 1800.0)]:
        fb = ExponentialDecayOutageFallback(lut=lut, alpha_target=0.10, tau_decay_sec=tau_d, dt_sec=DT_SEC)
        ae_list, zoh_list, cov_list = [], [], []
        for s0, s1 in zip(seg_starts.tolist(), seg_ends.tolist()):
            for rel0 in range(stride_frames, s1 - s0, stride_frames):
                idx0 = s0 + rel0
                end2h = min(s1, idx0 + FRAMES_PER_2H)
                el = (ages_te[idx0:end2h] - ages_te[idx0]).astype(np.float64) * DT_SEC
                y_out, lo_out, hi_out = fb.evaluate_episode(
                    el, p_hyb_te["y_hat"][idx0:end2h], p_hyb_te["q_lo"][idx0:end2h],
                    p_hyb_te["q_hi"][idx0:end2h], p_hyb_te["scale"][idx0:end2h],
                    b_anchor=float(b_te["bias"][idx0]),
                )
                yt_sub = y_te[idx0:end2h]
                ae_list.append(np.abs(yt_sub - y_out))
                zoh_list.append(np.abs(yt_sub - float(y_te[idx0 - 1])))
                cov_list.append((yt_sub >= lo_out) & (yt_sub <= hi_out))
        outage_summary[label] = {
            "takeover_mae_0_2h_degc": round(float(np.mean(np.concatenate(ae_list))), 3),
            "zoh_mae_0_2h_degc": round(float(np.mean(np.concatenate(zoh_list))), 3),
            "fixed_cqr_picp_0_2h_pct": round(float(np.mean(np.concatenate(cov_list)) * 100.0), 2),
        }

    print("\n[Panel C] [0, 2)-h Wireless Telemetry Outage Takeover:")
    for label, st in outage_summary.items():
        print(f"  {label:14s}: MAE={st['takeover_mae_0_2h_degc']:.2f} degC (ZOH={st['zoh_mae_0_2h_degc']:.2f}), Fixed CQR PICP={st['fixed_cqr_picp_0_2h_pct']:.1f}%")

    cpu_bench = None
    if args.benchmark_cpu:
        x_buf = np.empty((1, X_all.shape[1]), dtype=np.float64)
        x_te_64 = np.ascontiguousarray(X_all[m_te][:1100], dtype=np.float64)
        lat_ms = np.empty(1000, dtype=np.float64)
        for i in range(1100):
            ts = time.perf_counter_ns()
            x_buf[0, :] = x_te_64[i]
            _, _, _, sc = hybrid_hgb.predict_step(x_buf, float(p_gb_te[i]))
            _ = lut.lookup(0, 0.10) * sc
            te_ns = time.perf_counter_ns()
            if i >= 100:
                lat_ms[i - 100] = (te_ns - ts) * 1e-6
        cpu_bench = {
            "mean_ms": round(float(np.mean(lat_ms)), 3),
            "p99_ms": round(float(np.quantile(lat_ms, 0.99)), 3),
            "max_ms": round(float(np.max(lat_ms)), 3),
            "state_kb": round((hybrid_hgb.tree_memory_bytes() + lut.nbytes) / 1024.0, 1),
        }
        print(f"\n[CPU Benchmark] Mean={cpu_bench['mean_ms']:.3f} ms, P99={cpu_bench['p99_ms']:.3f} ms, State={cpu_bench['state_kb']:.1f} KB")

    payload = {
        "panel_a_point_generalization": panel_a,
        "panel_b_conformal_and_cusum": panel_b,
        "panel_c_outage_takeover_0_2h": outage_summary,
        "cpu_benchmark": cpu_bench,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON summary to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
