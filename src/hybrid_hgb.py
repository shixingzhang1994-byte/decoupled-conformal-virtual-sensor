"""
Hybrid-HGB residual and conditional quantile virtual sensor wrapper.

Pairs any deterministic physical front-end prediction y_phys with three histogram
gradient-boosted regression ensembles (point MSE + 0.05 / 0.95 conditional quantiles),
producing sorted quantile envelopes (q_lo <= q_hi) and static local spread
s(x_t) = max(scale_floor, 0.5 * (q_hi - q_lo)).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


DEFAULT_RIG_HGB_CONFIG: Dict[str, object] = {
    "max_iter": 130,
    "learning_rate": 0.06,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 100,
    "l2_regularization": 10.0,
    "early_stopping": False,
    "random_state": 42,
}

DEFAULT_PMSM_HGB_CONFIG: Dict[str, object] = {
    "max_iter": 200,
    "learning_rate": 0.06,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42,
}


class HybridHGBSensor:
    """
    Point + conditional 0.05/0.95 quantile boosted-tree residual wrapper.

    When `is_residual=True`, the trees learn `y - y_phys` and add back `y_phys` at inference.
    When `is_residual=False`, the wrapper acts as a direct black-box `Direct-HGB` baseline.
    """

    def __init__(
        self,
        hgb_config: Optional[Dict[str, object]] = None,
        is_residual: bool = True,
        fit_quantiles: bool = True,
        scale_floor: float = 5.0,
    ) -> None:
        self.hgb_config = dict(hgb_config or DEFAULT_RIG_HGB_CONFIG)
        self.is_residual = bool(is_residual)
        self.fit_quantiles = bool(fit_quantiles)
        self.scale_floor = float(scale_floor)

        self.model_mse_: Optional[HistGradientBoostingRegressor] = None
        self.model_q05_: Optional[HistGradientBoostingRegressor] = None
        self.model_q95_: Optional[HistGradientBoostingRegressor] = None

    def _build_estimator(self, loss: str, quantile: Optional[float] = None) -> HistGradientBoostingRegressor:
        cfg = dict(self.hgb_config)
        cfg["loss"] = loss
        if quantile is not None:
            cfg["quantile"] = quantile
        return HistGradientBoostingRegressor(**cfg)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        y_phys: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
    ) -> "HybridHGBSensor":
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_phys is not None and self.is_residual:
            base = np.asarray(y_phys, dtype=np.float64)
        else:
            base = np.zeros_like(y_arr, dtype=np.float64)

        m = np.isfinite(y_arr) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(y_arr))
        x_tr = np.ascontiguousarray(x_arr[m], dtype=np.float64)
        target = np.ascontiguousarray(y_arr[m] - base[m], dtype=np.float64)

        self.model_mse_ = self._build_estimator("squared_error").fit(x_tr, target)
        if self.fit_quantiles:
            self.model_q05_ = self._build_estimator("quantile", quantile=0.05).fit(x_tr, target)
            self.model_q95_ = self._build_estimator("quantile", quantile=0.95).fit(x_tr, target)
        return self

    def predict(
        self,
        X: np.ndarray,
        y_phys: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        if self.model_mse_ is None:
            raise RuntimeError("HybridHGBSensor must be fitted before predict().")
        x_arr = np.ascontiguousarray(X, dtype=np.float64)
        if y_phys is not None and self.is_residual:
            base = np.asarray(y_phys, dtype=np.float64)
        else:
            base = np.zeros(len(x_arr), dtype=np.float64)

        out: Dict[str, np.ndarray] = {"y_hat": base + self.model_mse_.predict(x_arr)}
        if self.fit_quantiles and self.model_q05_ is not None and self.model_q95_ is not None:
            q05 = base + self.model_q05_.predict(x_arr)
            q95 = base + self.model_q95_.predict(x_arr)
            q_lo = np.minimum(q05, q95)
            q_hi = np.maximum(q05, q95)
            out["q_lo"] = q_lo
            out["q_hi"] = q_hi
            out["scale"] = np.maximum(self.scale_floor, 0.5 * (q_hi - q_lo))
        return out

    def predict_step(self, x_row_2d: np.ndarray, y_phys_step: float = 0.0) -> Tuple[float, float, float, float]:
        """Single-sample inference returning (y_hat, q_lo, q_hi, scale) for edge latency profiling."""
        if self.model_mse_ is None or self.model_q05_ is None or self.model_q95_ is None:
            raise RuntimeError("HybridHGBSensor with quantiles must be fitted before predict_step().")
        base = float(y_phys_step) if self.is_residual else 0.0
        y_hat = base + float(self.model_mse_.predict(x_row_2d)[0])
        q05 = base + float(self.model_q05_.predict(x_row_2d)[0])
        q95 = base + float(self.model_q95_.predict(x_row_2d)[0])
        q_lo, q_hi = (q05, q95) if q05 <= q95 else (q95, q05)
        scale = max(self.scale_floor, 0.5 * (q_hi - q_lo))
        return y_hat, q_lo, q_hi, scale

    def tree_memory_bytes(self) -> int:
        """Exact byte size of compiled scikit-learn tree node arrays across all fitted estimators."""
        total = 0
        for est in (self.model_mse_, self.model_q05_, self.model_q95_):
            if est is None or not hasattr(est, "_predictors"):
                continue
            for pred_list in est._predictors:
                for pred in pred_list:
                    total += int(pred.nodes.nbytes)
        return total
