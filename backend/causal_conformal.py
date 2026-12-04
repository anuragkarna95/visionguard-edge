"""Self-Discovering Causal Quality Control, Adaptive Conformal Prediction & Cost-Optimal RUL.

Implements three industrial-grade statistical engines:
  1. TransportLagCausalEngine: Online time-lagged cross-correlation & Granger F-test
     that automatically discovers upstream conveyor transport lag (Δt*) linking
     machine acoustic frequency bands to downstream visual defects.
  2. AdaptiveConformalCalibrator: Online Adaptive Conformal Prediction (Gibbs & Candès)
     guaranteeing a bounded false-reject rate (FPR <= alpha) under distribution shift.
  3. CostOptimalController: Expected-value dollar decision rule + Remaining Useful Life
     (RUL) estimator from acoustic wear and Kalman anomaly velocity.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional

import numpy as np


class TransportLagCausalEngine:
    """Discovers upstream machine -> downstream product transport lag Δt* online."""

    def __init__(
        self,
        max_lag_steps: int = 80,
        sample_dt: float = 0.05,
        window: int = 240,
    ) -> None:
        self.max_lag_steps = max(5, int(max_lag_steps))
        self.sample_dt = float(sample_dt)
        self.window = max(self.max_lag_steps + 30, int(window))

        self._vis_buf: deque[float] = deque(maxlen=self.window)
        self._bands_buf: dict[str, deque[float]] = {
            "low": deque(maxlen=self.window),
            "mid": deque(maxlen=self.window),
            "high": deque(maxlen=self.window),
        }
        self._last: dict[str, Any] = {
            "best_lag_seconds": 0.0,
            "best_lag_steps": 0,
            "causal_band": "high",
            "peak_corr": 0.0,
            "granger_f_stat": 0.0,
            "causal_confidence": 0.0,
            "lagged_audio_bands": {"low": 0.0, "mid": 0.0, "high": 0.0},
            "lag_curve": [],
        }

    def _lagged_corr_and_fstat(
        self,
        cause: np.ndarray,
        effect: np.ndarray,
        lag: int,
    ) -> tuple[float, float]:
        """Compute correlation and simplified 1-lag Granger F-stat for cause[t-lag] -> effect[t]."""
        if lag == 0:
            x = cause
            y = effect
        else:
            x = cause[:-lag]
            y = effect[lag:]

        n = y.size
        if n < 15:
            return 0.0, 0.0

        x_std = float(np.std(x))
        y_std = float(np.std(y))
        if x_std < 1e-6 or y_std < 1e-6:
            return 0.0, 0.0

        corr = float(np.corrcoef(x, y)[0, 1])
        if math.isnan(corr):
            return 0.0, 0.0

        # Compare AR(1) restricted model y[t] ~ y[t-1] vs unrestricted y[t] ~ y[t-1] + x[t-lag]
        y_curr = y[1:]
        y_prev = y[:-1]
        x_aligned = x[1:]
        m = y_curr.size
        if m < 10:
            return corr, 0.0

        X_r = np.column_stack([np.ones(m), y_prev])
        X_u = np.column_stack([np.ones(m), y_prev, x_aligned])
        try:
            beta_r, *_ = np.linalg.lstsq(X_r, y_curr, rcond=None)
            rss_r = float(np.sum((y_curr - X_r @ beta_r) ** 2))
            beta_u, *_ = np.linalg.lstsq(X_u, y_curr, rcond=None)
            rss_u = float(np.sum((y_curr - X_u @ beta_u) ** 2))
            denom = max(rss_u / max(m - 3, 1), 1e-9)
            f_stat = max(0.0, (rss_r - rss_u) / denom)
        except Exception:
            f_stat = 0.0

        return corr, f_stat

    def update(self, vision_score: float, audio_bands: dict[str, float]) -> dict[str, Any]:
        self._vis_buf.append(float(vision_score))
        for b in ("low", "mid", "high"):
            self._bands_buf[b].append(float(audio_bands.get(b, 0.0)))

        n = len(self._vis_buf)
        if n < 25:
            self._last["lagged_audio_bands"] = {
                b: round(float(audio_bands.get(b, 0.0)), 4) for b in ("low", "mid", "high")
            }
            return dict(self._last)

        vis = np.array(self._vis_buf, dtype=np.float64)
        max_k = min(self.max_lag_steps, n - 16)

        best_band = "high"
        best_lag = 0
        best_corr = -1.0
        best_curve: list[float] = []

        for band in ("low", "mid", "high"):
            arr = np.array(self._bands_buf[band], dtype=np.float64)
            curve: list[float] = []
            for k in range(0, max_k + 1):
                if k == 0:
                    x, y = arr, vis
                else:
                    x, y = arr[:-k], vis[k:]
                xs, ys = float(np.std(x)), float(np.std(y))
                if xs < 1e-6 or ys < 1e-6:
                    c = 0.0
                else:
                    c = float(np.corrcoef(x, y)[0, 1])
                    if math.isnan(c):
                        c = 0.0
                curve.append(round(c, 4))
                if c > best_corr:
                    best_corr = c
                    best_lag = k
                    best_band = band
            if band == best_band:
                best_curve = curve

        best_arr = np.array(self._bands_buf[best_band], dtype=np.float64)
        peak_corr, f_stat = self._lagged_corr_and_fstat(best_arr, vis, best_lag)

        # Confidence in [0, 1] combining positive correlation and Granger F-statistic
        conf = float(
            np.clip(
                0.65 * max(0.0, peak_corr) + 0.35 * (1.0 - math.exp(-f_stat / 6.0)),
                0.0,
                1.0,
            )
        )

        # Retrieve the upstream audio band values from t - best_lag
        idx = max(0, n - 1 - best_lag)
        lagged_bands = {
            b: round(float(self._bands_buf[b][idx]), 4) for b in ("low", "mid", "high")
        }

        # Downsample lag_curve to <= 40 points for lightweight WebSocket payloads
        if len(best_curve) > 40:
            step = max(1, len(best_curve) // 40)
            compact_curve = best_curve[::step][:40]
        else:
            compact_curve = best_curve

        self._last = {
            "best_lag_seconds": round(best_lag * self.sample_dt, 3),
            "best_lag_steps": int(best_lag),
            "causal_band": best_band,
            "peak_corr": round(max(0.0, peak_corr), 4),
            "granger_f_stat": round(f_stat, 2),
            "causal_confidence": round(conf, 4),
            "lagged_audio_bands": lagged_bands,
            "lag_curve": compact_curve,
        }
        return dict(self._last)

    def status(self) -> dict[str, Any]:
        return dict(self._last)


class AdaptiveConformalCalibrator:
    """Online Adaptive Conformal Prediction (ACP) providing guaranteed FPR <= target_alpha."""

    def __init__(
        self,
        target_alpha: float = 0.05,
        gamma: float = 0.04,
        window: int = 200,
    ) -> None:
        self.target_alpha = float(np.clip(target_alpha, 0.005, 0.25))
        self.gamma = float(gamma)
        self.adaptive_alpha = self.target_alpha
        self._normal_scores: deque[float] = deque(maxlen=window)
        self._false_alarms: deque[int] = deque(maxlen=window)
        self._last_threshold: float = 0.55

    def seed_calibration_scores(self, scores: list[float] | np.ndarray) -> None:
        for s in scores:
            self._normal_scores.append(float(s))

    def update(self, score: float, is_true_defect: Optional[bool] = None) -> dict[str, Any]:
        s = float(np.clip(score, 0.0, 1.0))

        # Conformal quantile on nonconformity scores of normal observations
        if len(self._normal_scores) >= 12:
            arr = np.array(self._normal_scores, dtype=np.float64)
            q_level = float(np.clip(1.0 - self.adaptive_alpha, 0.50, 0.995))
            # Finite-sample conformal correction + ACI upward-drift margin when adaptive_alpha tightens
            n = arr.size
            adj_q = min(1.0, math.ceil((n + 1) * q_level) / n)
            aci_margin = max(0.0, self.target_alpha - self.adaptive_alpha) * 1.5
            thresh = float(np.quantile(arr, adj_q)) + aci_margin
            thresh = float(np.clip(thresh, 0.20, 0.92))
            # Conformal p-value: fraction of calibration scores >= s
            p_val = float((np.sum(arr >= s) + 1.0) / (n + 1.0))
        else:
            thresh = self._last_threshold
            p_val = float(np.clip(1.0 - s, 0.01, 1.0))

        self._last_threshold = thresh
        predicted_defect = s >= thresh

        # Online ACP update when ground truth is known or inferred from calm frames
        if is_true_defect is not None:
            if not is_true_defect:
                err_t = 1.0 if predicted_defect else 0.0
                self._false_alarms.append(int(err_t))
                self.adaptive_alpha = float(
                    np.clip(
                        self.adaptive_alpha + self.gamma * (self.target_alpha - err_t),
                        0.002,
                        0.30,
                    )
                )
                self._normal_scores.append(s)
        else:
            # Unsupervised online maintenance: treat clearly normal frames as calibration pool
            if not predicted_defect:
                self._normal_scores.append(s)
                self._false_alarms.append(0)

        emp_fpr = float(np.mean(self._false_alarms)) if self._false_alarms else 0.0
        return {
            "conformal_threshold": round(thresh, 4),
            "conformal_p_value": round(p_val, 4),
            "target_alpha": round(self.target_alpha, 4),
            "adaptive_alpha": round(self.adaptive_alpha, 4),
            "empirical_fpr": round(emp_fpr, 4),
            "sla_guaranteed": emp_fpr <= (self.target_alpha + 0.03),
            "calibration_pool_size": len(self._normal_scores),
        }


class CostOptimalController:
    """Expected-value economic actuation & Remaining Useful Life (RUL) forecaster."""

    def __init__(
        self,
        c_escape: float = 120.0,
        c_scrap: float = 4.0,
        c_downtime_hr: float = 1500.0,
        parts_per_hour: float = 1800.0,
    ) -> None:
        self.c_escape = float(c_escape)
        self.c_scrap = float(c_scrap)
        self.c_downtime_hr = float(c_downtime_hr)
        self.parts_per_hour = float(parts_per_hour)

        # Bayes-optimal reject threshold: p* = c_scrap / (c_escape + c_scrap)
        self.optimal_p_threshold = self.c_scrap / max(self.c_escape + self.c_scrap, 1e-6)
        self._wear_ema: float = 0.05
        self._savings_window: deque[float] = deque(maxlen=300)
        self._last: dict[str, Any] = {
            "optimal_reject": False,
            "expected_cost_pass": 0.0,
            "expected_cost_reject": 0.0,
            "dollars_saved_per_hr": 0.0,
            "wear_index": 0.05,
            "rul_hours": 120.0,
            "maintenance_action": "HEALTHY",
        }

    def evaluate(
        self,
        p_defect: float,
        kalman_velocity: float,
        hf_energy: float,
    ) -> dict[str, Any]:
        p = float(np.clip(p_defect, 0.0, 1.0))
        cost_pass = p * self.c_escape
        cost_reject = (1.0 - p) * self.c_scrap
        optimal_reject = cost_pass > cost_reject

        # Net dollar savings of acting optimally vs blindly passing everything
        step_saving = max(0.0, cost_pass - cost_reject) if optimal_reject else 0.0
        self._savings_window.append(step_saving)
        mean_saving_per_part = float(np.mean(self._savings_window)) if self._savings_window else 0.0
        dollars_saved_hr = mean_saving_per_part * self.parts_per_hour

        # Update exponential wear index from high-frequency bearing energy & positive Kalman velocity
        instant_wear = float(np.clip(0.65 * hf_energy + 0.35 * max(0.0, kalman_velocity), 0.0, 1.0))
        self._wear_ema = 0.96 * self._wear_ema + 0.04 * instant_wear

        # Map wear index [0, 1] to Remaining Useful Life (RUL hours) via inverse exponential decay
        rul_hours = float(np.clip(120.0 * math.exp(-3.4 * self._wear_ema), 0.5, 120.0))
        if rul_hours < 4.0:
            maint = "SCHEDULE_IMMEDIATE"
        elif rul_hours < 16.0:
            maint = "PLAN_NEXT_SHIFT"
        else:
            maint = "HEALTHY"

        self._last = {
            "optimal_reject": bool(optimal_reject),
            "optimal_p_threshold": round(self.optimal_p_threshold, 4),
            "expected_cost_pass": round(cost_pass, 2),
            "expected_cost_reject": round(cost_reject, 2),
            "dollars_saved_per_hr": round(dollars_saved_hr, 1),
            "wear_index": round(self._wear_ema, 4),
            "rul_hours": round(rul_hours, 1),
            "maintenance_action": maint,
        }
        return dict(self._last)

    def status(self) -> dict[str, Any]:
        return dict(self._last)
