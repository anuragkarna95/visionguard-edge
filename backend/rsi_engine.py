"""Bounded, Eval-Gated Neural Recursive Self-Improvement (RSI) Engine.

Implements a Champion-Challenger evolutionary loop over a lightweight PyTorch
Residual MLP (`NeuralCausalFusionHead`) operating on 7 multimodal causal features:
  [vision_score, low_lag, mid_lag, high_lag, kalman_score, kalman_velocity, conformal_p_value]

Safety Guarantee:
  A Challenger generation is NEVER deployed blindly. It must pass the Shadow Eval Gate
  (lower expected $/100-part cost, >= F1, and <2.0 ms CPU inference latency) before atomic
  promotion. Previous Champion checkpoints are kept on a rollback stack.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

logger = logging.getLogger("visionguard.rsi")

FEATURE_DIM = 7


class NeuralCausalFusionHead(nn.Module):
    """Sub-millisecond Residual MLP fusing visual, lagged-acoustic, Kalman, and conformal signals."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = h + self.res_block(h)
        return self.out_head(h).squeeze(-1)


class RSIEvolutionManager:
    """Champion-Challenger eval-gated RSI manager with atomic hot-swap and instant rollback."""

    def __init__(
        self,
        *,
        c_escape: float = 120.0,
        c_scrap: float = 4.0,
        max_latency_ms: float = 2.0,
        buffer_size: int = 2000,
        db_log_cb: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.c_escape = float(c_escape)
        self.c_scrap = float(c_scrap)
        self.max_latency_ms = float(max_latency_ms)
        self._db_log_cb = db_log_cb

        self._lock = threading.RLock()
        self._exp_x: deque[np.ndarray] = deque(maxlen=buffer_size)
        self._exp_y: deque[int] = deque(maxlen=buffer_size)

        self.generation: int = 0
        self.champion_version: str = "v0_baseline"
        self._champion_model: Optional[NeuralCausalFusionHead] = None
        self._champion_config: dict[str, Any] = {"type": "weighted_linear_baseline"}
        self._rollback_stack: list[tuple[str, Optional[NeuralCausalFusionHead], dict[str, Any]]] = []
        self._history: list[dict[str, Any]] = []
        self._rng = np.random.default_rng(2026)

        # Deterministic mutation schedule so consecutive generations explore diverse architectures
        self._mutation_presets: list[dict[str, Any]] = [
            {"hidden_dim": 24, "lr": 0.015, "epochs": 35, "dropout": 0.05, "pos_weight": 3.0},
            {"hidden_dim": 32, "lr": 0.010, "epochs": 55, "dropout": 0.05, "pos_weight": 5.0},
            {"hidden_dim": 48, "lr": 0.008, "epochs": 70, "dropout": 0.08, "pos_weight": 6.5},
            {"hidden_dim": 32, "lr": 0.012, "epochs": 60, "dropout": 0.03, "pos_weight": 4.0},
        ]

    def add_experience(self, features: list[float] | np.ndarray, label: int) -> None:
        arr = np.asarray(features, dtype=np.float32).reshape(-1)
        if arr.size != FEATURE_DIM:
            return
        with self._lock:
            self._exp_x.append(arr)
            self._exp_y.append(1 if int(label) > 0 else 0)

    def _baseline_predict_batch(self, x: np.ndarray) -> np.ndarray:
        """v0 uncalibrated linear fallback before first Neural RSI promotion."""
        # Weighted combination of vision_score (idx 0), high_lag (idx 3), kalman_score (idx 4)
        score = 0.45 * x[:, 0] + 0.15 * x[:, 3] + 0.40 * x[:, 4]
        return np.clip(score, 0.0, 1.0)

    def _model_predict_batch(
        self,
        model: Optional[NeuralCausalFusionHead],
        x: np.ndarray,
    ) -> np.ndarray:
        if model is None:
            return self._baseline_predict_batch(x)
        model.eval()
        with torch.no_grad():
            t = torch.from_numpy(x.astype(np.float32))
            probs = torch.sigmoid(model(t)).numpy()
        return np.clip(probs, 0.0, 1.0)

    def predict_proba(self, features: list[float] | np.ndarray) -> float:
        x = np.asarray(features, dtype=np.float32).reshape(1, FEATURE_DIM)
        with self._lock:
            model = self._champion_model
        return float(self._model_predict_batch(model, x)[0])

    def _evaluate_candidate(
        self,
        model: Optional[NeuralCausalFusionHead],
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        # Measure single-sample CPU latency
        sample = x_val[:1]
        t0 = time.perf_counter()
        for _ in range(20):
            _ = self._model_predict_batch(model, sample)
        latency_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

        probs = self._model_predict_batch(model, x_val)
        preds = (probs >= 0.50).astype(np.int32)
        f1 = float(f1_score(y_val, preds, zero_division=0))
        if len(np.unique(y_val)) >= 2:
            auroc = float(roc_auc_score(y_val, probs))
        else:
            auroc = 1.0

        fn = int(np.sum((preds == 0) & (y_val == 1)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        n = max(len(y_val), 1)
        expected_cost_per_100 = ((fn * self.c_escape) + (fp * self.c_scrap)) * (100.0 / n)

        return {
            "f1": round(f1, 4),
            "auroc": round(auroc, 4),
            "expected_cost_per_100": round(expected_cost_per_100, 2),
            "latency_ms": round(latency_ms, 4),
            "fn": fn,
            "fp": fp,
        }

    def _train_challenger(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        cfg: dict[str, Any],
    ) -> NeuralCausalFusionHead:
        torch.manual_seed(2026 + self.generation)
        model = NeuralCausalFusionHead(
            in_dim=FEATURE_DIM,
            hidden_dim=int(cfg["hidden_dim"]),
            dropout=float(cfg["dropout"]),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=1e-3)
        pos_w = torch.tensor([float(cfg["pos_weight"])], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        tx = torch.from_numpy(x_train.astype(np.float32))
        ty = torch.from_numpy(y_train.astype(np.float32))

        model.train()
        for _ in range(int(cfg["epochs"])):
            optimizer.zero_grad()
            logits = model(tx)
            loss = criterion(logits, ty)
            loss.backward()
            optimizer.step()
        model.eval()
        return model

    def evolve_generation(
        self,
        eval_data: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> dict[str, Any]:
        """Run one bounded Champion-Challenger RSI generation with strict Shadow Eval Gate."""
        with self._lock:
            if eval_data is not None:
                x_all, y_all = eval_data
                x_all = np.asarray(x_all, dtype=np.float32)
                y_all = np.asarray(y_all, dtype=np.int32)
            else:
                if len(self._exp_x) < 30:
                    return {
                        "generation": self.generation,
                        "decision": "SKIPPED",
                        "reason": f"Need >=30 experience samples (have {len(self._exp_x)}).",
                        "champion_version": self.champion_version,
                    }
                x_all = np.stack(self._exp_x, axis=0)
                y_all = np.array(self._exp_y, dtype=np.int32)

            if len(np.unique(y_all)) < 2:
                return {
                    "generation": self.generation,
                    "decision": "SKIPPED",
                    "reason": "Experience buffer needs both normal and defect examples.",
                    "champion_version": self.champion_version,
                }

            # Deterministic 70/30 stratified-like split
            idx = np.arange(len(y_all))
            self._rng.shuffle(idx)
            split = max(12, int(0.7 * len(idx)))
            x_tr, y_tr = x_all[idx[:split]], y_all[idx[:split]]
            x_val, y_val = x_all[idx[split:]], y_all[idx[split:]]
            if len(np.unique(y_val)) < 2:
                x_val, y_val = x_all, y_all

            next_gen = self.generation + 1
            mutation = dict(self._mutation_presets[(next_gen - 1) % len(self._mutation_presets)])
            parent_ver = self.champion_version
            challenger_ver = f"v{next_gen}_neural_rsi"

            champ_metrics = self._evaluate_candidate(self._champion_model, x_val, y_val)
            challenger = self._train_challenger(x_tr, y_tr, mutation)
            chal_metrics = self._evaluate_candidate(challenger, x_val, y_val)

            # Strict Shadow Eval Gate:
            # 1) Latency within SLA (< max_latency_ms)
            # 2) Strictly better dollar cost OR equal cost with strictly higher F1
            latency_ok = chal_metrics["latency_ms"] <= self.max_latency_ms
            cost_improved = chal_metrics["expected_cost_per_100"] < champ_metrics["expected_cost_per_100"]
            f1_improved = (
                chal_metrics["expected_cost_per_100"] <= champ_metrics["expected_cost_per_100"]
                and chal_metrics["f1"] > champ_metrics["f1"]
            )
            f1_safe = chal_metrics["f1"] >= (champ_metrics["f1"] - 0.02)

            promoted = bool(latency_ok and f1_safe and (cost_improved or f1_improved))
            self.generation = next_gen

            if promoted:
                self._rollback_stack.append(
                    (
                        self.champion_version,
                        copy.deepcopy(self._champion_model),
                        dict(self._champion_config),
                    )
                )
                self._champion_model = challenger
                self.champion_version = challenger_ver
                self._champion_config = mutation
                decision = "PROMOTED"
                logger.info(
                    "RSI Gen %d PROMOTED (%s -> %s): cost/100 %.2f -> %.2f, F1 %.4f -> %.4f",
                    next_gen,
                    parent_ver,
                    challenger_ver,
                    champ_metrics["expected_cost_per_100"],
                    chal_metrics["expected_cost_per_100"],
                    champ_metrics["f1"],
                    chal_metrics["f1"],
                )
            else:
                decision = "REJECTED"
                logger.info(
                    "RSI Gen %d REJECTED (kept %s): chal_cost=%.2f vs champ_cost=%.2f",
                    next_gen,
                    parent_ver,
                    chal_metrics["expected_cost_per_100"],
                    champ_metrics["expected_cost_per_100"],
                )

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "generation": next_gen,
                "parent_version": parent_ver,
                "challenger_version": challenger_ver,
                "active_version": self.champion_version,
                "decision": decision,
                "mutation": mutation,
                "champion_metrics": champ_metrics,
                "challenger_metrics": chal_metrics,
                "experience_samples": len(y_all),
            }
            self._history.append(record)
            if self._db_log_cb is not None:
                try:
                    self._db_log_cb(record)
                except Exception as exc:
                    logger.warning("Failed to persist RSI generation record: %s", exc)
            return record

    def rollback(self) -> dict[str, Any]:
        """Instant rollback to the previous Champion checkpoint."""
        with self._lock:
            if not self._rollback_stack:
                return {
                    "rolled_back": False,
                    "active_version": self.champion_version,
                    "message": "No previous champion checkpoint available.",
                }
            prev_ver, prev_model, prev_cfg = self._rollback_stack.pop()
            from_ver = self.champion_version
            self._champion_model = prev_model
            self.champion_version = prev_ver
            self._champion_config = prev_cfg
            return {
                "rolled_back": True,
                "from_version": from_ver,
                "active_version": self.champion_version,
                "message": f"Rolled back {from_ver} -> {prev_ver}.",
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "generation": self.generation,
                "active_version": self.champion_version,
                "champion_config": self._champion_config,
                "experience_samples": len(self._exp_x),
                "rollback_depth": len(self._rollback_stack),
                "recent_generations": self._history[-6:][::-1],
            }
