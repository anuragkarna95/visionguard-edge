"""ContCore — Scalable O(1)-Memory Incremental Unsupervised Coreset Bank.

Maintains a hard-capped memory bank (`max_vectors <= 2048`) across unlimited sequential
SKU additions and continual normal-frame absorption using greedy k-center continuation
and maximally-separated L2-normalized consolidation.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("visionguard.contcore")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class ContCoreMemoryBank:
    """Fixed-cap incremental k-center memory bank with multi-SKU sharding."""

    def __init__(
        self,
        max_vectors: int = 2048,
        bank_path: Optional[Path] = None,
        seed: int = 42,
    ) -> None:
        self.max_vectors = max(32, int(max_vectors))
        self.bank_path = Path(bank_path) if bank_path is not None else None
        self._seed = seed
        self._lock = threading.RLock()

        self._vectors: Optional[np.ndarray] = None  # (N, D) L2-normalized, N <= max_vectors
        self._sku_indices: Optional[np.ndarray] = None  # (N,) int32 shard ID per vector
        self._sku_to_id: dict[str, int] = {}
        self._sku_meta: dict[str, dict[str, Any]] = {}
        self._update_count: int = 0

        if self.bank_path is not None and self.bank_path.exists():
            self.load()

    @property
    def size(self) -> int:
        with self._lock:
            return 0 if self._vectors is None else int(self._vectors.shape[0])

    @property
    def dim(self) -> int:
        with self._lock:
            return 0 if self._vectors is None else int(self._vectors.shape[1])

    def _get_or_create_sku_id(self, sku: str) -> int:
        if sku not in self._sku_to_id:
            self._sku_to_id[sku] = len(self._sku_to_id)
        return self._sku_to_id[sku]

    @staticmethod
    def _kcenter_select(
        pool: np.ndarray,
        target: int,
        base_indices: Optional[list[int]] = None,
        seed: int = 42,
    ) -> np.ndarray:
        """Select `target` maximally separated L2-normalized vectors via greedy k-center."""
        m = pool.shape[0]
        target = min(target, m)
        if target >= m:
            return np.arange(m, dtype=np.int64)

        rng = np.random.default_rng(seed)
        selected: list[int] = []
        if base_indices:
            selected.extend(base_indices[:target])
        else:
            selected.append(int(rng.integers(0, m)))

        # Compute minimum squared L2 distance from every pool point to current selected set
        # Since unit norm: ||a - b||^2 = 2 - 2*(a . b)
        base_vecs = pool[selected]
        sims = pool @ base_vecs.T  # (m, len(selected))
        min_dist = np.maximum(0.0, 2.0 - 2.0 * np.max(sims, axis=1))
        min_dist[selected] = -1.0

        while len(selected) < target:
            nxt = int(np.argmax(min_dist))
            selected.append(nxt)
            dist_new = np.maximum(0.0, 2.0 - 2.0 * (pool @ pool[nxt]))
            min_dist = np.minimum(min_dist, dist_new)
            min_dist[nxt] = -1.0

        return np.array(selected, dtype=np.int64)

    def incremental_update(
        self,
        new_embeddings: np.ndarray,
        sku: str = "default_sku",
        budget_new_ratio: float = 0.25,
    ) -> dict[str, Any]:
        """Greedy k-center continuation + consolidation strictly bounded to `max_vectors`."""
        t0 = time.perf_counter()
        normed_new = _l2_normalize(new_embeddings)
        if normed_new.shape[0] == 0:
            return self.status()

        # Pre-cap huge incoming batches for O(1) wall-clock latency
        rng = np.random.default_rng(self._seed + self._update_count)
        if normed_new.shape[0] > 6000:
            pick = rng.choice(normed_new.shape[0], size=6000, replace=False)
            normed_new = normed_new[pick]

        with self._lock:
            sku_id = self._get_or_create_sku_id(sku)

            # Reset bank if feature dimension changed (e.g., backbone upgrade)
            if self._vectors is not None and self._vectors.shape[1] != normed_new.shape[1]:
                logger.warning(
                    "ContCore dim changed %d -> %d; resetting bank.",
                    self._vectors.shape[1],
                    normed_new.shape[1],
                )
                self._vectors = None
                self._sku_indices = None

            if self._vectors is None:
                sel = self._kcenter_select(
                    normed_new,
                    target=min(self.max_vectors, normed_new.shape[0]),
                    seed=self._seed,
                )
                self._vectors = np.ascontiguousarray(normed_new[sel], dtype=np.float32)
                self._sku_indices = np.full(sel.size, sku_id, dtype=np.int32)
            else:
                # 1. Greedy k-center continuation: pick novel vectors farthest from existing bank
                n_existing = self._vectors.shape[0]
                n_add = min(
                    normed_new.shape[0],
                    max(32, int(self.max_vectors * budget_new_ratio)),
                )
                combined = np.concatenate([self._vectors, normed_new], axis=0)
                combined_skus = np.concatenate(
                    [
                        self._sku_indices,
                        np.full(normed_new.shape[0], sku_id, dtype=np.int32),
                    ]
                )
                # Continue k-center starting from existing base indices
                expanded_target = min(combined.shape[0], n_existing + n_add)
                expanded_idx = self._kcenter_select(
                    combined,
                    target=expanded_target,
                    base_indices=list(range(n_existing)),
                    seed=self._seed + self._update_count,
                )
                expanded_vecs = combined[expanded_idx]
                expanded_skus = combined_skus[expanded_idx]

                # 2. Consolidate strictly back to <= max_vectors retaining maximally separated vectors
                if expanded_vecs.shape[0] > self.max_vectors:
                    # Seed consolidation with 1 anchor per active SKU for zero-forgetting coverage
                    anchors: list[int] = []
                    for sid in sorted(set(expanded_skus.tolist())):
                        matches = np.where(expanded_skus == sid)[0]
                        if matches.size > 0:
                            anchors.append(int(matches[0]))
                    kept_idx = self._kcenter_select(
                        expanded_vecs,
                        target=self.max_vectors,
                        base_indices=anchors[: self.max_vectors],
                        seed=self._seed + self._update_count + 1,
                    )
                    self._vectors = np.ascontiguousarray(expanded_vecs[kept_idx], dtype=np.float32)
                    self._sku_indices = np.ascontiguousarray(expanded_skus[kept_idx], dtype=np.int32)
                else:
                    self._vectors = np.ascontiguousarray(expanded_vecs, dtype=np.float32)
                    self._sku_indices = np.ascontiguousarray(expanded_skus, dtype=np.int32)

            self._update_count += 1
            now_iso = datetime.now(timezone.utc).isoformat()
            prev_samples = int(self._sku_meta.get(sku, {}).get("absorbed_vectors", 0))
            shard_count = int(np.sum(self._sku_indices == sku_id))
            self._sku_meta[sku] = {
                "sku": sku,
                "sku_id": sku_id,
                "shard_vectors": shard_count,
                "absorbed_vectors": prev_samples + int(new_embeddings.shape[0]),
                "updated_at": now_iso,
            }
            # Refresh shard counts for all SKUs after consolidation
            for s_name, s_id in self._sku_to_id.items():
                if s_name in self._sku_meta:
                    self._sku_meta[s_name]["shard_vectors"] = int(np.sum(self._sku_indices == s_id))

            if self.bank_path is not None:
                self.save()

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "sku": sku,
                "bank_size": int(self._vectors.shape[0]),
                "max_vectors": self.max_vectors,
                "feature_dim": int(self._vectors.shape[1]),
                "sku_count": len(self._sku_meta),
                "elapsed_ms": elapsed_ms,
                "update_count": self._update_count,
            }

    def query_distances(self, patches: np.ndarray, sku: Optional[str] = None) -> np.ndarray:
        """Compute O(1)-bounded nearest-neighbor L2 distances to the ContCore bank."""
        with self._lock:
            if self._vectors is None or self._vectors.shape[0] == 0:
                return np.zeros(patches.shape[0], dtype=np.float32)
            bank = self._vectors
            if sku is not None and sku in self._sku_to_id and self._sku_indices is not None:
                mask = self._sku_indices == self._sku_to_id[sku]
                if np.sum(mask) >= 16:
                    bank = self._vectors[mask]

        normed = _l2_normalize(patches)
        sims = normed @ bank.T
        max_sim = np.max(sims, axis=1)
        return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * max_sim)).astype(np.float32)

    def save(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path is not None else self.bank_path
        if target is None or self._vectors is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(
            {
                "max_vectors": self.max_vectors,
                "sku_to_id": self._sku_to_id,
                "sku_meta": self._sku_meta,
                "update_count": self._update_count,
            }
        )
        np.savez_compressed(
            str(target),
            vectors=self._vectors,
            sku_indices=self._sku_indices,
            meta_json=np.array(meta_json),
        )

    def load(self, path: Optional[Path] = None) -> bool:
        target = Path(path) if path is not None else self.bank_path
        if target is None or not target.exists():
            return False
        try:
            data = np.load(str(target), allow_pickle=False)
            vecs = data["vectors"].astype(np.float32)
            skus = data["sku_indices"].astype(np.int32)
            meta = json.loads(str(data["meta_json"].item()))
            with self._lock:
                self._vectors = np.ascontiguousarray(vecs[: self.max_vectors], dtype=np.float32)
                self._sku_indices = np.ascontiguousarray(skus[: self.max_vectors], dtype=np.int32)
                self._sku_to_id = dict(meta.get("sku_to_id", {}))
                self._sku_meta = dict(meta.get("sku_meta", {}))
                self._update_count = int(meta.get("update_count", 0))
            logger.info("Loaded ContCoreMemoryBank (%d/%d vectors, %d SKUs)", self.size, self.max_vectors, len(self._sku_meta))
            return True
        except Exception as exc:
            logger.warning("Failed to load ContCoreMemoryBank from %s: %s", target, exc)
            return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "size": 0 if self._vectors is None else int(self._vectors.shape[0]),
                "max_vectors": self.max_vectors,
                "utilization_pct": round((self.size / self.max_vectors) * 100.0, 1),
                "feature_dim": self.dim,
                "update_count": self._update_count,
                "skus": list(self._sku_meta.values()),
            }
