"""VisionGuard Edge — PatchCore Anomaly Engine, Secondary Inspector, and VLM Escalation."""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np

from backend.config import Settings
from backend.contcore import ContCoreMemoryBank

logger = logging.getLogger("visionguard.engine")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
INPUT_SIZE = 224
FEATURE_GRID = 28
PROJ_DIM = 1024
REWEIGHT_K = 9


@dataclass
class InspectionResult:
    """Structured output from a single frame inspection."""

    anomaly_score: float
    is_defect: bool
    severity: str  # OK | WARNING | CRITICAL
    inference_ms: float
    bbox: Optional[list[int]] = None  # [x, y, w, h] in original frame coordinates
    heatmap_bgr: Optional[np.ndarray] = None
    overlay_bgr: Optional[np.ndarray] = None
    calibrated: bool = False
    runtime_backend: str = "fallback"


@dataclass
class SecondaryResult:
    """Output from strided OCR + OpenCV counting & dimensional inspection."""

    ocr_text: str = ""
    batch_code: str = ""
    expiry_date: str = ""
    ocr_pass: bool = True
    item_count: int = 0
    count_pass: bool = True
    width_mm: float = 0.0
    height_mm: float = 0.0
    dim_pass: bool = True
    secondary_pass: bool = True
    contours: list[list[int]] = field(default_factory=list)


def _preprocess_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Resize BGR image to 224x224, convert to RGB NCHW float32 normalized for ImageNet."""
    resized = cv2.resize(frame_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
    return (nchw - IMAGENET_MEAN) / IMAGENET_STD


def _greedy_kcenter_coreset(
    features: np.ndarray,
    coreset_ratio: float = 0.15,
    max_samples: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Greedy k-Center Coreset subsampling in unnormalized Euclidean embedding space."""
    n = features.shape[0]
    target = min(max(64, int(n * coreset_ratio)), max_samples, n)
    if target >= n:
        return features.astype(np.float32)

    rng = np.random.default_rng(seed)
    if n > 12000:
        pool_idx = rng.choice(n, size=12000, replace=False)
        pool = features[pool_idx]
    else:
        pool = features

    m = pool.shape[0]
    target = min(target, m)
    selected = np.empty(target, dtype=np.int64)
    first_idx = int(rng.integers(0, m))
    selected[0] = first_idx

    # Exact Euclidean squared distance: ||a - b||^2 = ||a||^2 + ||b||^2 - 2*(a . b)
    pool_norm2 = np.sum(pool * pool, axis=1)
    min_dist = np.maximum(
        0.0,
        pool_norm2 + pool_norm2[first_idx] - 2.0 * (pool @ pool[first_idx]),
    )

    for i in range(1, target):
        next_idx = int(np.argmax(min_dist))
        selected[i] = next_idx
        dist_new = np.maximum(
            0.0,
            pool_norm2 + pool_norm2[next_idx] - 2.0 * (pool @ pool[next_idx]),
        )
        min_dist = np.minimum(min_dist, dist_new)

    return np.ascontiguousarray(pool[selected], dtype=np.float32)


class _FallbackPatchExtractor:
    """Fast deterministic multi-scale OpenCV patch descriptor used while ONNX initializes or offline."""

    name = "opencv_fallback"

    def extract(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return (784, 64) L2-normalized local patch descriptors on a 28x28 grid."""
        img = cv2.resize(frame_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

        # Stack 8 channels: L, A, B, gray, gx, gy, grad_mag, laplacian -> 8x8 blocks -> 28x28 grid
        feat_map = np.dstack([lab, gray, gx, gy, mag, lap])  # (224, 224, 8)
        # Reshape into (28, 8, 28, 8, 8) -> compute mean and std per 8x8 patch -> 16 dims
        blocks = feat_map.reshape(FEATURE_GRID, 8, FEATURE_GRID, 8, 8)
        mean_b = blocks.mean(axis=(1, 3))  # (28, 28, 8)
        std_b = blocks.std(axis=(1, 3))    # (28, 28, 8)
        max_b = blocks.max(axis=(1, 3))    # (28, 28, 8)
        min_b = blocks.min(axis=(1, 3))    # (28, 28, 8)
        patches = np.concatenate([mean_b, std_b, max_b, min_b], axis=-1).reshape(-1, 32)
        norms = np.linalg.norm(patches, axis=1, keepdims=True) + 1e-8
        return (patches / norms).astype(np.float32)


class PatchCoreEngine:
    """Unsupervised PatchCore anomaly detector backed by WideResNet50-2 ONNX + OpenVINO/ORT."""

    def __init__(self, settings: Settings, lazy_backbone: bool = True) -> None:
        self.settings = settings
        self.active_sku = settings.ACTIVE_SKU
        self.onnx_path = settings.MODELS_DIR / "wide_resnet50_2_patchcore.onnx"
        self.ir_fp16_path = settings.MODELS_DIR / "wide_resnet50_2_patchcore_fp16.xml"

        self._lock = threading.RLock()
        self._fallback = _FallbackPatchExtractor()
        self._ov_compiled: Any = None
        self._ov_infer_request: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = "input"
        self._runtime_backend: str = "opencv_fallback"
        self._backbone_ready = threading.Event()
        self._backbone_error: Optional[str] = None

        # Active memory bank (Global + Autonomous Foveated High-Res Micro-Zoom Coreset + ContCore O(1) Bank)
        self.contcore = ContCoreMemoryBank(
            max_vectors=2048,
            bank_path=settings.MODELS_DIR / "contcore_bank.npz",
        )
        self._coreset: Optional[np.ndarray] = None
        self._fovea_coreset: Optional[np.ndarray] = None
        self._score_low: float = 0.12
        self._score_high: float = 0.65
        self._fovea_low: float = 0.12
        self._fovea_high: float = 0.65
        self._calibrated: bool = False
        self._calibrated_at: Optional[str] = None
        self._calibration_samples: int = 0
        self._feature_dim: int = 32

        # Rolling uncalibrated baseline (used only until operator calibrates an SKU)
        self._baseline_buffer: list[np.ndarray] = []

        # Calibration state tracking for UI polling
        self.calibration_state: dict[str, Any] = {
            "status": "IDLE",
            "sku": self.active_sku,
            "progress": 0,
            "message": "Ready for calibration",
            "started_at": None,
            "finished_at": None,
        }

        if self.onnx_path.exists():
            self._load_onnx_runtime()
            self._load_sku_memory_bank(self.active_sku)
        elif lazy_backbone:
            # Start ONNX export & compile in background so FastAPI boots immediately
            threading.Thread(
                target=self._init_backbone_worker,
                name="patchcore-backbone-init",
                daemon=True,
            ).start()
        else:
            self._init_backbone_worker()

    def _init_backbone_worker(self) -> None:
        try:
            if not self.onnx_path.exists():
                self._export_wideresnet_onnx()
            self._load_onnx_runtime()
            self._load_sku_memory_bank(self.active_sku)
        except Exception as exc:
            self._backbone_error = str(exc)
            logger.warning(
                "WideResNet50-2 ONNX initialization fell back to OpenCV descriptor: %s",
                exc,
            )
        finally:
            self._backbone_ready.set()

    def ensure_backbone_ready(self, timeout: float = 180.0) -> str:
        """Block until backbone export/compile finishes (used by calibration & benchmarks)."""
        if not self._backbone_ready.is_set():
            self._backbone_ready.wait(timeout=timeout)
        return self._runtime_backend

    def _export_wideresnet_onnx(self) -> None:
        """Build timm WideResNet50-2 (layer2 + layer3) PatchCore extractor and export to ONNX."""
        import timm
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        logger.info("Exporting timm wide_resnet50_2 PatchCore backbone to %s ...", self.onnx_path)
        self.onnx_path.parent.mkdir(parents=True, exist_ok=True)

        class _WideResNetPatchCore(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = timm.create_model(
                    "wide_resnet50_2",
                    pretrained=True,
                    features_only=True,
                    out_indices=(2, 3),
                )
                self.avgpool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
                # Fixed deterministic Johnson-Lindenstrauss projection 1536 -> 512 (preserves Euclidean norms!)
                gen = torch.Generator().manual_seed(2026)
                proj = torch.randn(1536, PROJ_DIM, generator=gen) / (PROJ_DIM ** 0.5)
                self.register_buffer("proj", proj)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                f2, f3 = self.backbone(x)
                f3_up = F.interpolate(
                    f3, size=f2.shape[-2:], mode="bilinear", align_corners=False
                )
                fused = torch.cat([f2, f3_up], dim=1)  # (B, 1536, 28, 28)
                pooled = self.avgpool(fused)
                # Preserve activation magnitude (unnormalized Euclidean PatchCore)
                tokens = pooled.flatten(2).transpose(1, 2)
                return torch.matmul(tokens, self.proj)

        model = _WideResNetPatchCore().eval()
        dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        tmp_path = self.onnx_path.with_suffix(".onnx.tmp")

        with torch.no_grad():
            export_kwargs = dict(
                input_names=["input"],
                output_names=["patches"],
                opset_version=17,
                do_constant_folding=True,
            )
            try:
                torch.onnx.export(model, dummy, str(tmp_path), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(model, dummy, str(tmp_path), **export_kwargs)
        tmp_path.replace(self.onnx_path)
        logger.info("Exported WideResNet50-2 ONNX model successfully (%s)", self.onnx_path)

    def _load_onnx_runtime(self) -> None:
        """Compile ONNX model with OpenVINO (preferred) or ONNXRuntime fallback."""
        # Try OpenVINO first (prefer compressed FP16 IR if present)
        try:
            from openvino import Core

            core = Core()
            model_path = self.ir_fp16_path if self.ir_fp16_path.exists() else self.onnx_path
            model = core.read_model(str(model_path))
            compiled = core.compile_model(
                model,
                "CPU",
                {"PERFORMANCE_HINT": "LATENCY"},
            )
            infer_req = compiled.create_infer_request()
            # Warmup run using zero-copy share_inputs=True
            dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            _ = infer_req.infer({0: dummy}, share_inputs=True)
            with self._lock:
                self._ov_compiled = compiled
                self._ov_infer_request = infer_req
                self._runtime_backend = (
                    "openvino_cpu_fp16" if model_path == self.ir_fp16_path else "openvino_cpu"
                )
                self._feature_dim = PROJ_DIM
                self._baseline_buffer.clear()
            logger.info("PatchCore runtime active: %s (WideResNet50-2)", self._runtime_backend)
            self._backbone_ready.set()
            return
        except Exception as exc:
            logger.warning("OpenVINO compile unavailable (%s); trying ONNXRuntime...", exc)

        # Fallback to ONNXRuntime
        try:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = [
                p
                for p in ("CoreMLExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()
            ]
            session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_opts,
                providers=providers or ["CPUExecutionProvider"],
            )
            input_name = session.get_inputs()[0].name
            dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            _ = session.run(None, {input_name: dummy})
            with self._lock:
                self._ort_session = session
                self._ort_input_name = input_name
                self._runtime_backend = f"onnxruntime ({providers[0] if providers else 'CPU'})"
                self._feature_dim = PROJ_DIM
                self._baseline_buffer.clear()
            logger.info("PatchCore runtime active: %s", self._runtime_backend)
            self._backbone_ready.set()
            return
        except Exception as exc:
            logger.error("ONNXRuntime load failed: %s", exc)
            self._backbone_error = str(exc)

    def _extract_patches(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Extract (784, D) patch embeddings using OpenVINO InferRequest (share_inputs=True)."""
        if self._ov_infer_request is not None:
            inp = np.ascontiguousarray(_preprocess_bgr(frame_bgr), dtype=np.float32)
            with self._lock:
                out = self._ov_infer_request.infer({0: inp}, share_inputs=True)
                arr = next(iter(out.values()))[0]
            return np.ascontiguousarray(arr, dtype=np.float32)

        if self._ov_compiled is not None:
            inp = _preprocess_bgr(frame_bgr)
            out = self._ov_compiled([inp])[0]
            return np.ascontiguousarray(out[0], dtype=np.float32)

        if self._ort_session is not None:
            inp = _preprocess_bgr(frame_bgr)
            out = self._ort_session.run(None, {self._ort_input_name: inp})[0]
            return np.ascontiguousarray(out[0], dtype=np.float32)

        return self._fallback.extract(frame_bgr)

    def _sku_model_dir(self, sku: str) -> Path:
        safe_sku = re.sub(r"[^a-zA-Z0-9_\-]", "_", sku).strip("_") or "default_sku"
        return self.settings.MODELS_DIR / safe_sku

    def _load_sku_memory_bank(self, sku: str) -> bool:
        """Load saved global + foveated coreset memory banks and calibration for an SKU."""
        sku_dir = self._sku_model_dir(sku)
        coreset_path = sku_dir / "coreset.npy"
        fovea_path = sku_dir / "fovea_coreset.npy"
        meta_path = sku_dir / "meta.json"
        if not (coreset_path.exists() and meta_path.exists()):
            return False

        try:
            coreset = np.load(str(coreset_path)).astype(np.float32)
            fovea_coreset = (
                np.load(str(fovea_path)).astype(np.float32) if fovea_path.exists() else None
            )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if coreset.ndim != 2 or coreset.shape[1] != self._feature_dim:
                logger.warning(
                    "Saved coreset dim (%s) does not match active backbone dim (%d); skipping.",
                    coreset.shape,
                    self._feature_dim,
                )
                return False

            with self._lock:
                self._coreset = np.ascontiguousarray(coreset, dtype=np.float32)
                self._fovea_coreset = (
                    np.ascontiguousarray(fovea_coreset, dtype=np.float32)
                    if fovea_coreset is not None and fovea_coreset.shape[1] == self._feature_dim
                    else None
                )
                self._score_low = float(meta.get("score_low", 0.12))
                self._score_high = float(meta.get("score_high", 0.65))
                self._fovea_low = float(meta.get("fovea_low", self._score_low))
                self._fovea_high = float(meta.get("fovea_high", self._score_high))
                self._calibrated = True
                self._calibrated_at = meta.get("calibrated_at")
                self._calibration_samples = int(meta.get("num_images", 0))
                self.active_sku = sku
            logger.info("Loaded calibrated memory bank for SKU '%s' (%s)", sku, coreset.shape)
            return True
        except Exception as exc:
            logger.warning("Failed to load memory bank for SKU '%s': %s", sku, exc)
            return False

    @staticmethod
    def _reweighted_patchcore_score(
        patches: np.ndarray,
        coreset: np.ndarray,
        c_norm2: np.ndarray,
        skip_self: bool = False,
    ) -> tuple[float, np.ndarray]:
        """PatchCore CVPR-2022 softmax neighborhood re-weighted anomaly score + patch map."""
        p_norm2 = np.sum(patches * patches, axis=1, keepdims=True)
        d2 = np.maximum(0.0, p_norm2 + c_norm2 - 2.0 * (patches @ coreset.T))
        k = min(REWEIGHT_K + (1 if skip_self else 0), coreset.shape[0])
        if k >= 3:
            kth = np.partition(d2, k - 1, axis=1)[:, :k]
            kth_sorted = np.sort(kth, axis=1)
            if skip_self:
                kth_sorted = kth_sorted[:, 1:]
            dists_k = np.sqrt(kth_sorted)
            min_dists = dists_k[:, 0]
            max_idx = int(np.argmax(min_dists))
            nb = dists_k[max_idx]
            # Softmax neighborhood re-weighting (Roth et al. eq. 7)
            scaled = nb - np.max(nb)
            w = 1.0 - float(np.exp(scaled[0]) / np.sum(np.exp(scaled)))
            score = float(w * nb[0])
            return score, min_dists
        min_dists = np.sqrt(np.min(d2, axis=1))
        return float(np.max(min_dists)), min_dists

    @staticmethod
    def _extract_fovea_crops(frame_bgr: np.ndarray) -> list[np.ndarray]:
        """Extract 5 high-resolution 2x foveated crops (center + 4 overlapping quadrants)."""
        h, w = frame_bgr.shape[:2]
        ch, cw = max(64, int(h * 0.55)), max(64, int(w * 0.55))
        cy, cx = (h - ch) // 2, (w - cw) // 2
        return [
            frame_bgr[cy : cy + ch, cx : cx + cw],
            frame_bgr[0:ch, 0:cw],
            frame_bgr[0:ch, w - cw : w],
            frame_bgr[h - ch : h, 0:cw],
            frame_bgr[h - ch : h, w - cw : w],
        ]

    @staticmethod
    def _crop_hotspot_fovea(frame_bgr: np.ndarray, patch_idx: int) -> np.ndarray:
        """Crop a high-resolution 2x fovea centered on the peak anomaly patch."""
        h, w = frame_bgr.shape[:2]
        py, px = divmod(patch_idx, FEATURE_GRID)
        cy = int(((py + 0.5) / FEATURE_GRID) * h)
        cx = int(((px + 0.5) / FEATURE_GRID) * w)
        ch, cw = max(64, int(h * 0.50)), max(64, int(w * 0.50))
        y1 = max(0, min(h - ch, cy - ch // 2))
        x1 = max(0, min(w - cw, cx - cw // 2))
        return frame_bgr[y1 : y1 + ch, x1 : x1 + cw]

    def calibrate_line(
        self,
        sku: str,
        image_dir: Path | str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> dict[str, Any]:
        """1-click calibration: builds greedy k-center coreset from golden normal images."""
        t0 = time.perf_counter()
        img_dir = Path(image_dir)
        image_paths = sorted(
            p
            for p in img_dir.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if len(image_paths) < 3:
            raise ValueError(
                f"Need at least 3 golden images in {img_dir} (found {len(image_paths)})."
            )

        def _report(pct: int, msg: str) -> None:
            self.calibration_state.update({"progress": pct, "message": msg})
            if progress_cb:
                progress_cb(pct, msg)

        self.calibration_state.update(
            {
                "status": "RUNNING",
                "sku": sku,
                "progress": 5,
                "message": "Ensuring WideResNet50-2 backbone is ready...",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
        )
        self.ensure_backbone_ready(timeout=180.0)

        all_patches: list[np.ndarray] = []
        fovea_patches: list[np.ndarray] = []
        valid_images = 0
        total = len(image_paths)
        for idx, img_path in enumerate(image_paths):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            patches = self._extract_patches(frame)
            all_patches.append(patches)
            # Sample high-res fovea center crop for micro-defect inspection on up to 20 images
            if valid_images < 20:
                h, w = frame.shape[:2]
                ch, cw = max(64, int(h * 0.50)), max(64, int(w * 0.50))
                cy, cx = (h - ch) // 2, (w - cw) // 2
                fovea_patches.append(self._extract_patches(frame[cy : cy + ch, cx : cx + cw]))
            valid_images += 1
            pct = 10 + int(((idx + 1) / total) * 55)
            _report(pct, f"Extracted global + foveated features {idx + 1}/{total}")

        if valid_images < 3:
            raise ValueError("Fewer than 3 readable images found for calibration.")

        stacked = np.concatenate(all_patches, axis=0)
        _report(70, f"Building greedy k-center coreset from {stacked.shape[0]} patches...")

        coreset = _greedy_kcenter_coreset(stacked, coreset_ratio=0.15, max_samples=2500)
        fovea_coreset = (
            _greedy_kcenter_coreset(np.concatenate(fovea_patches, axis=0), coreset_ratio=0.12, max_samples=1500)
            if fovea_patches
            else None
        )
        _report(85, "Computing LOO re-weighted normal score distribution...")

        # Self-calibrating LOO re-weighted score distribution so normal p95 sits ~0.40 and defects >0.55
        c_norm2 = np.sum(coreset * coreset, axis=1)[None, :]
        raw_scores: list[float] = []
        for patches in all_patches:
            s, _ = self._reweighted_patchcore_score(patches, coreset, c_norm2, skip_self=True)
            raw_scores.append(s)

        med_s = float(np.median(raw_scores))
        mad_s = float(np.median(np.abs(np.array(raw_scores) - med_s))) * 1.4826 + 1e-4
        p95_s = float(np.percentile(raw_scores, 95))
        score_low = max(0.0, med_s - 0.5 * mad_s)
        # Map p95_s -> ~0.42 so threshold 0.55 aligns with optimal per-SKU boundary
        score_high = max(score_low + 1e-3, score_low + max((p95_s - score_low) / 0.42, 4.5 * mad_s))

        fovea_low, fovea_high = score_low, score_high
        if fovea_coreset is not None and fovea_patches:
            fc_norm2 = np.sum(fovea_coreset * fovea_coreset, axis=1)[None, :]
            f_scores = [
                self._reweighted_patchcore_score(fp, fovea_coreset, fc_norm2, skip_self=True)[0]
                for fp in fovea_patches
            ]
            f_med = float(np.median(f_scores))
            f_mad = float(np.median(np.abs(np.array(f_scores) - f_med))) * 1.4826 + 1e-4
            f_p95 = float(np.percentile(f_scores, 95))
            fovea_low = max(0.0, f_med - 0.5 * f_mad)
            fovea_high = max(fovea_low + 1e-3, fovea_low + max((f_p95 - fovea_low) / 0.42, 4.5 * f_mad))

        sku_dir = self._sku_model_dir(sku)
        sku_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(sku_dir / "coreset.npy"), coreset)
        if fovea_coreset is not None:
            np.save(str(sku_dir / "fovea_coreset.npy"), fovea_coreset)

        calibrated_at = datetime.now(timezone.utc).isoformat()
        elapsed_s = round(time.perf_counter() - t0, 2)
        meta = {
            "sku": sku,
            "num_images": valid_images,
            "total_patches": int(stacked.shape[0]),
            "coreset_size": int(coreset.shape[0]),
            "fovea_coreset_size": int(fovea_coreset.shape[0]) if fovea_coreset is not None else 0,
            "feature_dim": int(coreset.shape[1]),
            "runtime_backend": self._runtime_backend,
            "score_low": round(score_low, 6),
            "score_high": round(score_high, 6),
            "fovea_low": round(fovea_low, 6),
            "fovea_high": round(fovea_high, 6),
            "median_raw_score": round(med_s, 6),
            "mad_raw_score": round(mad_s, 6),
            "elapsed_seconds": elapsed_s,
            "calibrated_at": calibrated_at,
            "baseline_threshold": float(self.settings.ANOMALY_THRESHOLD),
        }
        meta_text = json.dumps(meta, indent=2)
        (sku_dir / "meta.json").write_text(meta_text, encoding="utf-8")
        (sku_dir / "model_meta.json").write_text(meta_text, encoding="utf-8")

        with self._lock:
            self._coreset = coreset
            self._fovea_coreset = fovea_coreset
            self._score_low = score_low
            self._score_high = score_high
            self._fovea_low = fovea_low
            self._fovea_high = fovea_high
            self._calibrated = True
            self._calibrated_at = calibrated_at
            self._calibration_samples = valid_images
            self.active_sku = sku

        # Mirror into O(1) ContCore incremental memory bank for multi-SKU sharding
        self.contcore.incremental_update(coreset, sku=sku)

        self.calibration_state.update(
            {
                "status": "COMPLETED",
                "sku": sku,
                "progress": 100,
                "message": f"Calibrated '{sku}' on {valid_images} images in {elapsed_s}s",
                "finished_at": calibrated_at,
                "meta": meta,
            }
        )
        logger.info("Calibration complete for SKU '%s' in %.2fs", sku, elapsed_s)
        return meta

    def inspect_frame(
        self,
        frame_bgr: np.ndarray,
        threshold: Optional[float] = None,
        critical_threshold: Optional[float] = None,
        render_overlay: bool = True,
    ) -> InspectionResult:
        """Run PatchCore inference, normalize score to 0.0-1.0, and build heatmap + bbox."""
        thresh = self.settings.ANOMALY_THRESHOLD if threshold is None else threshold
        crit = self.settings.CRITICAL_THRESHOLD if critical_threshold is None else critical_threshold

        t0 = time.perf_counter()
        patches = self._extract_patches(frame_bgr)  # (784, D)

        with self._lock:
            coreset = self._coreset
            fovea_coreset = self._fovea_coreset
            score_low = self._score_low
            score_high = self._score_high
            fovea_low = self._fovea_low
            fovea_high = self._fovea_high
            calibrated = self._calibrated
            backend = self._runtime_backend

            # Auto-bootstrap an uncalibrated baseline from initial frames so UI works immediately
            if coreset is None:
                if len(self._baseline_buffer) < 8:
                    self._baseline_buffer.append(patches[::4])
                    coreset = np.concatenate(self._baseline_buffer, axis=0)
                else:
                    coreset = np.concatenate(self._baseline_buffer, axis=0)
                score_low = 0.08
                score_high = 0.65

        # PatchCore CVPR-2022 softmax neighborhood re-weighted Euclidean score
        c_norm2 = np.sum(coreset * coreset, axis=1)[None, :]
        raw_score, patch_dists = self._reweighted_patchcore_score(
            patches, coreset, c_norm2, skip_self=False
        )
        norm_score = float(
            np.clip((raw_score - score_low) / max(score_high - score_low, 1e-6), 0.0, 1.0)
        )

        # Autonomous Foveated High-Res Micro-Zoom:
        # On borderline/suspicious frames (0.20..0.75), zoom 2x into the peak anomaly hotspot
        # to catch 1-2px micro-cracks without slowing down clearly-pass or clearly-fail frames!
        if fovea_coreset is not None and 0.20 <= norm_score <= 0.75 and min(frame_bgr.shape[:2]) >= 320:
            peak_idx = int(np.argmax(patch_dists))
            fovea_crop = self._crop_hotspot_fovea(frame_bgr, peak_idx)
            f_patches = self._extract_patches(fovea_crop)
            fc_norm2 = np.sum(fovea_coreset * fovea_coreset, axis=1)[None, :]
            f_raw, _ = self._reweighted_patchcore_score(
                f_patches, fovea_coreset, fc_norm2, skip_self=False
            )
            f_norm = float(
                np.clip((f_raw - fovea_low) / max(fovea_high - fovea_low, 1e-6), 0.0, 1.0)
            )
            norm_score = float(np.clip(0.55 * norm_score + 0.45 * f_norm, 0.0, 1.0))

        # Pixel-level heatmap & defect bounding box
        h, w = frame_bgr.shape[:2]
        patch_map = patch_dists.reshape(FEATURE_GRID, FEATURE_GRID)
        norm_map = np.clip(
            (patch_map - score_low) / max(score_high - score_low, 1e-6), 0.0, 1.0
        )
        heat_full = cv2.resize(norm_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        heat_full = cv2.GaussianBlur(heat_full, (15, 15), 0)

        is_defect = norm_score >= thresh
        if norm_score >= crit:
            severity = "CRITICAL"
        elif is_defect:
            severity = "WARNING"
        else:
            severity = "OK"

        bbox: Optional[list[int]] = None
        if is_defect:
            mask = (heat_full >= max(thresh * 0.85, 0.35)).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 64:
                    x, y, bw, bh = cv2.boundingRect(largest)
                    bbox = [int(x), int(y), int(bw), int(bh)]

        heatmap_bgr = None
        overlay_bgr = None
        if render_overlay:
            heat_u8 = np.clip(heat_full * 255.0, 0, 255).astype(np.uint8)
            heatmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
            alpha = 0.38 if is_defect else 0.16
            overlay_bgr = cv2.addWeighted(frame_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0.0)
            if bbox is not None:
                x, y, bw, bh = bbox
                color = (0, 0, 255) if severity == "CRITICAL" else (0, 165, 255)
                cv2.rectangle(overlay_bgr, (x, y), (x + bw, y + bh), color, 2)
                cv2.putText(
                    overlay_bgr,
                    f"{severity} {norm_score:.2f}",
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return InspectionResult(
            anomaly_score=round(norm_score, 4),
            is_defect=is_defect,
            severity=severity,
            inference_ms=inference_ms,
            bbox=bbox,
            heatmap_bgr=heatmap_bgr,
            overlay_bgr=overlay_bgr,
            calibrated=calibrated,
            runtime_backend=backend,
        )

    def absorb_normal_frames(
        self,
        sku: str,
        frames_bgr: list[np.ndarray],
    ) -> dict[str, Any]:
        """Incrementally absorb verified normal frames into ContCore without full retraining."""
        if not frames_bgr:
            raise ValueError("No frames provided for incremental absorption.")
        self.ensure_backbone_ready(timeout=120.0)
        extracted = [self._extract_patches(f) for f in frames_bgr if f is not None]
        if not extracted:
            raise ValueError("No valid frames could be processed.")
        stacked = np.concatenate(extracted, axis=0)
        res = self.contcore.incremental_update(stacked, sku=sku)
        with self._lock:
            self.active_sku = sku
            self._calibrated = True
        return res

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_sku": self.active_sku,
                "runtime_backend": self._runtime_backend,
                "backbone_ready": self._backbone_ready.is_set(),
                "backbone_error": self._backbone_error,
                "calibrated": self._calibrated,
                "calibrated_at": self._calibrated_at,
                "calibration_samples": self._calibration_samples,
                "coreset_size": int(self._coreset.shape[0]) if self._coreset is not None else 0,
                "contcore": self.contcore.status(),
                "calibration_state": self.calibration_state,
            }


# Alias for scalable VisionGuardEngine API
VisionGuardEngine = PatchCoreEngine


class SecondaryInspector:
    """Strided PaddleOCR batch/expiry checker + OpenCV item counting & mm dimensional check."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._batch_re = re.compile(settings.OCR_BATCH_REGEX, re.IGNORECASE)
        self._expiry_re = re.compile(settings.OCR_EXPIRY_REGEX, re.IGNORECASE)
        self._frame_counter = 0
        self._ocr_engine: Any = None
        self._ocr_backend = "none"
        self._ocr_initialized = False
        self._last_ocr = {
            "ocr_text": "",
            "batch_code": "",
            "expiry_date": "",
            "ocr_pass": True,
        }

    def _lazy_init_ocr(self) -> None:
        if self._ocr_initialized:
            return
        self._ocr_initialized = True
        try:
            from paddleocr import PaddleOCR

            self._ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            self._ocr_backend = "paddleocr"
            logger.info("SecondaryInspector: PaddleOCR initialized")
        except Exception as exc:
            self._ocr_engine = None
            self._ocr_backend = "opencv_regex_fallback"
            logger.info("SecondaryInspector: PaddleOCR unavailable (%s); using lightweight fallback", exc)

    def _run_ocr(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        self._lazy_init_ocr()
        texts: list[str] = []
        if self._ocr_engine is not None:
            try:
                result = self._ocr_engine.ocr(frame_bgr, cls=True)
                if result:
                    for page in result:
                        if not page:
                            continue
                        for line in page:
                            if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                                texts.append(str(line[1][0]))
            except Exception as exc:
                logger.debug("PaddleOCR inference skipped: %s", exc)

        joined = " | ".join(t.strip() for t in texts if t.strip())
        batch_match = self._batch_re.search(joined)
        expiry_match = self._expiry_re.search(joined)
        batch_code = batch_match.group(0) if batch_match else ""
        expiry_date = expiry_match.group(0) if expiry_match else ""

        # If OCR engine produced text, validate regex; if no text engine installed, remain non-blocking
        ocr_pass = True
        if self._ocr_engine is not None and joined:
            ocr_pass = bool(batch_code or expiry_date)

        return {
            "ocr_text": joined[:120],
            "batch_code": batch_code,
            "expiry_date": expiry_date,
            "ocr_pass": ocr_pass,
        }

    def inspect(self, frame_bgr: np.ndarray) -> SecondaryResult:
        """Run OpenCV counting + mm metrology every frame and OCR every N frames."""
        self._frame_counter += 1
        if self._frame_counter % max(1, self.settings.OCR_STRIDE_FRAMES) == 1:
            self._last_ocr = self._run_ocr(frame_bgr)

        # OpenCV foreground segmentation for counting & dimensional checks
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = (frame_bgr.shape[0] * frame_bgr.shape[1]) * 0.015
        valid_boxes: list[list[int]] = []
        primary_w_mm = 0.0
        primary_h_mm = 0.0
        max_area = 0.0

        px_per_mm = max(self.settings.PIXELS_PER_MM, 0.1)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            valid_boxes.append([int(x), int(y), int(bw), int(bh)])
            if area > max_area:
                max_area = area
                primary_w_mm = round(bw / px_per_mm, 2)
                primary_h_mm = round(bh / px_per_mm, 2)

        item_count = len(valid_boxes)
        count_pass = item_count == self.settings.EXPECTED_ITEM_COUNT if item_count > 0 else True
        dim_pass = True
        if primary_w_mm > 0:
            dim_pass = abs(primary_w_mm - self.settings.DIM_TARGET_MM) <= self.settings.DIM_TOLERANCE_MM

        ocr_pass = bool(self._last_ocr["ocr_pass"])
        return SecondaryResult(
            ocr_text=str(self._last_ocr["ocr_text"]),
            batch_code=str(self._last_ocr["batch_code"]),
            expiry_date=str(self._last_ocr["expiry_date"]),
            ocr_pass=ocr_pass,
            item_count=item_count,
            count_pass=count_pass,
            width_mm=primary_w_mm,
            height_mm=primary_h_mm,
            dim_pass=dim_pass,
            secondary_pass=ocr_pass and count_pass and dim_pass,
            contours=valid_boxes,
        )


async def escalate_to_vlm(
    *,
    settings: Settings,
    frame_bgr: np.ndarray,
    bbox: Optional[list[int]],
    sku: str,
    anomaly_score: float,
    defect_id: int,
    db_update_cb: Optional[Callable[..., None]] = None,
) -> dict[str, Any]:
    """Async VLM escalation for uncertain scores (0.45-0.75) + active learning dataset capture."""
    # Crop around bbox if available, else full frame
    h, w = frame_bgr.shape[:2]
    if bbox and len(bbox) == 4:
        x, y, bw, bh = bbox
        pad = 24
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)
        crop = frame_bgr[y1:y2, x1:x2]
    else:
        crop = frame_bgr

    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    crop_bytes = buf.tobytes() if ok else b""

    # Save crop for Active Learning
    sku_al_dir = settings.ACTIVE_LEARNING_DIR / re.sub(r"[^a-zA-Z0-9_\-]", "_", sku)
    sku_al_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    crop_path = sku_al_dir / f"defect_{defect_id}_{ts_tag}.jpg"
    label_path = sku_al_dir / f"defect_{defect_id}_{ts_tag}.json"
    if crop_bytes:
        crop_path.write_bytes(crop_bytes)

    # Select configured OpenAI-compatible VLM endpoint (Gemini preferred, then Ollama)
    endpoint_url = ""
    api_key = ""
    model_name = ""
    provider = "none"

    if settings.GEMINI_API_KEY:
        provider = "gemini"
        endpoint_url = f"{settings.GEMINI_BASE_URL.rstrip('/')}/chat/completions"
        api_key = settings.GEMINI_API_KEY
        model_name = settings.GEMINI_MODEL
    elif settings.OLLAMA_API_KEY:
        provider = "ollama"
        endpoint_url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/chat/completions"
        api_key = settings.OLLAMA_API_KEY
        model_name = settings.OLLAMA_MODEL

    if not endpoint_url or not crop_bytes:
        fallback_record = {
            "provider": provider,
            "status": "PENDING_REVIEW",
            "sku": sku,
            "defect_id": defect_id,
            "anomaly_score": anomaly_score,
            "defect_confirmed": True,
            "defect_type": "uncertain_visual_anomaly",
            "root_cause": "VLM API key not configured; saved to active_learning for QA review.",
            "confidence": round(anomaly_score, 3),
            "recommended_action": "Inspect part manually and add to calibration or defect library.",
            "crop_file": crop_path.name,
        }
        label_path.write_text(json.dumps(fallback_record, indent=2), encoding="utf-8")
        if db_update_cb:
            db_update_cb(
                defect_id,
                status="PENDING_REVIEW",
                root_cause=fallback_record["root_cause"],
                confidence=fallback_record["confidence"],
                recommended_action=fallback_record["recommended_action"],
                raw_payload=fallback_record,
            )
        return fallback_record

    img_b64 = base64.b64encode(crop_bytes).decode("ascii")
    prompt = (
        f"You are an Industrial Quality Control AI inspecting SKU '{sku}' "
        f"(PatchCore anomaly score: {anomaly_score:.3f}). "
        "Analyze the crop and reply ONLY with valid JSON containing keys: "
        '"defect_confirmed" (bool), "defect_type" (string), "root_cause" (string), '
        '"confidence" (float 0-1), "recommended_action" (string).'
    )
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                ],
            }
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=3.0)) as client:
            resp = await client.post(
                endpoint_url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)

        record = {
            "provider": provider,
            "model": model_name,
            "status": "ANALYZED",
            "sku": sku,
            "defect_id": defect_id,
            "anomaly_score": anomaly_score,
            "crop_file": crop_path.name,
            **parsed,
        }
        label_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        if db_update_cb:
            db_update_cb(
                defect_id,
                status="ANALYZED",
                root_cause=str(parsed.get("root_cause", "")),
                confidence=float(parsed.get("confidence", 0.0)),
                recommended_action=str(parsed.get("recommended_action", "")),
                raw_payload=record,
            )
        return record
    except Exception as exc:
        logger.warning("VLM escalation failed (%s): %s", provider, exc)
        err_record = {
            "provider": provider,
            "status": "ERROR",
            "sku": sku,
            "defect_id": defect_id,
            "anomaly_score": anomaly_score,
            "root_cause": f"VLM escalation error: {exc}",
            "confidence": 0.0,
            "recommended_action": "Manual QA verification required.",
            "crop_file": crop_path.name,
        }
        label_path.write_text(json.dumps(err_record, indent=2), encoding="utf-8")
        if db_update_cb:
            db_update_cb(
                defect_id,
                status="ERROR",
                root_cause=err_record["root_cause"],
                confidence=0.0,
                recommended_action=err_record["recommended_action"],
                raw_payload=err_record,
            )
        return err_record
