"""Multimodal Audio Acquisition & Linear Kalman Filter Sensor Fusion for VisionGuard Edge.

Combines real-time acoustic spectral features (live microphone via sounddevice or
synthetic industrial motor/bearing fallback) with PatchCore visual anomaly scores
through a 2-state discrete Linear Kalman Filter to suppress single-sensor noise
and detect cross-modal correlated faults.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("visionguard.audio_fusion")


@dataclass
class AudioMetrics:
    """Latest acoustic spectral telemetry and unsupervised anomaly score."""

    audio_score: float = 0.0
    rms_db: float = -60.0
    spectral_centroid_hz: float = 0.0
    hf_energy_ratio: float = 0.0
    band_low: float = 0.0
    band_mid: float = 0.0
    band_high: float = 0.0
    zcr: float = 0.0
    peak_amp: float = 0.0
    active_mode: str = "SYNTHETIC_ACOUSTIC"
    sample_rate: int = 16000


class AudioGrabber:
    """Zero-backlog acoustic feature extractor supporting live microphone or synthetic factory audio."""

    def __init__(
        self,
        source: str = "default",
        sample_rate: int = 16000,
        chunk_ms: int = 64,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = max(256, int(sample_rate * chunk_ms / 1000))
        self._source = source
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reload_event = threading.Event()

        self._active_mode = "INITIALIZING"
        self._last_error: Optional[str] = None
        self._latest = AudioMetrics(sample_rate=sample_rate)

        # Rolling unsupervised normal baseline for 4 acoustic features:
        # [rms_db, centroid_hz, hf_ratio, zcr]
        self._baseline: deque[np.ndarray] = deque(maxlen=120)
        self._synth_phase = 0.0
        self._synth_tick = 0

        self._thread = threading.Thread(
            target=self._run,
            name="audio-grabber",
            daemon=True,
        )
        self._thread.start()

    def set_source(self, source: str) -> None:
        with self._lock:
            self._source = source
            self._last_error = None
            self._baseline.clear()
            self._reload_event.set()

    def get_latest_metrics(self) -> AudioMetrics:
        with self._lock:
            return AudioMetrics(**self._latest.__dict__)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured_source": self._source,
                "active_mode": self._active_mode,
                "sample_rate": self.sample_rate,
                "audio_score": self._latest.audio_score,
                "rms_db": self._latest.rms_db,
                "spectral_centroid_hz": self._latest.spectral_centroid_hz,
                "hf_energy_ratio": self._latest.hf_energy_ratio,
                "last_error": self._last_error,
            }

    def _extract_features(self, samples: np.ndarray) -> AudioMetrics:
        x = np.asarray(samples, dtype=np.float32).flatten()
        if x.size == 0:
            return AudioMetrics(active_mode=self._active_mode, sample_rate=self.sample_rate)

        # Remove DC offset
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
        rms_db = float(20.0 * math.log10(rms))
        peak_amp = float(np.max(np.abs(x)))

        # Zero-crossing rate
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

        # Hann-windowed FFT spectrum
        window = np.hanning(x.size).astype(np.float32)
        mag = np.abs(np.fft.rfft(x * window)) + 1e-9
        freqs = np.fft.rfftfreq(x.size, d=1.0 / self.sample_rate)
        mag_sum = float(np.sum(mag))
        centroid_hz = float(np.sum(freqs * mag) / mag_sum)
        hf_mask = freqs >= 2500.0
        low_mask = freqs < 500.0
        mid_mask = (freqs >= 500.0) & (freqs < 2500.0)
        hf_ratio = float(np.sum(mag[hf_mask]) / mag_sum)
        band_low = float(np.sum(mag[low_mask]) / mag_sum)
        band_mid = float(np.sum(mag[mid_mask]) / mag_sum)
        band_high = hf_ratio

        feat_vec = np.array([rms_db, centroid_hz, hf_ratio, zcr], dtype=np.float32)

        # Unsupervised z-score anomaly against rolling normal baseline
        if len(self._baseline) < 15:
            self._baseline.append(feat_vec)
            score = 0.08
        else:
            mat = np.stack(self._baseline, axis=0)
            mu = np.mean(mat, axis=0)
            sigma = np.std(mat, axis=0) + np.array([3.5, 250.0, 0.06, 0.04], dtype=np.float32)
            # Only penalize positive energy / high-frequency / spectral jumps
            z = np.maximum(0.0, (feat_vec - mu) / sigma)
            dist = float(np.sqrt(np.mean(z * z)))
            # Smooth sigmoid mapping to [0.0, 1.0]
            score = float(1.0 / (1.0 + math.exp(-1.9 * (dist - 1.5))))
            # Only update rolling baseline with calm/normal frames
            if score < 0.45:
                self._baseline.append(feat_vec)

        return AudioMetrics(
            audio_score=round(float(np.clip(score, 0.0, 1.0)), 4),
            rms_db=round(rms_db, 1),
            spectral_centroid_hz=round(centroid_hz, 1),
            hf_energy_ratio=round(hf_ratio, 3),
            band_low=round(band_low, 4),
            band_mid=round(band_mid, 4),
            band_high=round(band_high, 4),
            zcr=round(zcr, 4),
            peak_amp=round(peak_amp, 4),
            active_mode=self._active_mode,
            sample_rate=self.sample_rate,
        )

    def _generate_synthetic_audio(self) -> np.ndarray:
        """Simulate steady 120Hz/240Hz conveyor motor hum + periodic bearing scrape transients."""
        self._synth_tick += 1
        t = (np.arange(self.chunk_samples, dtype=np.float32) / self.sample_rate) + self._synth_phase
        self._synth_phase += self.chunk_samples / self.sample_rate

        # Normal motor hum + gentle belt noise
        sig = (
            0.03 * np.sin(2.0 * np.pi * 120.0 * t)
            + 0.015 * np.sin(2.0 * np.pi * 240.0 * t)
            + np.random.normal(0.0, 0.008, size=self.chunk_samples).astype(np.float32)
        )

        # Periodic acoustic fault burst aligned with conveyor defect cycles
        if 95 <= (self._synth_tick % 120) <= 112:
            sig += (
                0.18 * np.sin(2.0 * np.pi * 3400.0 * t)
                + 0.12 * np.sin(2.0 * np.pi * 5100.0 * t)
                + np.random.normal(0.0, 0.06, size=self.chunk_samples).astype(np.float32)
            )
        return sig

    def _run(self) -> None:
        chunk_s = self.chunk_samples / self.sample_rate

        while not self._stop_event.is_set():
            self._reload_event.clear()
            use_mic = self._source.strip().lower() != "synthetic"

            if use_mic:
                try:
                    import sounddevice as sd

                    device = None if self._source.strip().lower() == "default" else self._source
                    with sd.InputStream(
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                        blocksize=self.chunk_samples,
                        device=device,
                    ) as stream:
                        with self._lock:
                            self._active_mode = "MICROPHONE"
                            self._last_error = None
                        logger.info("AudioGrabber active: MICROPHONE (%d Hz)", self.sample_rate)
                        while not self._stop_event.is_set() and not self._reload_event.is_set():
                            data, _overflow = stream.read(self.chunk_samples)
                            metrics = self._extract_features(data[:, 0])
                            with self._lock:
                                self._latest = metrics
                        continue
                except Exception as exc:
                    with self._lock:
                        self._last_error = f"Microphone unavailable ({exc}); using synthetic acoustic stream."
                        self._active_mode = "SYNTHETIC_ACOUSTIC"
                    logger.warning(self._last_error)

            with self._lock:
                self._active_mode = "SYNTHETIC_ACOUSTIC"
            while not self._stop_event.is_set() and not self._reload_event.is_set():
                t0 = time.perf_counter()
                samples = self._generate_synthetic_audio()
                metrics = self._extract_features(samples)
                with self._lock:
                    self._latest = metrics
                elapsed = time.perf_counter() - t0
                if elapsed < chunk_s:
                    time.sleep(chunk_s - elapsed)

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=1.5)


class MultimodalKalmanFusion:
    """2-State Discrete Linear Kalman Filter fusing Visual and Acoustic anomaly streams.

    State vector:
        x = [s, v]^T
        s: latent true anomaly level in [0, 1]
        v: rate of change of anomaly level (trend / velocity)

    Observation vector:
        z = [z_vision, z_audio]^T
        H = [[1, 0], [1, 0]]
    """

    def __init__(
        self,
        *,
        process_noise_q: float = 0.02,
        r_vision: float = 0.08,
        r_audio: float = 0.18,
        corr_window: int = 60,
    ) -> None:
        self.q = float(process_noise_q)
        self.r_vision = float(r_vision)
        self.r_audio = float(r_audio)

        # State estimate x = [score, velocity] and covariance P
        self.x = np.array([[0.0], [0.0]], dtype=np.float64)
        self.P = np.array([[0.15, 0.0], [0.0, 0.10]], dtype=np.float64)
        self.H = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        self.R = np.diag([self.r_vision, self.r_audio]).astype(np.float64)
        self.I2 = np.eye(2, dtype=np.float64)

        self._last_t: Optional[float] = None
        self._vis_hist: deque[float] = deque(maxlen=corr_window)
        self._aud_hist: deque[float] = deque(maxlen=corr_window)
        self._last_snapshot: dict[str, Any] = {
            "kalman_score": 0.0,
            "kalman_velocity": 0.0,
            "vision_score": 0.0,
            "audio_score": 0.0,
            "vision_audio_corr": 0.0,
            "kalman_gain_vision": 0.0,
            "kalman_gain_audio": 0.0,
            "fusion_state": "NORMAL",
        }

    def update(
        self,
        vision_score: float,
        audio_score: float,
        *,
        threshold: float = 0.55,
        dt: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run Kalman predict + multi-sensor measurement update and compute cross-modal correlation."""
        now = time.perf_counter()
        if dt is None:
            if self._last_t is None:
                dt = 0.05
            else:
                dt = float(np.clip(now - self._last_t, 0.005, 0.5))
        self._last_t = now

        # 1. Predict step (damped constant-velocity model)
        F = np.array([[1.0, dt], [0.0, 0.85]], dtype=np.float64)
        Q = np.array(
            [[self.q * dt, 0.0], [0.0, self.q * 0.5]],
            dtype=np.float64,
        )
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        # 2. Update step with simultaneous [vision, audio] measurement vector
        z = np.array([[float(vision_score)], [float(audio_score)]], dtype=np.float64)
        y = z - (self.H @ x_pred)  # Innovation / residual
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + K @ y
        self.x[0, 0] = float(np.clip(self.x[0, 0], 0.0, 1.0))
        self.P = (self.I2 - K @ self.H) @ P_pred

        # 3. Rolling Pearson correlation between visual and acoustic streams
        self._vis_hist.append(float(vision_score))
        self._aud_hist.append(float(audio_score))
        corr = 0.0
        if len(self._vis_hist) >= 10:
            v_arr = np.array(self._vis_hist, dtype=np.float64)
            a_arr = np.array(self._aud_hist, dtype=np.float64)
            v_std = float(np.std(v_arr))
            a_std = float(np.std(a_arr))
            if v_std > 1e-5 and a_std > 1e-5:
                corr = float(np.corrcoef(v_arr, a_arr)[0, 1])
                if math.isnan(corr):
                    corr = 0.0

        fused = float(self.x[0, 0])
        vel = float(self.x[1, 0])
        vis_high = vision_score >= threshold
        aud_high = audio_score >= threshold

        if vis_high and aud_high:
            fusion_state = "CORRELATED_FAULT"
        elif vis_high:
            fusion_state = "VISUAL_ONLY"
        elif aud_high:
            fusion_state = "ACOUSTIC_ONLY"
        else:
            fusion_state = "NORMAL"

        self._last_snapshot = {
            "kalman_score": round(fused, 4),
            "kalman_velocity": round(vel, 4),
            "vision_score": round(float(vision_score), 4),
            "audio_score": round(float(audio_score), 4),
            "vision_residual": round(float(y[0, 0]), 4),
            "audio_residual": round(float(y[1, 0]), 4),
            "kalman_gain_vision": round(float(K[0, 0]), 4),
            "kalman_gain_audio": round(float(K[0, 1]), 4),
            "vision_audio_corr": round(corr, 3),
            "fusion_state": fusion_state,
        }
        return self._last_snapshot

    def status(self) -> dict[str, Any]:
        return dict(self._last_snapshot)
