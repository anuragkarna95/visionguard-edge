"""Pydantic Settings configuration for VisionGuard Edge."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized runtime configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "VisionGuard Edge"
    ACTIVE_SKU: str = "default_sku"
    OPERATION_MODE: Literal["SHADOW", "ACTIVE"] = "SHADOW"

    # Paths
    DATA_DIR: Path = Field(default=BASE_DIR / "data")
    CALIBRATION_DIR: Path = Field(default=BASE_DIR / "data" / "calibration")
    MODELS_DIR: Path = Field(default=BASE_DIR / "data" / "models")
    DEFECTS_DIR: Path = Field(default=BASE_DIR / "data" / "defects")
    ACTIVE_LEARNING_DIR: Path = Field(default=BASE_DIR / "data" / "active_learning")
    EVALS_DIR: Path = Field(default=BASE_DIR / "data" / "evals")
    FRONTEND_DIR: Path = Field(default=BASE_DIR / "frontend")
    FRONTEND_APP_DIST: Path = Field(default=BASE_DIR / "frontend-app" / "dist")
    DB_PATH: Path = Field(default=BASE_DIR / "data" / "visionguard.db")
    AUDIT_LOG_PATH: Path = Field(default=BASE_DIR / "data" / "agent_audit.jsonl")
    KILL_SWITCH_PATH: Path = Field(default=BASE_DIR / "data" / "KILL_SWITCH")
    CHECKPOINT_DB_PATH: Path = Field(default=BASE_DIR / "data" / "langgraph_checkpoints.db")

    # Video / Camera
    VIDEO_SOURCE: str = "0"
    TARGET_FPS: int = 30
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480

    # Anomaly Detection Thresholds
    ANOMALY_THRESHOLD: float = Field(default=0.55, ge=0.0, le=1.0)
    CRITICAL_THRESHOLD: float = Field(default=0.80, ge=0.0, le=1.0)
    VLM_UNCERTAIN_LOW: float = Field(default=0.45, ge=0.0, le=1.0)
    VLM_UNCERTAIN_HIGH: float = Field(default=0.75, ge=0.0, le=1.0)

    # Secondary Inspection (OCR / Counting / Dimensional Tolerance)
    OCR_STRIDE_FRAMES: int = 10
    OCR_BATCH_REGEX: str = r"(?:LOT|BATCH|BN)[-:\s]?[A-Z0-9]{4,12}"
    OCR_EXPIRY_REGEX: str = (
        r"(?:EXP|BEST\s*BY)[-:\s]?(?:20\d{2}[-/]\d{2}(?:[-/]\d{2})?|\d{2}[-/]20\d{2})"
    )
    EXPECTED_ITEM_COUNT: int = 1
    PIXELS_PER_MM: float = 10.0
    DIM_TARGET_MM: float = 45.0
    DIM_TOLERANCE_MM: float = 5.0

    # PLC Rejector
    PLC_MODE: Literal["MODBUS_TCP", "USB_SERIAL", "SIMULATED"] = "SIMULATED"
    MODBUS_HOST: str = "192.168.1.50"
    MODBUS_PORT: int = 502
    MODBUS_UNIT_ID: int = 1
    PLC_COIL_ADDRESS: int = 1
    ALARM_TOWER_COIL_ADDRESS: int = 2
    PLC_PULSE_MS: int = Field(default=50, ge=5, le=2000)
    PLC_COOLDOWN_MS: int = Field(default=500, ge=500, le=60000)
    TRACKING_MODE: Literal["VELOCITY", "ENCODER"] = "VELOCITY"
    CAMERA_TO_EJECTOR_MM: float = Field(default=0.0, ge=0.0, le=10000.0)
    BELT_SPEED_MM_S: float = Field(default=500.0, ge=1.0, le=10000.0)
    CAMERA_TO_EJECTOR_TICKS: int = Field(default=0, ge=0, le=1000000)
    REJECT_VERIFY_TIMEOUT_MS: int = Field(default=0, ge=0, le=10000)
    SERIAL_PORT: str = "/dev/ttyUSB0"
    SERIAL_BAUDRATE: int = 9600

    # OpenAI-Compatible Control Plane LLM (works with Gemini, Ollama, OpenRouter, vLLM, OpenAI)
    LLM_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    LLM_API_KEY: str = ""
    LLM_MODEL: str = "gemini-2.5-flash"

    # VLM Escalation (OpenAI-compatible Gemini / Ollama)
    GEMINI_API_KEY: str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    GEMINI_MODEL: str = "gemini-2.5-flash"
    OLLAMA_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_MODEL: str = "llava:7b"

    # Alert Webhooks (Telegram / WhatsApp)
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""
    WHATSAPP_WEBHOOK_URL: str = ""
    WHATSAPP_AUTH_TOKEN: str = ""
    ALERT_COOLDOWN_SECONDS: float = 15.0

    # Autonomous Closed-Loop Supervision (Audit-Hardened)
    AUTONOMOUS_ENABLED: bool = True
    AUTO_CALIBRATE_ON_BOOT: bool = False
    ADVISORY_ONLY: bool = True
    AUTONOMOUS_MAX_DELTA: float = Field(default=0.05, ge=0.01, le=0.05)
    AUTO_CALIBRATE_FRAMES: int = Field(default=24, ge=6, le=60)
    DRIFT_WINDOW_SIZE: int = Field(default=80, ge=20, le=500)
    DRIFT_REJECT_CEILING: float = Field(default=0.45, ge=0.15, le=0.90)
    DRIFT_COOLDOWN_SECONDS: float = 45.0
    LATENCY_SLA_MS: float = 35.0
    PART_GATING_ENABLED: bool = False
    PART_MOTION_THRESHOLD: float = 2.5
    PART_HEARTBEAT_SECONDS: float = 2.0

    # Audio & Multimodal Kalman Sensor Fusion
    AUDIO_ENABLED: bool = True
    AUDIO_SOURCE: str = "default"  # default (mic) | synthetic | device name/index
    AUDIO_SAMPLE_RATE: int = 16000
    KALMAN_Q: float = 0.02
    KALMAN_R_VISION: float = 0.08
    KALMAN_R_AUDIO: float = 0.18

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        for path in (
            self.DATA_DIR,
            self.CALIBRATION_DIR,
            self.MODELS_DIR,
            self.DEFECTS_DIR,
            self.ACTIVE_LEARNING_DIR,
            self.EVALS_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
