"""Asynchronous defect alert dispatcher for Telegram Bot API and WhatsApp webhooks."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any

import httpx

from backend.config import Settings

logger = logging.getLogger("visionguard.alerts")


class AlertDispatcher:
    """Sends JPEG defect snapshots to Telegram and/or WhatsApp within 2s with cooldown."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_sent: dict[str, float] = {"telegram": 0.0, "whatsapp": 0.0}
        self._timeout = httpx.Timeout(1.8, connect=0.8)
        self._client: httpx.AsyncClient | None = None
        self._sent_count = 0

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    def _cooldown_ready(self, channel: str) -> bool:
        now = time.monotonic()
        elapsed = now - self._last_sent.get(channel, 0.0)
        if elapsed < self.settings.ALERT_COOLDOWN_SECONDS:
            return False
        self._last_sent[channel] = now
        return True

    async def dispatch_defect_alert(
        self,
        *,
        sku: str,
        anomaly_score: float,
        severity: str,
        jpeg_bytes: bytes,
        caption_extra: str = "",
    ) -> dict[str, Any]:
        """Fire-and-forget compatible dispatcher sending snapshots in parallel."""
        caption = (
            f"[VisionGuard Edge] {severity} DEFECT\n"
            f"SKU: {sku}\n"
            f"Anomaly Score: {anomaly_score:.3f}"
        )
        if caption_extra:
            caption += f"\n{caption_extra}"

        tasks: list[tuple[str, asyncio.Task[bool]]] = []

        if self.settings.TELEGRAM_BOT_TOKEN and self.settings.TELEGRAM_CHAT_ID:
            if self._cooldown_ready("telegram"):
                tasks.append(
                    (
                        "telegram",
                        asyncio.create_task(
                            self._send_telegram(caption=caption, jpeg_bytes=jpeg_bytes)
                        ),
                    )
                )

        if self.settings.WHATSAPP_WEBHOOK_URL:
            if self._cooldown_ready("whatsapp"):
                tasks.append(
                    (
                        "whatsapp",
                        asyncio.create_task(
                            self._send_whatsapp(
                                sku=sku,
                                anomaly_score=anomaly_score,
                                severity=severity,
                                caption=caption,
                                jpeg_bytes=jpeg_bytes,
                            )
                        ),
                    )
                )

        if not tasks:
            return {"dispatched": False, "channels": {}}

        results: dict[str, bool] = {}
        for channel, task in tasks:
            try:
                ok = await asyncio.wait_for(task, timeout=2.0)
                results[channel] = ok
                if ok:
                    self._sent_count += 1
            except Exception as exc:
                logger.warning("Alert dispatch failed for %s: %s", channel, exc)
                results[channel] = False

        return {"dispatched": any(results.values()), "channels": results}

    async def _send_telegram(self, *, caption: str, jpeg_bytes: bytes) -> bool:
        url = f"https://api.telegram.org/bot{self.settings.TELEGRAM_BOT_TOKEN}/sendPhoto"
        client = await self._get_client()
        files = {"photo": ("defect.jpg", jpeg_bytes, "image/jpeg")}
        data = {
            "chat_id": self.settings.TELEGRAM_CHAT_ID,
            "caption": caption,
        }
        resp = await client.post(url, data=data, files=files)
        if resp.status_code == 200:
            return True
        logger.warning("Telegram returned HTTP %s: %s", resp.status_code, resp.text[:200])
        return False

    async def _send_whatsapp(
        self,
        *,
        sku: str,
        anomaly_score: float,
        severity: str,
        caption: str,
        jpeg_bytes: bytes,
    ) -> bool:
        client = await self._get_client()
        headers = {"Content-Type": "application/json"}
        if self.settings.WHATSAPP_AUTH_TOKEN:
            headers["Authorization"] = f"Bearer {self.settings.WHATSAPP_AUTH_TOKEN}"

        payload = {
            "source": self.settings.APP_NAME,
            "sku": sku,
            "severity": severity,
            "anomaly_score": round(anomaly_score, 4),
            "message": caption,
            "image_base64": base64.b64encode(jpeg_bytes).decode("ascii"),
            "mime_type": "image/jpeg",
        }
        resp = await client.post(
            self.settings.WHATSAPP_WEBHOOK_URL,
            json=payload,
            headers=headers,
        )
        if 200 <= resp.status_code < 300:
            return True
        logger.warning("WhatsApp webhook returned HTTP %s", resp.status_code)
        return False

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
