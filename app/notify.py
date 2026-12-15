"""Telegram notifications. Quietly does nothing unless TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID are set in .env."""

from __future__ import annotations

import logging

import httpx

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self, token: str | None, chat_id: str | None):
        self.token = token or None
        self.chat_id = chat_id or None
        self.sent: list[str] = []  # kept for the dashboard and tests

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    async def send(self, text: str) -> None:
        self.sent.append(text)
        self.sent = self.sent[-200:]
        if not self.enabled:
            return
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                await c.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                             data={"chat_id": self.chat_id, "text": text})
        except Exception as e:  # noqa: BLE001 - never let a notification break trading
            log.warning("Telegram send failed: %s", type(e).__name__)
