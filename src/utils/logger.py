from __future__ import annotations

from datetime import datetime


def format_log(message: str) -> str:
    now = datetime.now().strftime("%H:%M:%S")
    return f"[{now}] {message}"
