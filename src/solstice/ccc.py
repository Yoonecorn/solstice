"""Backward-compatible re-exports of the rebuilt signaling engine (:mod:`solstice.signaling`)."""
from __future__ import annotations

from .signaling import CCCResult, find_signaling

__all__ = ["CCCResult", "find_signaling"]
