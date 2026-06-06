from __future__ import annotations

from enum import Enum


class CellType(str, Enum):
    UNKNOWN = "?"
    FREE = "L"
    BOMB = "B"
    TREASURE = "T"
    FLAG = "F"
    DISABLED = "D"


class Mode(str, Enum):
    A = "A"
    C = "C"

