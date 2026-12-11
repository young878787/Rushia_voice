"""資料整理腳本共用工具。"""

from __future__ import annotations

import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLIPS_DIR = REPO_ROOT / "data" / "clips"


def wav_seconds(path: Path) -> float:
    """回傳 PCM wav 的秒數；非 PCM wav（例如 float32）會丟 wave.Error。"""
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / f.getframerate()


def rel_posix(path: Path) -> str:
    """相對專案根目錄的 posix 路徑（manifest 不寫機器專屬絕對路徑）；repo 外則回傳絕對路徑。"""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.as_posix()
