"""從 data/clips 隨機挑 6~10 段 3~6 秒短句，ffmpeg 拼成 30~40 秒參考音（48kHz 單聲道）。

段間補 0.25 秒靜音；同時輸出挑選清單（每行一個 wav 路徑），可直接給 --ref-wavs 使用。
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import wave
from pathlib import Path

from common import DEFAULT_CLIPS_DIR, REPO_ROOT, rel_posix, wav_seconds

CLIP_MIN, CLIP_MAX = 3.0, 6.0
COUNT_MIN, COUNT_MAX = 6, 10
TOTAL_MIN, TOTAL_MAX = 30.0, 40.0
GAP = 0.25


def pick(clips_dir: Path, seed: int) -> list[tuple[Path, float]]:
    eligible: list[tuple[Path, float]] = []
    for wav in sorted(clips_dir.rglob("*.wav")):
        try:
            sec = wav_seconds(wav)
        except (wave.Error, EOFError):
            continue
        if CLIP_MIN <= sec <= CLIP_MAX:
            eligible.append((wav, sec))
    random.Random(seed).shuffle(eligible)

    chosen: list[tuple[Path, float]] = []
    total = 0.0
    for wav, sec in eligible:
        added = sec + (GAP if chosen else 0.0)
        if total + added > TOTAL_MAX:
            continue
        chosen.append((wav, sec))
        total += added
        if len(chosen) >= COUNT_MAX or (len(chosen) >= COUNT_MIN and total >= TOTAL_MIN):
            break
    if len(chosen) < COUNT_MIN or total < TOTAL_MIN:
        raise SystemExit(
            f"❌ 挑不出 {COUNT_MIN}~{COUNT_MAX} 段、{TOTAL_MIN:.0f}~{TOTAL_MAX:.0f}s 的組合"
            f"（符合 {CLIP_MIN:.0f}~{CLIP_MAX:.0f}s 的有 {len(eligible)} 段，最多湊到 {total:.1f}s）。"
            "請補資料或換 --seed。"
        )
    return chosen


def concat(chosen: list[tuple[Path, float]], out: Path) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for wav, _ in chosen:
        cmd += ["-i", str(wav)]
    last = len(chosen) - 1
    parts = []
    for i in range(len(chosen)):
        pad = f",apad=pad_dur={GAP}" if i < last else ""
        parts.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono{pad}[a{i}]")
    labels = "".join(f"[a{i}]" for i in range(len(chosen)))
    graph = ";".join(parts) + f";{labels}concat=n={len(chosen)}:v=0:a=1[out]"
    cmd += ["-filter_complex", graph, "-map", "[out]", "-ar", "48000", "-ac", "1", str(out)]
    subprocess.run(cmd, check=True, timeout=300)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "refs" / "ref_35s_concat.wav")
    p.add_argument("--list-out", type=Path, default=REPO_ROOT / "refs" / "ref_35s_list.txt")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    chosen = pick(args.clips_dir, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.list_out.write_text("\n".join(rel_posix(w) for w, _ in chosen) + "\n", encoding="utf-8")
    concat(chosen, args.out)
    print(f"✅ {len(chosen)} 段 → {rel_posix(args.out)}（實際 {wav_seconds(args.out):.1f}s），清單 {rel_posix(args.list_out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
