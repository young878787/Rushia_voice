"""掃描 data/clips/*.wav，搭配同名 .txt 逐字稿，產生 prepare_manifest.py 的輸入 JSONL。

文字正規化由官方 prepare_manifest.py 預設套用（normalize_text, preserve_tags=True），
此處只保留原始逐字稿，不重複實作。
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

from common import DEFAULT_CLIPS_DIR, REPO_ROOT, rel_posix, wav_seconds

MAX_SECONDS = 60.0  # max_clip_frames 1500 @ 25Hz
REC_MIN, REC_MAX = 3.0, 15.0  # 建議長度，超出只警告
DEFAULT_OUT = REPO_ROOT / "data" / "manifests" / "dataset.jsonl"


def build(args: argparse.Namespace) -> int:
    clips_dir: Path = args.clips_dir
    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict] = []
    total = 0.0

    for wav in sorted(clips_dir.rglob("*.wav")):
        txt = wav.with_suffix(".txt")
        if not txt.is_file():
            errors.append(f"缺逐字稿：{rel_posix(wav)}")
            continue
        text = txt.read_text(encoding="utf-8-sig").strip()
        if not text:
            errors.append(f"逐字稿為空：{rel_posix(txt)}")
            continue
        try:
            seconds = wav_seconds(wav)
        except (wave.Error, EOFError) as e:
            errors.append(f"無法讀取 wav（需 PCM wav）：{rel_posix(wav)}（{e}）")
            continue
        if seconds > MAX_SECONDS:
            errors.append(f"超過 {MAX_SECONDS:.0f} 秒（{seconds:.1f}s）：{rel_posix(wav)}")
            continue
        if not REC_MIN <= seconds <= REC_MAX:
            warnings.append(f"長度 {seconds:.1f}s 超出建議 {REC_MIN:.0f}~{REC_MAX:.0f}s：{rel_posix(wav)}")
        total += seconds
        rows.append(
            {
                "audio": rel_posix(wav),
                "transcript": text,
                "voice_captions": [args.voice_caption],
                "style_captions": [args.style_caption],
                "speaker_id": args.speaker_id,
            }
        )

    for line in warnings:
        print(f"⚠️  {line}")
    for line in errors:
        print(f"❌ {line}")
    if errors:
        print(f"共 {len(errors)} 項錯誤，未寫出 manifest")
        return 1
    if not rows:
        print(f"❌ {clips_dir} 內沒有 .wav")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"✅ {len(rows)} 筆、共 {total / 60:.1f} 分鐘（警告 {len(warnings)}）→ {rel_posix(args.out)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--speaker-id", default="rushia")
    p.add_argument("--voice-caption", default="a clear, lively young Japanese female voice")
    p.add_argument("--style-caption", default="cheerful, warm tone at a natural pace")
    return build(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
