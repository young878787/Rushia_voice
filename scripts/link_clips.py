"""把外部切好的音檔清單（每行 `相對路徑|逐字稿`）以硬連結接到 data/clips，並寫出同名 .txt。

不複製音檔：來源與目的地須在同一 NTFS 磁碟區，否則直接報錯。可重跑：已連到同一檔案者跳過，
目的地已存在但不是同一檔案時報錯，不覆寫。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from common import DEFAULT_CLIPS_DIR, rel_posix


def read_list(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        rel, sep, text = line.partition("|")
        if not sep or not text.strip():
            raise SystemExit(f"❌ 第 {n} 行格式錯誤（需 `路徑|逐字稿`）：{line[:80]}")
        rows.append((rel.strip(), text.strip()))
    return rows


def dest_for(rel: str, strip_prefix: str, clips_dir: Path) -> Path:
    parts = Path(rel).as_posix()
    if strip_prefix and parts.startswith(strip_prefix):
        parts = parts[len(strip_prefix) :]
    return clips_dir / parts


def link_all(args: argparse.Namespace) -> int:
    rows = read_list(args.list)
    linked = skipped = txt_written = 0
    errors: list[str] = []

    for rel, text in rows:
        src = args.root / rel
        dst = dest_for(rel, args.strip_prefix, args.clips_dir)
        if not src.is_file():
            errors.append(f"來源不存在：{src}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if not os.path.samefile(src, dst):
                errors.append(f"目的地已存在且不是同一檔案（不覆寫）：{rel_posix(dst)}")
                continue
            skipped += 1
        else:
            try:
                os.link(src, dst)
            except OSError as e:
                raise SystemExit(f"❌ 建立硬連結失敗（來源與目的地需同一 NTFS 磁碟區）：{src} → {dst}（{e}）") from e
            linked += 1
        txt = dst.with_suffix(".txt")
        content = text + "\n"
        if not txt.is_file() or txt.read_text(encoding="utf-8") != content:
            txt.write_text(content, encoding="utf-8", newline="\n")
            txt_written += 1

    for line in errors:
        print(f"❌ {line}")
    print(f"{'⚠️ ' if errors else '✅'} 清單 {len(rows)} 筆：新連結 {linked}、已存在 {skipped}、寫 .txt {txt_written}、錯誤 {len(errors)}")
    return 1 if errors else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", type=Path, required=True, help="`相對路徑|逐字稿` 清單")
    p.add_argument("--root", type=Path, required=True, help="清單內相對路徑的基準目錄")
    p.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    p.add_argument("--strip-prefix", default="output/clips/", help="從相對路徑去掉的前綴，其餘子資料夾保留")
    return link_all(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
